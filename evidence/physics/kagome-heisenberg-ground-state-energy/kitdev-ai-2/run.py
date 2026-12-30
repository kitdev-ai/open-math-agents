"""Spin-1/2 kagome Heisenberg antiferromagnet, J = 1: rigorous certified upper bound on e_0.

Architecture:
  - Trial state: product of identical infinite 4-row SU(2)-invariant strip iMPSs (24 sites per 2-column period,
    FULL_SIZE = 480 multiplets), stitched across every seam by a new two-layer mixed 6-spin / 7-spin SU(2)-invariant
    orthogonal seam circuit:
      Layer 0 (6-spin): G0 on (0,3,2),(0,3,1),(1,3,0),(0,4,0),(0,4,1),(0,4,2)
                        G1 on (1,3,2),(1,3,1),(2,3,0),(1,4,0),(1,4,1),(2,2,2)
      Layer 1 (7-spin): G2 on (0,3,2),(0,3,0),(0,3,1),(0,4,0),(-1,4,1),(0,4,2),(1,2,2)
                        G3 on (1,3,2),(1,3,0),(1,3,1),(1,4,0),(0,4,1),(2,2,2),(1,4,2)
    Adding the two previously untouched seam C-sites (1,2,2) and (1,4,2) to Layer 1 completes all four seam
    triangles while keeping all Layer-1 output legs contracted with Tr/S_z (compact 4^7 folded gates) and max
    strip density support to 11 spins.
  - Search (untrusted): SU(2)-preserving SVD-compressed auxiliary MPO for the 77-term self-consistent effective
    strip Hamiltonian EDGE, optimizing the strip MPS on the fly with zero embedded MPS seed.
  - Certification (trusted, runs with zero assert-only checks even under python3 -I -O):
      1. Exact polar isometries with split-precision Gram residuals and exact reset stationarity (p = 2^-27).
      2. Equal-norm SU(2) operator basis (||I||_F^2 = ||B_mu||_F^2 = 2) with Higham Frobenius error tracking.
      3. Exact 6-spin (64x64) and 7-spin (128x128) Clebsch-Gordan bases built in 40-digit mpmath with certified
         Frobenius rounding bounds and polar-orthogonal block factors Q_J, making every gate identically
         SU(2)-invariant (<S_a . S_b> = 3 <S_a^z S_b^z> holds with zero symmetry approximation error).
      4. Pairwise ket-bra folded-gate contractions with running Frobenius error bounds and exact Fraction check.

Attribution: Strip iMPS channel, reset stationarity, and 6-spin Layer-0 geometry adapt concepts from Apache-2.0
PR #399403 (PythonProgrammer77-1) and its ancestors (#355117, #296279, #286904, #272856, #267515); equal-norm
operator-basis error analysis follows PR #401942 (remuonageru-1). The 7-spin Layer-1 seam circuit, certified
7-spin SU(2) CG gate verifier, SU(2) MPO SVD compression, and self-consistent 77-term EDGE are original.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import base64, gc, itertools, json, lzma, math, sys, time
from fractions import Fraction
from functools import lru_cache
import mpmath as mp
import numpy as np

START = time.time()
def say(*a):
    print(f'[{time.time()-START:6.1f} s]', *a, file=sys.stderr, flush=True)

def check(cond, msg='verification check failed'):
    if not cond:
        raise RuntimeError(msg)

UPPER = '-0.43433'        # conservative claimed upper bound (actual certified ~ -0.4343354)
FULL_SIZE = 480
ROWS = 4
GATE_SPINS = (6, 6, 7, 7)

# ============================================ LATTICE AND CIRCUIT (trusted) ============================================
class Lattice:
    def __init__(S, H=ROWS):
        S.H = H
        S.loc = sorted([(0, -1, 2)] + [(x, y, l) for x in (0, 1) for y in range(H) for l in range(3)
                                       if not (l == 2 and y == H - 1 and x == 0)])
        S.idx = {s: i for i, s in enumerate(S.loc)}
        S.n = len(S.loc)
        check(S.n == 6 * H, 'bad strip period size')

    def where(S, s):
        x, y, l = s
        p, c = divmod(x, 2)
        got = [(k, p * S.n + S.idx[c, y - k * S.H, l])
               for k in (y // S.H, y // S.H + 1) if (c, y - k * S.H, l) in S.idx]
        check(len(got) == 1, f'ambiguous site {s}')
        return got[0]

    def bonds(S):
        out = []
        for x in (0, 1):
            for y in range(S.H):
                for d in (0, 1):
                    A, B, C = (x, y, 0), (x - d, y, 1), (x, y - d, 2)
                    out += [(A, B), (A, C), (B, C)]
        return out


def circuit(H=ROWS):
    """Two-layer mixed 6-spin (L0) / 7-spin (L1) balanced seam circuit; all touched sites lie in rows H-2..H."""
    return [
        [
            [(0, H-1, 2), (0, H-1, 1), (1, H-1, 0), (0, H, 0), (0, H, 1), (0, H, 2)],
            [(1, H-1, 2), (1, H-1, 1), (2, H-1, 0), (1, H, 0), (1, H, 1), (2, H-2, 2)],
        ],
        [
            [(0, H-1, 2), (0, H-1, 0), (0, H-1, 1), (0, H, 0), (-1, H, 1), (0, H, 2), (1, H-2, 2)],
            [(1, H-1, 2), (1, H-1, 0), (1, H-1, 1), (1, H, 0), (0, H, 1), (2, H-2, 2), (1, H, 2)],
        ],
    ]


def networks_sz(lat, layers):
    H = lat.H
    res = lambda s: (s[0] % 2, s[1], s[2])
    on = []; gid = {}
    for i, l in enumerate(layers):
        m = {}
        for j, g in enumerate(l):
            gid[i, j] = len(gid)
            for s in g:
                check(res(s) not in m, 'gates of one layer overlap')
                m[res(s)] = (j, s[0] // 2)
        on.append(m)
    touched = {r for m in on for r in m}
    check(all(H - 2 <= y <= H for _, y, _ in touched), 'gate leaves seam band')
    check(not {(x, y + H, l) for x, y, l in touched} & touched, 'adjacent seams overlap (+H)')
    check(not {(x, y - H, l) for x, y, l in touched} & touched, 'adjacent seams overlap (-H)')
    plain = []; cones = []
    for a, b in lat.bonds():
        near = [t for t in (-H, 0, H) if any(res((x, y + t, l)) in touched for x, y, l in (a, b))]
        check(len(near) <= 1, 'a bond reaches two seams')
        if not near:
            (k1, p1), (k2, p2) = lat.where(a), lat.where(b)
            check(k1 == k2, 'plain bond crosses strips')
            m = min(p1, p2) // lat.n * lat.n
            plain.append((min(p1, p2) - m, max(p1, p2) - m))
            continue
        q = [(x, y + near[0], l) for x, y, l in (a, b)]
        lab = itertools.count(2)
        cur = {q[0]: 0, q[1]: 1}
        terms = [('SZ', (0,)), ('SZ', (1,))]
        for L in reversed(range(len(layers))):
            for g, t in sorted({(on[L][res(s)][0], s[0] // 2 - on[L][res(s)][1])
                                for s in cur if res(s) in on[L]}):
                leg = [(x + 2 * t, y, l) for x, y, l in layers[L][g]]
                out = []; inn = []
                for s in leg:
                    if s in cur:
                        out.append(cur.pop(s))
                    else:
                        o = next(lab); terms.append(('TR', (o,))); out.append(o)
                for s in leg:
                    cur[s] = next(lab); inn.append(cur[s])
                terms.append((('G', gid[L, g]), tuple(out + inn)))
        strips = {}
        for s, i in cur.items():
            k, p = lat.where(s)
            strips.setdefault(k, []).append((p, i))
        for k, v in sorted(strips.items()):
            v.sort()
            m = v[0][0] // lat.n * lat.n
            terms.append((('R', tuple(p - m for p, _ in v)), tuple(i for _, i in v)))
        cones.append(terms)
    check(len(plain) + len(cones) == 2 * lat.n, 'bond count mismatch')
    deg = {}
    for a, b in lat.bonds():
        for s in (a, b):
            k = lat.where(s)[1] % lat.n
            deg[k] = deg.get(k, 0) + 1
    check(sorted(deg) == list(range(lat.n)) and set(deg.values()) == {4}, 'kagome coordination != 4')
    return plain, cones


def compile_cone(terms):
    single = {}; rest = []
    for name, idx in terms:
        if name in ('TR', 'SZ'): single[idx[0]] = name
        else: rest.append((name, list(idx)))
    folded = []
    for name, idx in rest:
        ops = []; rem = []
        for pos, leg in enumerate(idx):
            if leg in single: ops.append((pos, single[leg]))
            else: rem.append(leg)
        folded.append((name, tuple(ops), tuple(rem)))
    legs = sorted({l for _, _, il in folded for l in il})
    lmap = {l: i for i, l in enumerate(legs)}
    args = []
    for _, _, il in folded:
        args.append(np.empty((4,) * len(il), dtype=np.float64))
        args.append([lmap[l] for l in il])
    args.append([])
    def pcost(s):
        for ln in s.splitlines():
            if 'Optimized FLOP count:' in ln:
                return float(ln.split(':')[1].strip())
        return 1e30
    path, info = np.einsum_path(*args, optimize='greedy')
    if len(folded) <= 7:
        p2, i2 = np.einsum_path(*args, optimize='optimal')
        if pcost(i2) < pcost(info):
            path = p2
    cur = [list(il) for _, _, il in folded]
    steps = []
    for group in path[1:]:
        grp = list(group)
        while len(grp) >= 2:
            i, j = grp[0], grp[1]
            li, lj = cur[i], cur[j]
            sh = [l for l in li if l in lj]
            ax_i = [li.index(l) for l in sh]
            ax_j = [lj.index(l) for l in sh]
            new_l = [l for l in li if l not in sh] + [l for l in lj if l not in sh]
            steps.append((i, j, ax_i, ax_j, len(sh)))
            hi, lo = max(i, j), min(i, j)
            cur.pop(hi); cur.pop(lo)
            npos = len(cur); cur.append(new_l)
            ngrp = []
            for idx_g in grp[2:]:
                if idx_g > hi: idx_g -= 2
                elif idx_g > lo: idx_g -= 1
                ngrp.append(idx_g)
            grp = [npos] + ngrp
    check(len(cur) == 1 and len(cur[0]) == 0, 'unclosed cone contraction')
    return folded, steps


# ============================================ SEARCH (untrusted) ============================================
@lru_cache(None)
def cg(a, b, c):
    out = np.zeros((a + 1, b + 1, c + 1))
    if not abs(a - b) <= c <= a + b or (a + b + c) % 2: return out
    F = lambda x: math.factorial(x // 2)
    for i in range(a + 1):
        for j in range(b + 1):
            m, n = a - 2 * i, b - 2 * j
            M = m + n
            if abs(M) > c: continue
            p = math.sqrt((c + 1) * F(a + b - c) * F(a - b + c) * F(-a + b + c) / F(a + b + c + 2)) *                 math.sqrt(F(c + M) * F(c - M) * F(a - m) * F(a + m) * F(b - n) * F(b + n))
            s = 0.
            for k in range(0, (a + b + c) // 2 + 2):
                q = [2 * k, a + b - c - 2 * k, a - m - 2 * k, b + n - 2 * k, c - b + m + 2 * k, c - a - n + 2 * k]
                if min(q) < 0: continue
                s += (-1) ** k / math.prod(F(x) for x in q)
            out[i, j, (c - M) // 2] = p * s
    return out

tau = lru_cache(None)(lambda a, b, r: cg(b, r, a).transpose(2, 0, 1) / math.sqrt(a + 1))
tt = lru_cache(None)(lambda j, k: cg(j, 1, k) / math.sqrt(k + 1))
OP = {'S': cg(1, 2, 1).transpose(2, 0, 1) * math.sqrt(3) / 2, 'I': np.eye(2)}

@lru_cache(None)
def w(op, r, h, a, b, c, d):
    if op == 'I':
        if r != h: return 0.
        x = np.einsum('abm,asc,bsd,cdm->', tau(a, b, r), tt(a, c), tt(b, d), tau(c, d, r))
    else:
        x = np.einsum('abm,asc,stu,btd,muv,cdv->', tau(a, b, r), tt(a, c), OP['S'], tt(b, d), cg(r, 2, h), tau(c, d, h))
    x *= ((a + 1) * (b + 1) * (c + 1) * (d + 1)) ** .25
    return x if abs(x) > 1e-12 else 0.

def path_op(n, ranks):
    X = np.ones((1, 1, 1)); r = 0
    for h in ranks:
        X = np.einsum('abm,stu,muv->asbtv', X, OP['S'], cg(r, 2, h))
        s = X.shape; X = X.reshape(s[0] * s[1], s[2] * s[3], s[4]); r = h
    return X[:, :, 0]

def dots(n, prs):
    S = [np.array([[0, .5], [.5, 0]]), np.array([[0, -.5j], [.5j, 0]]), np.diag([.5, -.5])]
    M = np.eye(2 ** n, dtype=complex)
    for i, j in prs:
        Q = 0
        for s in S:
            K = np.ones((1, 1))
            for k in range(n): K = np.kron(K, s if k in (i, j) else np.eye(2))
            Q = Q + K
        M = M @ Q
    return M.real

_p2 = path_op(2, (2, 0))
C2 = float(np.vdot(_p2, dots(2, [(0, 1)])) / np.vdot(_p2, _p2))
_P4 = np.stack([path_op(4, (2, h, 2, 0)).ravel() for h in (0, 2, 4)], 1)
PAIR4 = {_q: np.linalg.lstsq(_P4, dots(4, _q).ravel(), rcond=None)[0]
         for _q in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))}


class Mpo:
    def __init__(S, W, terms):
        S.W = W
        tr = [{} for _ in range(W)]
        rank = {'S': 0, 'E': 0}
        def put(y, a, b, op, c, new):
            if new: tr[y % W][a, b, op] = c
            else: tr[y % W][a, b, op] = tr[y % W].get((a, b, op), 0.) + c
        for y in range(W):
            put(y, 'S', 'S', 'I', 1., 1); put(y, 'E', 'E', 'I', 1., 1)
        def walk(pos, rk, c):
            pre = 'S'
            for i, p in enumerate(pos):
                if i == len(pos) - 1:
                    put(p, pre, 'E', 'S', c, 0); break
                key = (pos[:i + 1], rk[:i + 1])
                st = (key, 0); rank[st] = rk[i]; put(p, pre, st, 'S', 1., 1)
                for a in range(1, pos[i + 1] - p):
                    n = (key, a); rank[n] = rk[i]; put(p + a, st, n, 'I', 1., 1); st = n
                pre = st
        for (pos, q), c in terms.items():
            if len(pos) == 2: walk(pos, (2,), c * C2)
            else:
                for h, z in zip((0, 2, 4), PAIR4[q]):
                    if abs(z) > 1e-12: walk(pos, (2, h, 2), c * z)
        S.st = []
        for y in range(W):
            g = {}
            for (a, b, o) in tr[y]: g.setdefault(rank[b], set()).add(b)
            S.st.append({r: {b: i for i, b in enumerate(sorted(v, key=lambda q: (q != 'S', q == 'E', repr(q))))}
                         for r, v in g.items()})
        S.T = []
        for y in range(W):
            t = {}
            for (a, b, o), c in tr[y].items():
                r, h = rank[a], rank[b]
                M = t.setdefault((o, r, h), np.zeros((len(S.st[y - 1][r]), len(S.st[y][h])), np.float32))
                M[S.st[y - 1][r][a], S.st[y][h][b]] += c
            S.T.append(t)
        S.count = [{r: len(v) for r, v in s.items()} for s in S.st]

    def compress(S, tol=1e-6, rounds=4):
        """Exact SU(2)-preserving SVD compression of interior MPO bond spaces (pins 'S'=0 and 'E'=-1 in rank 0)."""
        W = S.W
        T = [{k: v.astype(np.float64) for k, v in t.items()} for t in S.T]
        for _ in range(rounds):
            for y in range(W):
                yn = (y + 1) % W
                for h in sorted({h for (_, _, h) in T[y]}):
                    in_k = sorted([k for k in T[y] if k[2] == h])
                    out_k = sorted([k for k in T[yn] if k[1] == h])
                    d = T[y][in_k[0]].shape[1]
                    idx = list(range(1, d - 1)) if h == 0 else list(range(d))
                    if not idx: continue
                    Um, s, Vt = np.linalg.svd(np.vstack([T[y][k][:, idx] for k in in_k]), full_matrices=False)
                    keep = int(np.sum(s > tol * max(1.0, float(s[0]) if len(s) else 1.0)))
                    Mr = s[:keep, None] * Vt[:keep, :]
                    if h == 0:
                        off = 0
                        for k in in_k:
                            nr = T[y][k].shape[0]
                            T[y][k] = np.hstack([T[y][k][:, :1], Um[off:off+nr, :keep], T[y][k][:, -1:]]); off += nr
                        for k in out_k:
                            T[yn][k] = np.vstack([T[yn][k][:1, :], Mr @ T[yn][k][1:-1, :], T[yn][k][-1:, :]])
                    elif keep == 0:
                        for k in in_k: del T[y][k]
                        for k in out_k: del T[yn][k]
                    else:
                        off = 0
                        for k in in_k:
                            nr = T[y][k].shape[0]; T[y][k] = Um[off:off+nr, :keep].copy(); off += nr
                        for k in out_k: T[yn][k] = Mr @ T[yn][k]
            for y in reversed(range(W)):
                yn = (y + 1) % W
                for h in sorted({h for (_, _, h) in T[y]}):
                    in_k = sorted([k for k in T[y] if k[2] == h])
                    out_k = sorted([k for k in T[yn] if k[1] == h])
                    if not in_k or not out_k: continue
                    d = T[y][in_k[0]].shape[1]
                    idx = list(range(1, d - 1)) if h == 0 else list(range(d))
                    if not idx: continue
                    Um, s, Vt = np.linalg.svd(np.hstack([T[yn][k][idx, :] for k in out_k]), full_matrices=False)
                    keep = int(np.sum(s > tol * max(1.0, float(s[0]) if len(s) else 1.0)))
                    Ml = Um[:, :keep] * s[:keep]
                    if h == 0:
                        for k in in_k:
                            T[y][k] = np.hstack([T[y][k][:, :1], T[y][k][:, 1:-1] @ Ml, T[y][k][:, -1:]])
                        off = 0
                        for k in out_k:
                            nc = T[yn][k].shape[1]
                            T[yn][k] = np.vstack([T[yn][k][:1, :], Vt[:keep, off:off+nc], T[yn][k][-1:, :]]); off += nc
                    elif keep == 0:
                        for k in in_k: del T[y][k]
                        for k in out_k: del T[yn][k]
                    else:
                        for k in in_k: T[y][k] = T[y][k] @ Ml
                        off = 0
                        for k in out_k:
                            nc = T[yn][k].shape[1]; T[yn][k] = Vt[:keep, off:off+nc].copy(); off += nc
        S.T = [{k: v.astype(np.float32) for k, v in t.items()} for t in T]
        for y in range(W):
            ns = {}
            for (_, _, h), M in S.T[y].items():
                d = M.shape[1]
                if h == 0: ns[0] = {'S': 0, **{('c', i): i for i in range(1, d - 1)}, 'E': d - 1}
                else: ns[h] = {('c', i): i for i in range(d)}
            S.st[y] = ns
        S.count = [{r: len(v) for r, v in s.items()} for s in S.st]
        return S


def dot(A, B):
    return float(sum(np.vdot(m, B[k]) for k, m in A.items() if k in B))

def polar(M):
    try: u, _, v = np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError: u, _, v = np.linalg.svd(M.astype(np.float64), full_matrices=False)
    return (u @ v).astype(M.dtype)

TAU = 2.0
def ground(f, x, k):
    sc = lambda a, s: {q: m * m.dtype.type(s) for q, m in a.items()}
    x = sc(x, 1 / math.sqrt(dot(x, x))); V = [x]; al = []; be = []
    for i in range(k):
        g = f(V[-1]); g = {q: g[q] if q in g else np.zeros_like(x[q]) for q in x}
        al.append(dot(V[-1], g))
        for v in V:
            s = dot(v, g)
            for q in g: g[q] -= g[q].dtype.type(s) * v[q]
        b = math.sqrt(dot(g, g))
        if b < 1e-7 or i == k - 1: break
        be.append(b); V.append(sc(g, 1 / b))
    n = len(al); t = np.diag(al)
    for i in range(n - 1): t[i, i + 1] = t[i + 1, i] = be[i]
    e, u = np.linalg.eigh(t)
    if TAU: u = ((u * np.exp(-TAU * (e - e[0]))) @ u[0])[:, None]
    r = sc(V[0], float(u[0, 0]))
    for i in range(1, n):
        for q in r: r[q] += r[q].dtype.type(u[i, 0]) * V[i][q]
    return sc(r, (1 if dot(r, x) >= 0 else -1) / math.sqrt(dot(r, r)))


class Strip:
    def __init__(S, W, mpo, dims, seed=0, dt=np.float32):
        S.W = W; S.H = mpo; S.dt = dt; g = np.random.default_rng(seed)
        S.D = [dict(d) for d in dims]; S.AL = []
        for y in range(W):
            a = {}
            for k, m in S.D[y].items():
                js = [j for j in (k - 1, k + 1) if j in S.D[y - 1]]
                M = np.linalg.qr(g.standard_normal((sum(S.D[y - 1][j] for j in js), m)))[0]
                i = 0
                for j in js:
                    a[j, k] = M[i:i + S.D[y - 1][j]].astype(dt); i += S.D[y - 1][j]
            S.AL.append(a)
        S.canon()

    def canon(S, n=60):
        R = {k: np.eye(m) / m / len(S.D[-1]) for k, m in S.D[-1].items()}
        keep = [None] * S.W
        for _ in range(n):
            for y in reversed(range(S.W)):
                keep[y] = R; q = {}
                for (j, k), m in S.AL[y].items():
                    m64 = m.astype(np.float64); q[j] = q.get(j, 0) + m64 @ R[k] @ m64.T
                R = q
            t = sum(np.trace(m) for m in R.values()); R = {k: m / t for k, m in R.items()}
        S.C = []
        for y in range(S.W):
            c = {}
            for k, m in keep[y].items():
                e, u = np.linalg.eigh((m + m.T) / 2)
                c[k] = ((u * np.sqrt(np.clip(e, 1e-14, None))) @ u.T).astype(S.dt)
            n_ = math.sqrt(dot(c, c))
            S.C.append({k: m / S.dt(n_) for k, m in c.items()})
        S.AR = [S.isoR(y, {(j, k): S.AL[y][j, k] @ S.C[y][k] for j, k in S.AL[y]}, S.C[y - 1]) for y in range(S.W)]
        S.L = S.empty(); S.R = S.empty()
        for _ in range(2): S.left(); S.right()

    def empty(S):
        return {r: {(a, b): np.zeros((m, n, len(s)), S.dt)
                     for a, m in S.D[-1].items() for b, n in S.D[-1].items() if abs(a - b) <= r <= a + b}
                for r, s in S.H.st[-1].items()}

    def advL(S, y, L, A, B=None):
        B = A if B is None else B; out = {}; X = {}
        for r, E in L.items():
            for (a, b), m in E.items():
                for d in (b - 1, b + 1):
                    if (b, d) in A: X[r, a, b, d] = np.tensordot(A[b, d], m, ([0], [1])).transpose(1, 0, 2)
        Bk = {}
        for (a, c) in B: Bk.setdefault(a, []).append(c)
        for (o, r, h), M in S.H.T[y].items():
            if r not in L: continue
            Z = {}
            for (r_, a, b, d), x in X.items():
                if r_ != r: continue
                xm = None
                for c in Bk.get(a, ()):
                    if not abs(c - d) <= h <= c + d: continue
                    v = w(o, r, h, a, b, c, d)
                    if v == 0: continue
                    if xm is None: xm = x @ M
                    k = (a, c, d)
                    if k in Z: Z[k] += S.dt(v) * xm
                    else: Z[k] = S.dt(v) * xm
            e = out.setdefault(h, {})
            for (a, c, d), z in Z.items():
                q = np.tensordot(B[a, c], z, ([0], [0]))
                if (c, d) in e: e[c, d] += q
                else: e[c, d] = q
        return out

    def advR(S, y, R, A, B=None):
        B = A if B is None else B; out = {}; X = {}
        for h, E in R.items():
            for (c, d), m in E.items():
                for b in (d - 1, d + 1):
                    if (b, d) in A: X[h, c, d, b] = np.tensordot(A[b, d], m, ([1], [1])).transpose(1, 0, 2)
        Bk = {}
        for (a, c) in B: Bk.setdefault(c, []).append(a)
        for (o, r, h), M in S.H.T[y].items():
            if h not in R: continue
            Z = {}
            for (h_, c, d, b), x in X.items():
                if h_ != h: continue
                xm = None
                for a in Bk.get(c, ()):
                    if not abs(a - b) <= r <= a + b: continue
                    v = w(o, r, h, a, b, c, d)
                    if v == 0: continue
                    if xm is None: xm = x @ M.T
                    k = (a, c, b)
                    if k in Z: Z[k] += S.dt(v) * xm
                    else: Z[k] = S.dt(v) * xm
            e = out.setdefault(r, {})
            for (a, c, b), z in Z.items():
                q = np.tensordot(B[a, c], z, ([1], [0]))
                if (a, b) in e: e[a, b] += q
                else: e[a, b] = q
        return out

    def shift(S, X, C, name):
        i = S.H.st[-1][0][name]
        e = sum(float(np.einsum('ab,bc,ac->', X[0][k, k][:, :, i], c, c, optimize=True)) for k, c in C.items())
        for k in C:
            X[0][k, k][np.arange(len(C[k])), np.arange(len(C[k])), i] -= S.dt(e)
        return e

    def fix(S, X, name):
        i = S.H.st[-1][0][name]
        for k in S.D[-1]: X[0][k, k][:, :, i] = np.eye(S.D[-1][k], dtype=S.dt)

    def left(S):
        L = S.L
        for y in range(S.W): L = S.advL(y, L, S.AL[y])
        S.fix(L, 'S'); e = S.shift(L, S.C[-1], 'E'); S.L = L; return e

    def right(S):
        S.Rs = [None] * S.W; R = S.R
        for y in reversed(range(S.W)): S.Rs[y] = R; R = S.advR(y, R, S.AR[y])
        S.fix(R, 'E'); S.shift(R, {k: c.T for k, c in S.C[-1].items()}, 'S'); S.R = R

    def hac(S, y, L, R):
        it = [(o, r, h, M) for (o, r, h), M in S.H.T[y].items()]
        D0, D1 = S.D[y - 1], S.D[y]
        RM = {(h, c, d): m.reshape(len(m), -1).T for h, E in R.items() for (c, d), m in E.items()}
        def f(x):
            X = {}
            for r, E in L.items():
                for (a, b), m in E.items():
                    for d in (b - 1, b + 1):
                        if (b, d) in x: X[r, a, b, d] = np.tensordot(m, x[b, d], ([1], [0])).transpose(0, 2, 1)
            Z = {}
            for o, r, h, M in it:
                for (r_, a, b, d), q in X.items():
                    if r_ != r: continue
                    qm = None
                    for c in (a - 1, a + 1):
                        if a not in D0 or c not in D1 or not abs(c - d) <= h <= c + d: continue
                        v = w(o, r, h, a, b, c, d)
                        if v == 0: continue
                        if qm is None: qm = q @ M
                        k = (h, a, c, d)
                        if k in Z: Z[k] += S.dt(v) * qm
                        else: Z[k] = S.dt(v) * qm
            out = {}
            for (h, a, c, d), z in Z.items():
                q = z.reshape(len(z), -1) @ RM[h, c, d]
                if (a, c) in out: out[a, c] += q
                else: out[a, c] = q
            return out
        return f

    def hc(S, L, R):
        RM = {(r, a, b): m.reshape(len(m), -1).T for r, E in R.items() for (a, b), m in E.items()}
        def f(x):
            out = {}
            for r, E in L.items():
                if r not in R: continue
                for (a, b), m in E.items():
                    if (a, b) not in R[r]: continue
                    q = np.tensordot(m, x[b], ([1], [0])).transpose(0, 2, 1).reshape(len(m), -1) @ RM[r, a, b]
                    if a in out: out[a] += q
                    else: out[a] = q
            return out
        return f

    def isoL(S, y, AC, C):
        out = {}
        for k, c in C.items():
            js = [j for j in (k - 1, k + 1) if (j, k) in AC]
            U = polar(np.concatenate([AC[j, k] @ c.T for j in js])); i = 0
            for j in js: n = len(AC[j, k]); out[j, k] = U[i:i + n]; i += n
        return out

    def isoR(S, y, AC, Cl):
        out = {}
        for j, c in Cl.items():
            ks = [k for k in (j - 1, j + 1) if (j, k) in AC]
            U = polar(np.concatenate([AC[j, k].T @ c for k in ks])); i = 0
            for k in ks: n = AC[j, k].shape[1]; out[j, k] = U[i:i + n].T; i += n
        return out

    def sweep(S, k=5, kc=5):
        S.right(); S.left(); L = S.L
        for y in range(S.W):
            R = S.Rs[y]
            AC = ground(S.hac(y, L, R), {(j, q): m @ S.C[y][q] for (j, q), m in S.AL[y].items()}, k)
            C = ground(S.hc(S.advL(y, L, S.AL[y]), R), S.C[y], kc)
            Cl = ground(S.hc(L, S.advR(y, R, S.AR[y])), S.C[y - 1], kc)
            S.AL[y] = S.isoL(y, AC, C); S.AR[y] = S.isoR(y, AC, Cl)
            S.C[y] = C; S.C[y - 1] = Cl; L = S.advL(y, L, S.AL[y])
        S.fix(L, 'S'); S.shift(L, S.C[-1], 'E'); S.L = L

    def energy(S, n=3):
        for _ in range(n): e = S.left()
        return e

    def size(S, y=-1):
        return sum(S.D[y].values()), sum((k + 1) * m for k, m in S.D[y].items())

    def expand(S, m, kmax=9):
        W = S.W; S.right(); S.left(); L = S.L; add = []
        for y in range(W):
            n = (y + 1) % W; D0, D, D2 = S.D[y - 1], S.D[y], S.D[n]; BL, BR = {}, {}
            for q in {j + s for j in D0 for s in (-1, 1)} & {k + s for k in D2 for s in (-1, 1)}:
                if q < 0 or q > kmax: continue
                k = D.get(q, 0)
                js = [j for j in (q - 1, q + 1) if j in D0]
                ks = [p for p in (q - 1, q + 1) if p in D2]
                A = np.concatenate([S.AL[y][j, q] if k and (j, q) in S.AL[y] else np.zeros((D0[j], k), S.dt) for j in js])
                B = np.concatenate([S.AR[n][q, p].T if k and (q, p) in S.AR[n] else np.zeros((D2[p], k), S.dt) for p in ks])
                NL = np.linalg.qr(A, mode='complete')[0][:, k:] if k else np.eye(len(A), dtype=S.dt)
                NR = np.linalg.qr(B, mode='complete')[0][:, k:] if k else np.eye(len(B), dtype=S.dt)
                if not NL.shape[1] or not NR.shape[1]: continue
                i = 0
                for j in js: BL[j, q] = NL[i:i + D0[j]]; i += D0[j]
                i = 0
                for p in ks: BR[q, p] = NR[i:i + D2[p]].T; i += D2[p]
            a = S.advL(y, L, {(j, q): x @ S.C[y][q] for (j, q), x in S.AL[y].items()}, BL)
            b = S.advR(n, S.Rs[n], S.AR[n], BR); G = {}
            for r, E in a.items():
                for (c, d), x in E.items():
                    if r in b and (c, d) in b[r]:
                        z = b[r][c, d]; q = x.reshape(len(x), -1) @ z.reshape(len(z), -1).T
                        G[c] = G[c] + q if c in G else q
            sv = []; F = {}
            for q, g in G.items():
                u, z, v = np.linalg.svd(g, full_matrices=False); F[q] = (u, v); sv += [(-float(t), q) for t in z]
            sv.sort(); room = max(0, min(m - sum(D.values()), max(4, sum(D.values())))); take = {}
            for t, q in sv[:room]:
                if t < -1e-12: take[q] = take.get(q, 0) + 1
            add.append(({(j, q): x @ F[q][0][:, :take[q]] for (j, q), x in BL.items() if q in take},
                        {(q, p): F[q][1][:take[q]] @ x for (q, p), x in BR.items() if q in take}, take))
            L = S.advL(y, L, S.AL[y])
        old = S.D
        S.D = [{q: old[y].get(q, 0) + add[y][2].get(q, 0) for q in sorted(set(old[y]) | set(add[y][2]))} for y in range(W)]
        nL, nR = [], []
        for y in range(W):
            X, Y = {}, {}
            for j in S.D[y - 1]:
                for k in (j - 1, j + 1):
                    if k not in S.D[y]: continue
                    a0, b0 = old[y - 1].get(j, 0), old[y].get(k, 0)
                    x = np.zeros((S.D[y - 1][j], S.D[y][k]), S.dt); z = x.copy()
                    if (j, k) in S.AL[y]: x[:a0, :b0] = S.AL[y][j, k]; z[:a0, :b0] = S.AR[y][j, k]
                    if (j, k) in add[y][0]: x[:a0, b0:] = add[y][0][j, k]
                    if (j, k) in add[y - 1][1]: z[a0:, :b0] = add[y - 1][1][j, k]
                    X[j, k] = x; Y[j, k] = z
            nL.append(X); nR.append(Y)
        C = []
        for y in range(W):
            c = {}
            for k, m_ in S.D[y].items():
                M = np.zeros((m_, m_), S.dt); b0 = old[y].get(k, 0)
                if b0: M[:b0, :b0] = S.C[y][k]
                c[k] = M
            C.append(c)
        S.AL, S.AR, S.C = nL, nR, C; S.pad()

    def pad(S):
        for nm in 'LR':
            X = S.__dict__[nm]; N = S.empty()
            for r in N:
                for k, m in N[r].items():
                    if r in X and k in X[r]:
                        q = X[r][k]; m[:q.shape[0], :q.shape[1]] = q
            S.__dict__[nm] = N
        S.right(); S.left(); S.right(); S.left()

    def truncate(S, m):
        U, V, N, D = [], [], [], []
        for y in range(S.W):
            f = {}; sv = []
            for q, c in S.C[y].items():
                u, z, v = np.linalg.svd(c); f[q] = (u, z, v.T); sv += [(-float(t), q) for t in z]
            sv.sort(); k = {}
            for t, q in sv[:m]: k[q] = k.get(q, 0) + 1
            U.append({q: f[q][0][:, :k[q]] for q in k}); V.append({q: f[q][2][:, :k[q]] for q in k})
            N.append({q: np.diag(f[q][1][:k[q]]).astype(S.dt) for q in k}); D.append({q: k[q] for q in sorted(k)})
        S.AL = [{(j, k): U[y - 1][j].T @ a @ U[y][k] for (j, k), a in S.AL[y].items() if j in U[y - 1] and k in U[y]} for y in range(S.W)]
        S.AR = [{(j, k): V[y - 1][j].T @ a @ V[y][k] for (j, k), a in S.AR[y].items() if j in V[y - 1] and k in V[y]} for y in range(S.W)]
        S.C = N; S.D = D
        ro = lambda X, U_: {r: {(a, b): np.einsum('xa,xyn,yb->abn', U_[a], m_, U_[b], optimize=True)
                                for (a, b), m_ in E.items() if a in U_ and b in U_} for r, E in X.items()}
        S.L = ro(S.L, U[-1]); S.R = ro(S.R, V[-1]); S.pad()

    def setH(S, H):
        same = H.st == S.H.st; S.H = H
        if not same:
            S.L = S.empty(); S.R = S.empty()
            for _ in range(4): S.left(); S.right()
        S.left(); S.right()


# ============================================ PROOF (trusted) ============================================
U = 2.0 ** -53
def gam(n): return 1.01 * n * U
def nf(X): return float(np.linalg.norm(X)) * (1 + 1e-8)

def product(A, B):
    n = A.shape[-1]
    k = (52 - math.ceil(math.log2(n + 1))) // 2
    sa = 2.0 ** (k - math.frexp(float(np.abs(A).max()) + 1e-300)[1])
    sb = 2.0 ** (k - math.frexp(float(np.abs(B).max()) + 1e-300)[1])
    A1 = np.rint(A * sa) / sa; B1 = np.rint(B * sb) / sb
    A2 = A - A1; B2 = B - B1
    C = A1 @ B1; L = A1 @ B2 + A2 @ B
    a1, a2, b, b2 = nf(A1), nf(A2), nf(B), nf(B2)
    C += L
    return C, 2 * U * nf(C) + gam(n + 4) * (a1 * b2 + a2 * b)

def fast_matmul(A, B, nA=None, nB=None):
    C = A @ B
    if nA is None: nA = nf(A)
    if nB is None: nB = nf(B)
    return C, gam(A.shape[-1] + 2) * nA * nB

def isometry(blocks):
    js = sorted(blocks)
    M = np.concatenate([blocks[j].astype(np.float64) for j in js])
    Q = np.linalg.qr(M)[0]
    Q = Q * np.where(np.sum(Q * M, 0) < 0, -1., 1.)
    r = Q.shape[1]
    for last in (0, 1):
        G, e = product(Q.T, Q); G = G.copy(); G[np.arange(r), np.arange(r)] -= 1
        if not last: Q = Q - .5 * Q @ G
    d = nf(G) + e + 2 * U * math.sqrt(r)
    check(d < 1e-6, f'isometry residual too large: {d}')
    out = {}; i = 0
    for j in js: n = len(blocks[j]); out[j] = Q[i:i + n].copy(); i += n
    return out, d

mp.mp.dps = 40
@lru_cache(None)
def cgx(a, ma, b, mb, c, mc):
    if ma + mb != mc or not abs(a - b) <= c <= a + b or max(abs(ma) - a, abs(mb) - b, abs(mc) - c) > 0             or (a + b + c) % 2 or (a - ma) % 2 or (b - mb) % 2:
        return mp.mpf(0)
    F = lambda x: math.factorial(x // 2)
    s = mp.mpf(0)
    q = mp.mpf((c + 1) * F(a + b - c) * F(a - b + c) * F(-a + b + c) * F(c + mc) * F(c - mc)
               * F(a - ma) * F(a + ma) * F(b - mb) * F(b + mb)) / F(a + b + c + 2)
    for k in range(0, a + b + c + 4, 2):
        d = [k, a + b - c - k, a - ma - k, b + mb - k, c - b + ma + k, c - a - mb + k]
        if min(d) < 0: continue
        s += mp.mpf((-1) ** (k // 2)) / math.prod(F(x) for x in d)
    return mp.sqrt(q) * s

def ms(a): return range(-a, a + 1, 2)
@lru_cache(None)
def spin(s, t, mu): return cgx(1, t, 2, mu, 1, s) * mp.sqrt(3) / 2

@lru_cache(None)
def weight(op, r, h, a, b, c, d):
    mh = h; num = mp.mpf(0); den = mp.mpf(0)
    for mc in ms(c):
        md = mc - mh
        if abs(md) > d: continue
        t = cgx(d, md, h, mh, c, mc)
        if t == 0: continue
        den += t * t / (c + 1); y = mp.mpf(0)
        for s in (1, -1):
            ma = mc - s
            if abs(ma) > a: continue
            for u in (1, -1):
                mb = md - u
                if abs(mb) > b: continue
                if op == 'I':
                    if s != u or r != h: continue
                    o = mp.mpf(1); m = mh
                else:
                    mu = s - u; m = mh - mu
                    if abs(m) > r: continue
                    o = spin(s, u, mu) * cgx(r, m, 2, mu, h, mh)
                if ma - mb != m: continue
                y += o * cgx(b, mb, r, m, a, ma) / mp.sqrt(a + 1) * cgx(a, ma, 1, s, c, mc) / mp.sqrt(c + 1)                      * cgx(b, mb, 1, u, d, md) / mp.sqrt(d + 1)
        num += y * t / mp.sqrt(c + 1)
    if den == 0: return 0.
    return float(num / den * mp.sqrt(mp.sqrt((a + 1) * (b + 1) * (c + 1) * (d + 1))))

@lru_cache(None)
def u_(r, h):
    return np.array([[[float(cgx(r, m, 2, mu, h, q)) for q in ms(h)] for mu in (-2, 0, 2)] for m in ms(r)])

SP2 = 2.0 * np.array([[[float(spin(s, t, mu)) for mu in (-2, 0, 2)] for t in (1, -1)] for s in (1, -1)])

def path_ops_eq(paths, right):
    memo = {}
    def op(q):
        if q in memo: return memo[q]
        if q == (): x = np.ones((1, 1, 1))
        else:
            h, o = q[-1]; X = op(q[:-1]); r = q[-2][0] if len(q) > 1 else 0; d = len(X)
            if o == 'I': x = np.einsum('abm,st->' + ('satbm' if right else 'asbtm'), X, np.eye(2)).reshape(2 * d, 2 * d, -1)
            elif right: x = np.einsum('abn,stu,mun->satbm', X, SP2, u_(h, r)).reshape(2 * d, 2 * d, -1)
            else: x = np.einsum('abm,stu,mun->asbtn', X, SP2, u_(r, h)).reshape(2 * d, 2 * d, -1)
        memo[q] = x; return x
    return {h: np.stack([op(q) for q in l]) for h, l in paths.items() if l}


class FastChannel:
    """Exact SU(2)-symmetric right-canonical strip state with reset stationarity and equal-norm operator basis."""
    RESET = 2.0 ** -27
    def __init__(S, AL, log=print):
        S.W = len(AL); S.cache = {}; S.A = []; S.An = []; S.eps = []
        for a in AL:
            out = {}; an = {}; e = 0.
            for k in sorted({k for j, k in a}):
                b, d = isometry({j: m for (j, q), m in a.items() if q == k}); e = max(e, d)
                for j, m in b.items(): out[j, k] = m; an[j, k] = nf(m)
            S.A.append(out); S.An.append(an); S.eps.append(e)
        S.D = [{k: m.shape[1] for (j, k), m in a.items()} for a in S.A]
        check(max(k for d in S.D for k in d) <= 9, 'max virtual spin > 9')
        S.full = max(sum((k + 1) * m for k, m in d.items()) for d in S.D)
        D = S.D[-1]; full = sum((k + 1) * m for k, m in D.items()); p = S.RESET
        def T(q, A, exact=False):
            e = 0.
            for y in reversed(range(S.W)):
                n = {}; le = 0.
                for (j, k), a in A[y].items():
                    if exact:
                        X, e1 = product(a, q[k]); Z, e2 = product(X, a.T); le += e1 * 1.01 + e2
                    else: Z = a @ q[k] @ a.T
                    if j in n: n[j] = n[j] + Z; le += U * nf(n[j])
                    else: n[j] = Z
                if exact: e += le * 1.01 * math.sqrt(max(map(len, n.values()))) + 3.1 * S.eps[y]
                q = n
            return q, e
        A32 = [{k: m.astype(np.float32) for k, m in a.items()} for a in S.A]
        q = {k: np.eye(m, dtype=np.float32) * np.float32((k + 1) / full) for k, m in D.items()}
        for it in range(200):
            n, _ = T(q, A32); t = sum(np.trace(m) for m in n.values())
            d = math.sqrt(sum(float(np.sum((n[k] / t - q[k]) ** 2)) for k in q))
            q = {k: (m + m.T) / 2 / t for k, m in n.items()}
            if d < 3e-7: break
        q = {k: m.astype(np.float64) for k, m in q.items()}
        for it2 in range(400):
            n, _ = T(q, S.A); t = sum(np.trace(m) for m in n.values())
            n = {k: (1 - p) * (m + m.T) / 2 / t + p * (k + 1) / full * np.eye(len(m)) for k, m in n.items()}
            t = sum(np.trace(m) for m in n.values()); n = {k: m / t for k, m in n.items()}
            d = math.sqrt(sum(float(np.sum((n[k] - q[k]) ** 2)) for k in q)); q = n
            if d < 1e-14: break
        S.rho = {k: (m + m.T) / 2 for k, m in q.items()}
        n, e = T(S.rho, S.A, True)
        gap = min(p * (k + 1) / full - nf(S.rho[k] - (1 - p) * (n[k] + n[k].T) / 2
                                          - p * (k + 1) / full * np.eye(len(n[k]))) - e - 8 * U for k in S.rho)
        check(gap > 0, f'not stationary enough: gap={gap}, e={e}')
        S.trace = sum(math.fsum(np.diag(m)) for m in S.rho.values())
        check(abs(S.trace - 1) < 1e-9, f'bad rho trace: {S.trace}')
        S.start = abs(S.trace - 1) + 1e-12
        log(f'strip: at most {S.full} states, iso_err {max(S.eps):.1e}, stationary ({it}+{it2}), gap {gap:.1e}')

    def step_I(S, right, y, X, err, n_obs, consume=False):
        A = S.A[y]; An = S.An[y]; nb = {}; N = {}; le2 = 0.0
        for (j, k) in A: nb.setdefault(k if right else j, []).append(j if right else k)
        for r in list(X.keys()):
            E = X.pop(r) if consume else X[r]; Y = {}
            for (a, b), m in E.items():
                na, n2, cnt = m.shape; M = m.transpose(0, 2, 1).reshape(na * cnt, n2); nM = nf(M)
                for d in nb.get(b, ()):
                    a2 = A[d, b].T if right else A[b, d]; na2 = An[d, b] if right else An[b, d]
                    C, e = fast_matmul(M, a2, nM, na2); Y[a, b, d] = (C.reshape(na, cnt, -1), e, nf(C))
            del E; Z = {}
            for (a, b, d), (C, e, nC) in Y.items():
                for c in nb.get(a, ()):
                    if not abs(c - d) <= r <= c + d: continue
                    v = weight('I', *((r, r, c, d, a, b) if right else (r, r, a, b, c, d)))
                    if v == 0: continue
                    Z.setdefault((a, c, d), []).append((v, C, e, nC))
            del Y; g = {}; g_err = {}
            for (a, c, d), l in Z.items():
                s = l[0][0] * l[0][1]
                for v, C, _, _ in l[1:]: s += v * C
                e0 = sum(abs(v) * e for v, _, e, _ in l) + (len(l) + 2) * U * sum(abs(v) * nC for v, _, _, nC in l)
                a1 = A[c, a] if right else A[a, c].T; na1 = An[c, a] if right else An[a, c]
                q, e1 = fast_matmul(a1, s.reshape(len(s), -1), na1)
                q = q.reshape(len(a1), s.shape[1], -1).transpose(0, 2, 1)
                eb = e0 * 1.0001 + e1
                if (c, d) in g: g[c, d] = g[c, d] + q; g_err[c, d] = g_err[c, d] + eb + U * nf(g[c, d])
                else: g[c, d] = q; g_err[c, d] = eb
            del Z
            for (c, d), eb in g_err.items():
                g_cd = math.sqrt((c + 1.0) * (d + 1.0))
                le2 += (((r + 1.0) / g_cd) if right else g_cd) * eb * eb
            if g: N[r] = g
        loc = math.sqrt(le2) * (math.sqrt(S.full) if right else 1.0)
        return N, (err * 1.00001 + loc) * (1 + 1e-6) + 3.0 * S.eps[y] * (2.0 ** n_obs)

    def step_both(S, right, y, X, lab, err, n_obs):
        A = S.A[y]; An = S.An[y]; nb = {}; le2 = 0.0
        for (j, k) in A: nb.setdefault(k if right else j, []).append(j if right else k)
        outI = {}; outS = {}; r_cnt = {}
        for r in list(X.keys()):
            E = X.pop(r); r_cnt[r] = E[next(iter(E))].shape[2]; Y = {}
            for (a, b), m in E.items():
                na, n2, cnt = m.shape; M = m.transpose(0, 2, 1).reshape(na * cnt, n2); nM = nf(M)
                for d in nb.get(b, ()):
                    a2 = A[d, b].T if right else A[b, d]; na2 = An[d, b] if right else An[b, d]
                    C, e = fast_matmul(M, a2, nM, na2); Y[a, b, d] = (C.reshape(na, cnt, -1), e, nf(C))
            del E; ZI = {}; ZS = {}
            for (a, b, d), (C, e, nC) in Y.items():
                for c in nb.get(a, ()):
                    if abs(c - d) <= r <= c + d:
                        vI = weight('I', *((r, r, c, d, a, b) if right else (r, r, a, b, c, d)))
                        if vI != 0: ZI.setdefault((a, c, d), []).append((vI, C, e, nC))
                    for h in (x for x in (r - 2, r, r + 2) if x >= 0):
                        if not abs(c - d) <= h <= c + d: continue
                        vS = 2.0 * weight('S', *((h, r, c, d, a, b) if right else (r, h, a, b, c, d)))
                        if vS != 0: ZS.setdefault((h, a, c, d), []).append((vS, C, e, nC))
            del Y; gI = {}; eI = {}
            for (a, c, d), l in ZI.items():
                s = l[0][0] * l[0][1]
                for v, C, _, _ in l[1:]: s += v * C
                e0 = sum(abs(v) * e for v, _, e, _ in l) + (len(l) + 2) * U * sum(abs(v) * nC for v, _, _, nC in l)
                a1 = A[c, a] if right else A[a, c].T; na1 = An[c, a] if right else An[a, c]
                q, e1 = fast_matmul(a1, s.reshape(len(s), -1), na1)
                q = q.reshape(len(a1), s.shape[1], -1).transpose(0, 2, 1); eb = e0 * 1.0001 + e1
                if (c, d) in gI: gI[c, d] = gI[c, d] + q; eI[c, d] = eI[c, d] + eb + U * nf(gI[c, d])
                else: gI[c, d] = q; eI[c, d] = eb
            del ZI
            for (c, d), eb in eI.items():
                g_cd = math.sqrt((c + 1.0) * (d + 1.0))
                le2 += (((r + 1.0) / g_cd) if right else g_cd) * eb * eb
            if gI: outI[r] = gI
            eS_map = {}
            for (h, a, c, d), l in ZS.items():
                s = l[0][0] * l[0][1]
                for v, C, _, _ in l[1:]: s += v * C
                e0 = sum(abs(v) * e for v, _, e, _ in l) + (len(l) + 2) * U * sum(abs(v) * nC for v, _, _, nC in l)
                a1 = A[c, a] if right else A[a, c].T; na1 = An[c, a] if right else An[a, c]
                q, e1 = fast_matmul(a1, s.reshape(len(s), -1), na1)
                q = q.reshape(len(a1), s.shape[1], -1).transpose(0, 2, 1); eb = e0 * 1.0001 + e1
                g = outS.setdefault((h, r), {}); em = eS_map.setdefault((h, r), {})
                if (c, d) in g: g[c, d] = g[c, d] + q; em[c, d] = em[c, d] + eb + U * nf(g[c, d])
                else: g[c, d] = q; em[c, d] = eb
            del ZS
            for (h, _), em in eS_map.items():
                for (c, d), eb in em.items():
                    g_cd = math.sqrt((c + 1.0) * (d + 1.0))
                    le2 += (((h + 1.0) / g_cd) if right else g_cd) * eb * eb
        order = {h: sorted(r for q, r in outS if q == h) for h in {h for h, r in outS}}
        N = {}; L = {}
        for h in sorted(set(outI) | set(order)):
            parts = []; L[h] = []
            if h in outI: parts.append((outI.pop(h), len(lab[h]))); L[h] += [q + ((h, 'I'),) for q in lab[h]]
            if h in order:
                for r in order[h]: parts.append((outS.pop((h, r)), r_cnt[r])); L[h] += [q + ((h, 'S'),) for q in lab[r]]
            ks = sorted({k for q, _ in parts for k in q}); N[h] = {}
            for k in ks:
                sh = next(q[k].shape for q, _ in parts if k in q)
                N[h][k] = np.concatenate([q.pop(k) if k in q else np.zeros((sh[0], sh[1], n)) for q, n in parts], 2)
            check(all(v.shape[2] == len(L[h]) for v in N[h].values()), 'path label length mismatch')
        loc = math.sqrt(le2) * (math.sqrt(S.full) if right else 1.0)
        return N, L, (2.0 * err * 1.00001 + loc) * (1 + 1e-6) + 3.0 * S.eps[y] * (2.0 ** (n_obs + 1))

    def half(S, right, sites, stop):
        key = (right, tuple(sites), stop)
        if key in S.cache:
            Nc, ec, Lc = S.cache[key]
            return {h: {k: v for k, v in d.items()} for h, d in Nc.items()}, ec, Lc
        W = S.W; last = sites[-1]; cnt = len(sites)
        if cnt == 1:
            if right:
                X = {0: {(k, k): m[:, :, None] for k, m in S.rho.items()}}; err = S.start; lab = {0: [()]}
                for p in range((last // W + 1) * W - 1, last, -1):
                    X, err = S.step_I(True, p % W, X, err, 0, consume=True)
            else:
                D = S.D[(last - 1) % W]
                X = {0: {(k, k): np.eye(m)[:, :, None] for k, m in D.items()}}; err = 0.; lab = {0: [()]}
        else:
            X, err, lab = S.half(right, sites[:-1], last)
        N, L, err = S.step_both(right, last % W, X, lab, err, cnt - 1)
        for p in (range(last - 1, stop, -1) if right else range(last + 1, stop)):
            N, err = S.step_I(right, p % W, N, err, cnt, consume=True)
        if cnt == 1:
            S.cache[key] = ({h: {k: v for k, v in d.items()} for h, d in N.items()}, err, L)
        return N, err, L

    def density(S, key):
        n = len(key); nl = n // 2; nr = n - nl; cut = key[nl]
        L, eL, pL = S.half(False, key[:nl], cut)
        OL = path_ops_eq(pL, False)
        rho = np.zeros((2 ** nl, 2 ** nr, 2 ** nl, 2 ** nr))
        e_join2 = 0.0; e_rec = 0.0; scale = 2.0 ** (-n)
        if nr >= 6:
            # Stream final right observed site (cut) one input rank r at a time -> cuts peak RSS by >2.5x!
            X, err_pre, lab = S.half(True, key[nl + 1:][::-1], cut)
            y = cut % S.W; A = S.A[y]; An = S.An[y]; nb = {}; le2 = 0.0
            for (j, k) in A: nb.setdefault(k, []).append(j)
            L_mat = {(h, k): np.ascontiguousarray(v.reshape(-1, v.shape[2]).T) for h, d in L.items() for k, v in d.items()}
            del L
            # Pre-collect per-h blocks of E and path labels!
            E_parts = {}; pR_parts = {}
            for r in sorted(list(X.keys())):
                E_in = X.pop(r); Y = {}
                for (a, b), m in E_in.items():
                    na, n2, cnt = m.shape; M = m.transpose(0, 2, 1).reshape(na * cnt, n2); nM = nf(M)
                    for d in nb.get(b, ()):
                        C, e = fast_matmul(M, A[d, b].T, nM, An[d, b]); Y[a, b, d] = (C.reshape(na, cnt, -1), e, nf(C))
                del E_in; ZI = {}; ZS = {}
                for (a, b, d), (C, e, nC) in Y.items():
                    for c in nb.get(a, ()):
                        if abs(c - d) <= r <= c + d:
                            vI = weight('I', r, r, c, d, a, b)
                            if vI != 0: ZI.setdefault((a, c, d), []).append((vI, C, e, nC))
                        for h in (x for x in (r - 2, r, r + 2) if x >= 0):
                            if not abs(c - d) <= h <= c + d: continue
                            vS = 2.0 * weight('S', h, r, c, d, a, b)
                            if vS != 0: ZS.setdefault((h, a, c, d), []).append((vS, C, e, nC))
                del Y
                # Scalar branch (h = r)
                gI = {}; eI = {}
                for (a, c, d), l in ZI.items():
                    s = l[0][0] * l[0][1]
                    for v, C, _, _ in l[1:]: s += v * C
                    e0 = sum(abs(v) * e for v, _, e, _ in l) + (len(l) + 2) * U * sum(abs(v) * nC for v, _, _, nC in l)
                    q, e1 = fast_matmul(A[c, a], s.reshape(len(s), -1), An[c, a])
                    q = q.reshape(len(A[c, a]), s.shape[1], -1).transpose(0, 2, 1); eb = e0 * 1.0001 + e1
                    if (c, d) in gI: gI[c, d] = gI[c, d] + q; eI[c, d] = eI[c, d] + eb + U * nf(gI[c, d])
                    else: gI[c, d] = q; eI[c, d] = eb
                del ZI
                for (c, d), eb in eI.items():
                    le2 += ((r + 1.0) / math.sqrt((c + 1.0) * (d + 1.0))) * eb * eb
                if r in pL and gI:
                    E_sl = np.zeros((len(pL[r]), len(lab[r])), dtype=np.float64); e_h = 0.0
                    for k, rk in gI.items():
                        if (r, k) in L_mat:
                            Ek, ek = fast_matmul(L_mat[r, k], np.ascontiguousarray(rk.reshape(-1, rk.shape[2])))
                            E_sl += Ek; e_h += ek + U * nf(E_sl)
                    e_join2 += e_h * e_h
                    E_parts.setdefault(r, []).append(E_sl)
                    pR_parts.setdefault(r, []).extend(q + ((r, 'I'),) for q in lab[r])
                del gI, eI
                # Vector branches (h in r-2, r, r+2)
                by_h = {}
                for (h, a, c, d), l in ZS.items(): by_h.setdefault(h, []).append(((a, c, d), l))
                del ZS
                for h, items in by_h.items():
                    gS = {}; eS = {}
                    for (a, c, d), l in items:
                        s = l[0][0] * l[0][1]
                        for v, C, _, _ in l[1:]: s += v * C
                        e0 = sum(abs(v) * e for v, _, e, _ in l) + (len(l) + 2) * U * sum(abs(v) * nC for v, _, _, nC in l)
                        q, e1 = fast_matmul(A[c, a], s.reshape(len(s), -1), An[c, a])
                        q = q.reshape(len(A[c, a]), s.shape[1], -1).transpose(0, 2, 1); eb = e0 * 1.0001 + e1
                        if (c, d) in gS: gS[c, d] = gS[c, d] + q; eS[c, d] = eS[c, d] + eb + U * nf(gS[c, d])
                        else: gS[c, d] = q; eS[c, d] = eb
                    for (c, d), eb in eS.items():
                        le2 += ((h + 1.0) / math.sqrt((c + 1.0) * (d + 1.0))) * eb * eb
                    if h in pL and gS:
                        E_sl = np.zeros((len(pL[h]), len(lab[r])), dtype=np.float64); e_h = 0.0
                        for k, rk in gS.items():
                            if (h, k) in L_mat:
                                Ek, ek = fast_matmul(L_mat[h, k], np.ascontiguousarray(rk.reshape(-1, rk.shape[2])))
                                E_sl += Ek; e_h += ek + U * nf(E_sl)
                        e_join2 += e_h * e_h
                        E_parts.setdefault(h, []).append(E_sl)
                        pR_parts.setdefault(h, []).extend(q + ((h, 'S'),) for q in lab[r])
                    del gS, eS
                del by_h; gc.collect()
            del L_mat
            loc = math.sqrt(le2) * math.sqrt(S.full)
            eR = (2.0 * err_pre * 1.00001 + loc) * (1 + 1e-6) + 3.0 * S.eps[y] * (2.0 ** nr)
            OR = path_ops_eq(pR_parts, True)
            for h, parts in E_parts.items():
                Es = np.concatenate(parts, 1) * scale; ol_h = OL[h]; or_h = OR[h]
                x1 = np.tensordot(ol_h, Es, ([0], [0]))
                add = np.einsum('abmj,jcdm->acbd', x1, or_h, optimize=True)
                e_rec += gam(len(pL[h]) + len(pR_parts[h]) + h + 4) * nf(ol_h) * nf(Es) * nf(or_h) + U * nf(add)
                rho += add
        else:
            R, eR, pR = S.half(True, key[nl:][::-1], cut - 1)
            OR = path_ops_eq(pR, True)
            for h in list(L.keys()):
                if h not in R: del L[h]; continue
                ks = [k for k in L[h] if k in R[h]]
                E = np.zeros((len(pL[h]), len(pR[h])), dtype=np.float64); e_h = 0.0
                for k in ks:
                    lk = L[h].pop(k); rk = R[h].pop(k)
                    xk = np.ascontiguousarray(lk.reshape(-1, lk.shape[2]).T)
                    yk = np.ascontiguousarray(rk.reshape(-1, rk.shape[2]))
                    del lk, rk
                    Ek, ek = fast_matmul(xk, yk); del xk, yk
                    E += Ek; e_h += ek + U * nf(E)
                del L[h]; del R[h]; e_join2 += e_h * e_h
                Es = E * scale; ol_h = OL[h]; or_h = OR[h]
                x1 = np.tensordot(ol_h, Es, ([0], [0]))
                add = np.einsum('abmj,jcdm->acbd', x1, or_h, optimize=True)
                e_rec += gam(len(pL[h]) + len(pR[h]) + h + 4) * nf(ol_h) * nf(Es) * nf(or_h) + U * nf(add)
                rho += add
        e_join = math.sqrt(e_join2)
        err = (2.0 ** nr * eL + 2.0 ** nl * eR + eL * eR + e_join) * 1.001               + 2.0 ** (n / 2.0) * (e_rec + 4 * U * nf(rho)) + 2.0 * S.RESET * (key[-1] // S.W + 1)
        gc.collect()
        g = list(range(n))
        return rho.reshape([2] * (2 * n)).transpose([v for i in g for v in (i, n + i)]).reshape([4] * n), err


OPS = [np.array([[0, .5], [.5, 0]]), np.array([[.5, 0], [0, -.5]]), np.array([[0, .5], [-.5, 0]])]
SDOT = sum(s * np.outer(o.reshape(4), o.reshape(4)) for s, o in zip((1., 1., -1.), OPS))
TRACE = np.array([1., 0., 0., 1.])
SZ4 = np.array([0.5, 0., 0., -0.5])

def orthogonal(G):
    G = np.array(G, dtype=np.float64)
    for _ in range(60): G = 1.5 * G - .5 * G @ (G.T @ G)
    P_gtg, e = product(G.T, G)
    d = nf(P_gtg - np.eye(len(G))) + e + 2 * U * math.sqrt(len(G))
    check(d < 1e-10, f'orthogonal residual too large: {d}')
    return G, d

def verify_cg_step_orthogonality(max_j=6):
    """Verify exact 40-digit unitarity of every spin-1/2 Clebsch-Gordan coupling step j x 1/2 -> j+-1/2."""
    for j in range(1, max_j + 1):
        for M in range(-j - 1, j + 2, 2):
            rows = [(j1, M - s, s) for j1 in (j,) for s in (1, -1) if abs(M - s) <= j1]
            cols = [jn for jn in (j - 1, j + 1) if jn >= 0 and abs(M) <= jn]
            check(len(rows) == len(cols), 'CG block dimension mismatch')
            mat = [[cgx(j, m, 1, s, jn, M) for jn in cols] for _, m, s in rows]
            for c1 in range(len(cols)):
                for c2 in range(c1, len(cols)):
                    ip = sum(mat[r][c1] * mat[r][c2] for r in range(len(rows)))
                    check(abs(ip - (1 if c1 == c2 else 0)) < mp.mpf('1e-35'), 'CG step not unitary')

def build_exact_cg_n(n_spins):
    """Build exact n-spin SU(2) Clebsch-Gordan basis C (2^n x 2^n) in 40-digit mpmath and certify ||C - C_exact||_F."""
    Js = list(range(n_spins % 2, n_spins + 1, 2))
    paths_by_J = {J: [] for J in Js}
    def dfs(path):
        if len(path) == n_spins: paths_by_J[path[-1]].append(tuple(path)); return
        for nxt in (path[-1] - 1, path[-1] + 1):
            if nxt >= 0: dfs(path + [nxt])
    dfs([1])
    dim = 2 ** n_spins; C = np.zeros((dim, dim), dtype=np.float64); slices = {}; ci = 0; err2 = mp.mpf(0)
    for J in Js:
        st = ci; mult = len(paths_by_J[J])
        for path in paths_by_J[J]:
            for M in range(J, -J - 1, -2):
                for idx in range(dim):
                    s = [1 if ((idx >> (n_spins - 1 - k)) & 1) == 0 else -1 for k in range(n_spins)]
                    if sum(s) != M: continue
                    val = mp.mpf(1); mc = s[0]
                    for k in range(1, n_spins):
                        mn = mc + s[k]
                        val *= cgx(path[k - 1], mc, 1, s[k], path[k], mn)
                        if val == 0: break
                        mc = mn
                    v_fl = float(val); C[idx, ci] = v_fl
                    diff = val - mp.mpf(v_fl); err2 += diff * diff
                ci += 1
        slices[J] = (st, mult, J + 1)
    check(ci == dim, f'CG basis dim mismatch for n={n_spins}')
    P, ep = product(C.T, C)
    orth_err = nf(P - np.eye(dim)) + ep + 2 * U * math.sqrt(dim)
    check(orth_err < 1e-13, f'CG basis orthogonality check failed: {orth_err}')
    delta_C = float(mp.sqrt(err2)) * (1 + 1e-6) + 1e-30
    return C, slices, Js, delta_C

def build_su2_gate_n(q_blocks, C, slices, Js, delta_C, n_spins):
    dim = 2 ** n_spins; B = np.zeros((dim, dim), dtype=np.float64); dB2 = 0.0
    for J in Js:
        st, mult, deg = slices[J]
        Q, dQ = orthogonal(q_blocks[str(J)])
        check(Q.shape == (mult, mult), f'gate block shape mismatch J={J}')
        dB2 += deg * dQ * dQ
        B[st:st + mult * deg, st:st + mult * deg] = np.kron(Q, np.eye(deg))
    delta_B = math.sqrt(dB2) * (1 + 1e-6)
    X, e1 = product(C, B)
    dX = e1 + delta_B + delta_C * (1.0 + delta_B)
    U_mat, e2 = product(X, C.T)
    dU = e2 + dX * (1.0 + delta_C) + delta_C
    check(dU < 1e-11, f'gate error too large: {dU}')
    return U_mat, dU

def fold_gate_certified(U_mat, dU, n_spins, ops):
    out_ops = {pos: op for pos, op in ops if pos < n_spins}
    check(all(pos < n_spins for pos, _ in ops), 'folded gate op on input leg')
    u_nrm = math.sqrt(2 ** n_spins)
    if len(out_ops) == n_spins:
        diag = np.ones(1, dtype=np.float64)
        for k in range(n_spins):
            diag = np.kron(diag, np.array([1.0, 1.0]) if out_ops[k] == 'TR' else np.array([0.5, -0.5]))
        dmax = float(np.abs(diag).max())
        M, e_prod = product(U_mat.T * diag, U_mat)
        err_F = e_prod + dmax * dU * (2.0 + dU)
        p = [v for i in range(n_spins) for v in (i, n_spins + i)]
        return M.reshape([2] * (2 * n_spins)).transpose(p).reshape([4] * n_spins), err_F
    else:
        free_out = [k for k in range(n_spins) if k not in out_ops]
        tr_out = [k for k in range(n_spins) if k in out_ops]
        diag = np.ones(1, dtype=np.float64)
        for k in tr_out:
            diag = np.kron(diag, np.array([1.0, 1.0]) if out_ops[k] == 'TR' else np.array([0.5, -0.5]))
        dmax = float(np.abs(diag).max())
        nf_out = len(free_out); nt = len(tr_out)
        Ur = U_mat.reshape([2] * n_spins + [2 ** n_spins]).transpose(tr_out + free_out + [n_spins]).reshape(2 ** nt, 2 ** (nf_out + n_spins))
        X, e_prod = product((Ur * diag[:, None]).T, Ur)
        err_F = e_prod + dmax * dU * (2.0 * u_nrm + dU)
        X = X.reshape([2] * nf_out + [2] * n_spins + [2] * nf_out + [2] * n_spins)
        p = [v for i in range(nf_out) for v in (i, nf_out + n_spins + i)] + [v for i in range(n_spins) for v in (nf_out + i, 2 * nf_out + n_spins + i)]
        return X.transpose(p).reshape([4] * (nf_out + n_spins)), err_F

def contract_certified(tensors, errs, steps):
    T = [(a, e) for a, e in zip(tensors, errs)]
    for i, j, ax_i, ax_j, n_sh in steps:
        A, eA = T[i]; B, eB = T[j]
        C = np.tensordot(A, B, (ax_i, ax_j))
        a, b = nf(A), nf(B)
        eC = eA * b + a * eB + eA * eB + gam(4 ** n_sh + 2) * a * b
        hi, lo = max(i, j), min(i, j); T.pop(hi); T.pop(lo); T.append((C, eC))
    check(len(T) == 1 and T[0][0].shape == (), 'contraction did not reduce to scalar')
    return float(T[0][0]), T[0][1]

def certified_upper(AL, gates_Q, plain, cones_sz, log=print):
    verify_cg_step_orthogonality(6)
    ch = FastChannel(AL, log); W = ch.W
    cg_bases = {n_s: build_exact_cg_n(n_s) for n_s in set(GATE_SPINS)}
    gates = [build_su2_gate_n(q, *cg_bases[n_s], n_s) for q, n_s in zip(gates_Q, GATE_SPINS)]
    log(f'gates: (6,6,7,7) exact SU(2) orthogonal gates, max ||U-U_tilde||_F = {max(d for _, d in gates):.1e}')
    need = sorted({tuple(q[1]) for c in cones_sz for q, _ in c if q[0] == 'R'}
                  | {(p, q) for p, q in plain}, key=lambda k: (-len(k), k))
    D = {}; t = time.time()
    for k in need:
        got = None
        for q in D:
            for s in (-W, 0, W):
                if got is None and {p + s for p in k} <= set(q): got = (q, s)
        if got:
            X, e = D[got[0]]; keep = {p + got[1] for p in k}; e_tr = 0.0
            for i in reversed(range(len(got[0]))):
                if got[0][i] not in keep:
                    X0 = X[(slice(None),) * i + (0,)]; X3 = X[(slice(None),) * i + (3,)]
                    e_tr = 2.0 * e_tr + U * (nf(X0) + nf(X3)); X = X0 + X3
            D[k] = (X, e + 2.0 ** (len(k) / 2) * e_tr)
        else:
            D[k] = ch.density(k)
            if len(k) > 2:
                log(f'density of {len(k):2d} spins, err {D[k][1]:.1e}, {time.time()-t:.1f}s')
    del ch; gc.collect()
    tot = 0.0; err = 0.0
    for p, q in plain:
        X, e = D[p, q]; tot += float(np.sum(X * SDOT))
        err += 0.75 * e + gam(18) * nf(X) * nf(SDOT)
    fcache = {}
    for terms in cones_sz:
        folded, steps = compile_cone(terms)
        arrs = []; errs = []; strip_errs = []
        for name, ops, _ in folded:
            if name[0] == 'G':
                gid = name[1]; key = (gid, ops)
                if key not in fcache:
                    fcache[key] = fold_gate_certified(gates[gid][0], gates[gid][1], GATE_SPINS[gid], ops)
                arrs.append(fcache[key][0]); errs.append(fcache[key][1])
            else:
                Rarr, eR = D[tuple(name[1])]; strip_errs.append(eR); e_op = 0.0
                if ops:
                    for pos, op in reversed(ops):
                        vec = SZ4 if op == 'SZ' else TRACE; vn = nf(vec)
                        e_op = e_op * vn + gam(6) * nf(Rarr) * vn
                        Rarr = np.tensordot(Rarr, vec, ([pos], [0]))
                arrs.append(Rarr); errs.append(e_op)
        v, e_c = contract_certified(arrs, errs, steps)
        e_rho = 0.75 * strip_errs[0] if len(strip_errs) == 1 else 0.75 * (strip_errs[0] + strip_errs[1] + strip_errs[0] * strip_errs[1])
        tot += 3.0 * v; err += 3.0 * e_c + e_rho + 4 * U * abs(3.0 * v)
    return tot / W, err / W + 1e-14


# ============================================ DATA AND MAIN ============================================
PAYLOAD_B85 = """
{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;5|DQK3xDkh=im<R5VSlw<EKjI<Q#bliDw@(%bq!l$K`5u5Y&1=Q&w|T{E#+?Z<nUQecl&eOY5V9hYGB&t}I7y+*@P
g|#91$;MxVlX2s+(m`aR-C|&BNjjR0U-d;)lv26dpIX~PLa3zT5`M0?Ro`U9T$5ZJS?0gcyr%sKUJ$#XCmme4_Qsk|CauzpbH$%P$|=E!`!?vA%|l~z-*(0b
Gi|rUDu4P89j-g0fsVl#J=9)04ED%v$@~Wppv!xRnJ1g!+-QcyKpU6k^!a~BA(~JzkS4MOuh&j0=B}XLG34~oeNc&=e708e4E~cFgLbArl45_M0NS&YAiRSZ
icze$saI;k8Cs2lx@7ACMqa_Un>$rzxErDH?I|KW)4zX^6p6I__Iduvxrh+o8e~tA`$xm%ds54p_iOHgUgz|GRZJQ~N8WjFs2{1zlQPjUC#|BusLBO}i{+h3
YZJ^v&7D|LA+5hYf04X?Ge*Qt&HcV&GG)y>jXYI~atD4XPJ;{NijDi{^LX5Li-Uai{^5U3lfxpxD&i7y2kE@UOIn%VHq4*W3=z91n43y#)Yy23o0~orZC1o*
cbFU5M5&@Pn?<{ENz$A(BXg}KxM&$R>%VjY!~J0tCp<3JrYXv|eofo_$GpoT*C(UPn1B{I*R~e@N5U1XT#q;-(*Yyz?QmLSY!`q3nJ0dYjVZ9DfPqI}^2++D
kk|nW%R=n-5<^uBWFLuoc(h_SK#0O&H~KUh-lm{nXGr*s1;#4|Sfm5Ba%b9be-`e5rd~$-tWLEHw_#u+y0vgl%5WptTqtUkVlv2ezETpHR4OYaC~3a!I?;<d
$`LX}=4?B6ckQR7CT$4e_k_xFXYYh>vi_%8+8{;h2<hmVuA~AEPxEr=*@Kc<(KvX7W4Xe6#DB_YvYT(dQfw0OdvWR-nFk@dzK7>3=>t@da<39U*3bJ7xsu<P
XG1Aa!39O~^9(4G?<B0<8?RXH?6MxgRa>t!(|$3xcD_J4*rCd3;FMVOiKOUe1o*I47|$YOt#BNwld_UWU^kI_iR=)bR~lbJkj-{n!FsD^4T4i^!_-naqDn*Q
m_{PnhCdF=UOfR+H9d9iI7I~_;eI7kt(@g?@s}L&Ql5*U-%))^^z-ehVd7M{sF~M1$NR!H;-UY({x(AbD{g6#7ke8E&pdgobZ66##PQL-!v4{7fek5YIi9*$
gBUftgU}%UjGI{^qOh{)tAL0w_eY;k&T_+-nKd6CNFVZX6fC%d{Ud;9CZOW7%IA(CeHA5hP`eemwP!d2>YQ@*9oF_40udI;Z(0l5qP0q206(4}e)WiJE-h1?
N^!WnQAo)wz~)z_l8Ju`nXbZt6`8JRQE{B_o%|UQEM8A{K6mw0)RTiM&~`!J&HI7b@is1gQ0A=7hOp7;(f}z$o-{lK`t|ly95QQoW@PlvGX$)d!g7a9oT;b*
Ay12NV$X!dH-M$5K$7?IrL->jebXWQ+L)q#52|stl@i;oxfG|O;wL!WKwsvND%>D1s~vZ9%ZWIA@L}~C^6OY#rh5j}>gV^_|ELYjwYgSWxF1G1C43q1rHwmb
3dN><=T7h*#wn8s<z24vHpaI3SMC&rY##1sDD=JG?oFQt$Io><=R&A3r0a6KRGp%weW6jL<!M5?b3D7X8K9R$?UzXyk2jA%%8Ar6Plc7r;gZ~&%O@{Y>&UyO
a6cupJZ!j6!9zwwiZ@bW16XoT_^4ZdmhlSMPL}D#6;ApC)e_?AMpV=rt?Iu;Sf+-PrWXVY?HOSD+_(^rEpefoP<TwubtwF?J0uQ?E!YxGRV`Tj?=Y4C+%-)b
#5W(30<L1GrLZR*gy0Ho2ET4cb94ygt4r)-*9gGe0u~<yluPFxJ4D_J_4>&ed}Xl|W6kgV9h~1Cv0Fm}&hp_{I<w~@J%<$BWmgB?zO)xF3c(^PB!BhXHeL+6
CZFzde9G3wTu5r-mvJGHegf?}F~_tgAdE=iq2cDX$T3Tj_o%WCLa2KWE?)v+)7>Cbg4Fr)eDcajG=d)Tvf%*=o12*Zsttg0amU=UhQ{pt$4ERUK+6Bt;8_XP
?S;L|`F_c%xoZk;66B#$@6kp%3dk>|@%x2a{y02|IsMe4xK$}l#&?s2;cL>~R6o;9?yb137|E#yu3jN|9P>GDf<c?=**k$9UM@1GA)@KlGn242dCjQ%1E)zD
K2*BL6f0aO9H35PXuG-*GVjbphfA|ow-+TYDbJh_Ti;&vM`zV|^bBo_*CW+_YC&_?-^gdggKOMx(=Pzm>jPbB0q%A$9SGLDD9^1r>te6@ePtFtNS+2c0WQel
4%=~|vBs5a5f(sEq<o@;FNRCSM9*hjd|chFkbnjpow^HzFEse}mr|$rF>vf^*E@~c0$fA8#^^wP3D-UifjOTNND7g#tSAqYXs~-nV}N=DQuoZ^ZU7tbOL9pe
`U))v2y}Hk1eC{W%9+4>;bo!}C=~hvh)e0TL!d9T-v+zM?$a$aY>wg4`Ih!NO>yI{?a@V9&Tn}ScU0|n!!UcA>5K<jUs5K9I%W`^^3>gayqUPA&ltwCMRf4t
gHOv=ZX%OMpQC#rZ$nJDDWhph>nY7}@l5J7$Bv*+m-e6pJ@URnuyl)Gt=k<;ljX0aU#W|Lt-~}WN}q(RuH4QkGUE}DClxDz(%-~S=Z=J62Q8gJOVAiXrnO(1
CRv*KnQmVSW0PRHsd;<7*Ime;i3|MAz!XHlFHpX|#xtce9QJ}H=hFuKE<zeH8IA>fA#i}u(iGMYrn<T9sq05$J;Pt)6^Lr+AXo3j=cA)9{72nG4gi<581nyd
pWeODBw_ozeSU(LAP)Ho)HC+6Lc6>U?|DiD97n36fL$6+4BWfCsCv~2H^@Ms^+05@m}k+k<P4ge4#o_X|NCAu4!G7if&5*7TKg{9`*bm<MRv}V(cu_vfx>*z
UYJgE+W?_LQ}Sm>Y_qBSMHV`AzfVg-C6SkY3UWEzS1dfRqUOg!)i<0FnT4-UQ&}U!H8etsa+ih8j6A<tceCEL^{mf4c9!t#A#6LjudO62zg5#1!J<~t8E(mS
5{XF(p*q%uXFkuGC}s`^C^L2>o%+o0Ztrp*YsKUd9MdXblULW$&<a|_fykd1l5~kqn*DBQXaAjA4S!e9=qSn87zl0!YB!>NZHV9Ya<G+TC&(RSoC@cK>9TsU
x7&&yW^rVBjvV!RJ^kj7R-LO`3Yd|2xSWhycL5aI-r+@1L6(bWuFn%DTLa%}4n?3!ssIezpd=;?(YTQxcK7t?W`sAeAEzETo6wOoFY>;2LoMLb5sDo<j1lZy
(}2!;ySn+dP27ty!{iOp!RknF(2hQ3kA$fsN{KRLwA(?d`N@AYXMt^_HhBW`xDx0Yv{mPpIRn-AL%6a0?fq7{435V`ea$mElOdv2Lzq!e&R<uK*lH;x9@I>2
r3GF-X;gw$Leh>`4!#C#(|aT>Qm;}QYOK+o^t?1=xQ~*}Yh@;Wwq!v1L&B+Lq%Nc+MJOr%N?y%qlTQ6u|A}4~yE0OFt2CWM+1b(D_C=vVAPMZ)E4cdcz|Ibq
G)}6aLrS1g2D|tjk%s{;d5X&y>am%E<?md{`SM$FlW#u&&*scjO3Tlt%FxJPCN_8RV2IsKn=;|6kRh2W;X{DuSW)8a;Y3M09NH2{58aQ8nJmS$Dg`c9L6-)<
uh4f#?OUK5SNjn8PReV0rjb_p`jrHYi?}nco2HL3+6F|>-w*p06SOS1Lx+}x2G+&;{G<JtAUa0;fv(}6R&e9(D&2%q*V}$hf)Fy&TyxUxfcUp7T6wf_zf=w{
Y*5V}%JOdVqSRKBYwXC-eM#hchluiZ0UtufOMJ?4jf1*dd5_w5snuy-@=&2~0u|RuZvob<B$sFfqSI~B5r|xgTfLAYa}t8+QTrL<8)I057uGl09~&m>S5R83
@NCbOw^5jv`F$q27{Ur+sB0UQ5lq8LtbNv_PCD_0Y<v8Jv3bHmJY~V#Fu{NMtQ+2ssp#A44_fw&GEC=qLER%Al)1N3oe_NnKsw2e)g>snh)m7iDF4<jI$A{X
-WHL^@ASf+9~CaC5g_ObX7iuZ{kF%(jV@$u<GLvDZe)N8v{aKyU=GtCMm-*fno<N&=I-b2ljPLwk$s(uZ35#6MFC7~ls`BuBuJy@Yg*my<uAoH*gffkc)VN-
78K&C_D>n&1m7I%t&!AcHX(p;9;o%C`(m@=rieM9k5AvO+6n`Gtt~6I(kQm6X$DPND3r@LI-P;)ZFgLXJHhadmVtVW75j-ebFNn`UlJWctlB4kHB9u{;ZZFc
upLUjd$)Bh@&Z6_!75MDoWzvwmoJMM^`;jDM@_R8J&c3odDB+WjVyKj`E<VE)GFj&#rIX%DsZD(N{M&qA7AkZ65DhcFo<C6ZfTa{19){`u##Sc`mp8B9`uN6
zkggivr{&R9*+IHH?fhE;fF)lNw-A;t8wJUK3KnK#2USlDTM~W*jfc7{Z~K0U3R0o5SwJC^-Yw12}$f+fBJCr_#8Un3qw+I!J*tA)hGH;yRfdX<!13E3^|nZ
k)r9bZK-VUZ(^)ZGq^kU{Be5covhGP`)!IC#k=q<K$3wYp53|*rj<v<iKTZhi$)m%2tx;}{<K=hQ03u|sSXshHml<w$5K*j>Z+ROS{$nI(B^oRN5-w7SQ@3w
3Age~t%9_Kt1F}`<Rg1;c7V}s-<GfWlpH|>)bb8gZ+q{L%P~S&$si`)W7$r64NQ1?UAK7@3oi!yG?K3E^qC%Z$iO<e3LI=->WTNNKqA-;GqdjGse#0hxq=25
$IQ<NkEvWt1H&f&2guQl4YMGXhDxl=@Gy5PL|MoLp~$Noso#HZPg}3RYqzy!Ap0FyF}buRPIxu?jPYjY)p=I*yHG0BGk^Caqz_W1rH%1!I9%Tsi|a`Jr9Oyk
z-y)G@+om0Nd;pcT||A=q@yI<SLE$h9>Enfb}h(L1%)~>(&rqq@hfelrRK7ZShzc!9fMPc_#2tUgZLxBI|#hxi_>&f=gVGkUneEJ)fJf324^0IB$^!z{<qm8
90Pr~K-j9Zaz}%Zs3>x*j#bKCSJgUc+jIjI@@z(f^ZwP-HHsXThTT%r_$4bnyV+-<h+rGlaWTLP;LRN1%%FD_JSS3c^>jn+mA?{nIoth-lJSm?yro3phZGo{
t@VS8{?cz^nco3E*^h8+;Tgt)U3Py8HYRY6?K+G~MJTC*szGR$&ELbmCBBdt?MT457{w(FdOxMA1ocU+7=FweIbPFxM?&|0$Iq1YRL)S5srKC~y#z$rM<82s
S9MKSRuAixukt}VrDb3<#W=q>p5N{8%qEEMFl_0|<k`l~24F<rVWywTJ`*9&HKW{crMEKBADlJHo|&Hn>s#8?#CxdxC6n9*7`Y!Fl^GgYUZP@R@#1zOIw7vB
k|x{<$Sx}}QiU-&6Zcv_vM%$5+Kxm}WiQUcqfw`JJpY4%w{Lc@Fr{$7$BCD`m1-NkM;L0t(Z^!a&mEu-5U6)nHYZ(HZo*n#gfeTvHc5D&vqDX$oU^IrW=qQ4
8!!$@kujC2g$f0b7<fwP-!IxyP1Lw+E?}8VR5usgs!hi$?rVw;!g$m%(j{(GyEo1A#2+(a?2y1l;qdAo>}$05%mj9PafAC`YEU@cD|{rRZHUjKhBnSTN3Pbo
_ty?UFXk~;SUX2mWcDK2s2mG?fFqMzc%$>5P}#~(waw<#n+euZN<N{Vw|x*4awhj+?M*vJTrxvbCG{(4pXz3*0orJ5LID_hbn~Z0$-?dR3jkN&(WMVgAM6Lt
aXM|<rMtV3dRh$1gxh@L%qk&ezETF8hHpjw5M=t?vWQ>qyk_IcVP968lNP&rZZ42wkr?MeKOq&KDg)C}^mI$A#TxXBu>Zi2F~gdoLbi#y?)zb-IDv)aX3?9O
;3X$sPlsp?h%cW>IX{9>zZF=q#<>;5BN<smMQE>tRmxz(duvA3JV+SW^NoJtNrojHYVTM0UeWdM-(U8*OW38Jr1}TflhmDd<tvlKM66A_6Qii{&MM#zME6XO
_mIiK)OR{1=dC5$8V(^D0NU;<^q?Xiw5C&9b3<1!W1WZBl46j@u$7o&W^t#5M^LFlI@8_dbCL%OkSbjtQP5JXNrj}7qKP|^eFV+b@o7u17KqE0l329@+)P!C
+e7%MuSXXMuxNaMb18BFK0B~OOh`pjPyBhmVo&BNry(XkXSC28D!8=-#A0T@(s{5AhF9A$YXmqy`t){pkMvKce7?Yg)zT&+)CI3@lxXO(_p|+yTQf4LDpvb5
hU2tCZP#fT9Tk~BN?||;{Y_*?O6+#~$KEbkkIzoWMm(x?eyjMyUfRQbvt@|fcA{T929QB6{6&|Szqbr|t-l7ulvcc#(z9~pkNtNgmO^YT7~rj|Rm{_2`!zl@
q3fAd!cgJxPc(g}@@9drQ2!Whm?_@UF4z2f{y1m4xL_N?IeKXe`d)-E0S)-kDEE(FRx?D~`J9ECvE=V#@euCvd_Kpph1Fd9CB0|-7mH;igbGktl^;CWYqSkM
NxS14PPY!I4U<3iOpB{$NQ6AksIU8MrXl?SMTI%<?Uo6a{84M!WrbZx?q_!X3o&fg&%?H+2`8h!aM}o|111$wbmD@E;VrqZ>&1(NF7dDO6lV{=P5R!D8&yLk
4gOtMiB6L2mg1wDExy0XTiHE}f&bEHYhU(~QNPtsRDrnZ$MxX%c#-i!03x!q`|t+?b3M({T5=&hQ_7~hX*AlJgFF2^MsVac{D@VRADh@xAieY@3pZ`ixDMji
C!apk;-kd4i!P1M_~|MdbeLa9wV=sYZSbR^rq#q+H@Z>iNLpVV8D=vAqEDZF>wECeuRg+WV{%e)A0IgGP3w}q^=tOy-(W{V<JK+d)wM_0i-tk@!E{~g|J-3V
6-EJ$sj2xI1dOsCLAE~3YOK1tkbvJyV?^<j6<4=CB04roZS<&}G_Qy`zwZ;>W-^C8l~G_^P%mQ2M=1uH{pNycQoTv;+Cybox4}KX_*wxmNz04&?<HMhQWihG
c3mRWc8Au{<(Np+{i}k`*+Mc)eApU<Pu~*6PF2(`?A?-Fto1WHw&G=Spg>2#&wcIAyiQ3sWZueW$_sPDue>wg_?|C8`vr*bR=<6$*|;AV%#Zb`KYp~N-4TTq
)K<N~CXZ%wz1gc*o~Oyq#XG&d_j?s~PNuElpEFSQEzthck=uy?YX?1I_=Bs4!sQ{z&LA1(cU^wVtS8r^yxkm@utR+;*s!KRfeiICp=y|L$j_2E%7!E~>v5!4
?jDT0mE3*y|0;HZg0#oG^B`ITHLYaPXJHF{{fs)1EO>B1X^iEP;seYI(r&)8YmB9CB>FSgt&j5-5dZ)HVo0fD>T%yL00G)8ym|ltH8lfzvBYQl0ssI200dcD
"""

def search(lat, plain, edge):
    global TAU
    terms = {((p, q), ((0, 1),)): 1.0 for p, q in plain}
    for w_, *s in edge:
        q = sorted(s); r = [q.index(i) for i in s]
        pr = ((0, 1),) if len(s) == 2 else tuple(sorted((tuple(sorted(r[:2])), tuple(sorted(r[2:])))))
        terms[tuple(q), pr] = terms.get((tuple(q), pr), 0.0) + w_
    start = {}
    for a, b in lat.bonds():
        (k1, p1), (k2, p2) = lat.where(a), lat.where(b)
        if k1 == k2:
            p, q = sorted((p1, p2)); m = p // lat.n * lat.n
            start[(p - m, q - m), ((0, 1),)] = 1.0
    n = lat.n; TAU = 2.0
    S = Strip(n, Mpo(n, start).compress(), [{1: 2, 3: 1} if y % 2 == 0 else {0: 2, 2: 2} for y in range(n)], seed=1)
    for m in (6, 12, 20): S.expand(m); S.sweep(); S.sweep()
    for _ in range(8): S.truncate(15); S.expand(20); S.sweep(); S.sweep()
    mpo_full = Mpo(n, terms).compress()
    say(f'compressed auxiliary MPO avg dim {sum(sum(c.values()) for c in mpo_full.count)/n:.2f}')
    S.setH(mpo_full)
    best = (0.0, None)
    for m, k in ((40, 8), (80, 8), (160, 8), (288, 1), (FULL_SIZE, 8)):
        S.expand(m); S.expand(m)
        full = (m == FULL_SIZE)
        if full: TAU = 1.5
        for sw in range(k):
            ts = time.time(); S.sweep(); e = S.energy() / n; dt = time.time() - ts
            if full:
                say(f'sweep {sw}: strip energy {e:.7f} ({dt:.1f}s)')
                if e < best[0] - 1e-7:
                    best = (e, [dict(a) for a in S.AL]); TAU = 1.0
                elif sw >= 2: break
        say('multiplets, states on a bond', S.size(), f'strip energy {e:.6f}')
    out_AL = best[1] or [dict(a) for a in S.AL]
    del S; gc.collect()
    return out_AL


def main():
    data = json.loads(lzma.decompress(base64.b85decode(''.join(PAYLOAD_B85.split()))).decode('ascii'))
    lat = Lattice(ROWS)
    plain, cones_sz = networks_sz(lat, circuit(ROWS))
    AL = search(lat, plain, data['EDGE'])
    e, d = certified_upper(AL, data['GATES_Q'], plain, cones_sz, say)
    say(f'certified energy per site {e:.9f}, error at most {d:.2e}, upper {e + d:.9f}')
    check(Fraction(e) + Fraction(d) + Fraction(1, 10 ** 12) <= Fraction(UPPER),
          f'claim {UPPER} not reached: {e + d:.9f}')
    # Elementary lower bound: each triangle has energy >= -3/4, 2/3 triangles per site => e_0 >= -1/2.
    print(json.dumps({'interval': ['-1/2', UPPER]}))


if __name__ == '__main__':
    main()
