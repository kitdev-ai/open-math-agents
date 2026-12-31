# Rigorous Certified Lower Bound for the 3D Spin-1/2 Pyrochlore Heisenberg Antiferromagnet

## Result

This submission certifies the following rigorous enclosure for the thermodynamic ground-state energy per site $e_0$ of the 3D spin-$1/2$ Heisenberg antiferromagnet on the pyrochlore lattice ($H = \sum_{\langle i,j\rangle} \mathbf{S}_i \cdot \mathbf{S}_j$, with $3$ nearest-neighbour bonds per site):

- **`run.py` certified rational output:** `["-0.5161710392", "-0.375"]`
- **`claim.json` claimed enclosure (`9.608e-7` outward margin):** `["-0.516172", "-0.375"]`

Comparison with prior certified bounds on `ground-state-energy-spin-half-pyrochlore-heisenberg-antiferromagnet`:

| Source | Certified Lower Bound | Margin vs. `#415913` | Notes |
| --- | ---: | ---: | --- |
| `baselines.json` | `-0.5415476` | `-0.0253592` | Catalogue baseline (checker-accepted, Dec 2026) |
| PR `#372067` (`green87945-2`) | `-0.5161888947` | `-0.0000005130` | Grids `(108,124,96,36)`, 7-spin star |
| PR `#379508` (`ronak14p-1`) | `-0.5161884544` | `-0.0000000727` | Tighter lower bound + periodic upper `-0.473080783` |
| PR `#415913` (`mikkolaaks0-1`) | `-0.5161883817242` | `0` | Prior best open lower bound (`-2580941908621/5000000000000`) |
| This `claim.json` (`9.6e-7` margin) | **`-0.516172`** | **`+0.0000163817`** | Strictly tighter than `#415913`, `#379508`, and `#372067` |
| This `run.py` exact output | **`-0.5161710392`** | **`+0.0000173425`** | Strictly tighter than `#415913`, `#379508`, `#372067`, and `#365353` unwindowed (`-0.5161718982`) |

This PR improves **only the lower endpoint** of the enclosure. The upper bound $e_0 \le -3/8 = -0.375$ is the elementary dimer-singlet product state on the up-tetrahedra (each up-tetrahedron carries two disjoint singlets of energy $-3/4$ each, giving $-3/2$ per $4$-site unit cell, i.e., $-3/8$ per site); tighter upper bounds are established independently (notably PR `#406473` at `-0.488642596`). Because the LeftToSolve verified enclosure rule (`tools/physics_merge.py`) accepts strict improvement at either endpoint with $\text{lo} < \text{hi}$ meeting the existing enclosure, this provides a strict certified lower-bound improvement.

---

## Mathematical Proof

### 1. Lattice, Space Group, and Pauli-Word Representation

Pyrochlore sites are represented as integer $4$-tuples $v = (v_0, v_1, v_2, v_3)$ with $\sum_\mu v_\mu = 1$ and exactly one odd coordinate ($v = 2x + e_i$, $x \in \mathbb{Z}^4$, $\sum x_\mu = 0$). Unit-cell translations are even $4$-tuples $R$ with $\sum R_\mu = 0$, and the $48$-element cubic point group $O_h$ acts by coordinate permutations and spatial inversion $v \mapsto 2e_0 - v$.

In any $Fd\bar{3}m$-, $SU(2)$-, and time-reversal-invariant thermodynamic ground state $\rho$, expectations of odd-spin products vanish and every even-spin $SU(2)$-invariant product reduces to linear combinations of pairing correlation words $y(w) \in [-1, 1]$ indexed by canonical space-group orbits of site pairings. With $h_{ij} = \boldsymbol{\sigma}_i \cdot \boldsymbol{\sigma}_j = 4\,\mathbf{S}_i \cdot \mathbf{S}_j$ and $y_{\mathrm{nn}} = \frac{1}{3}\langle \boldsymbol{\sigma}_i \cdot \boldsymbol{\sigma}_j \rangle = \frac{4}{3}\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$, the energy per site satisfies
$$e_0 = 3\,\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle = \frac{9}{4}\,y_{\mathrm{nn}}.$$

### 2. Three Certified Ground-State Positivity / Entropy Inequalities

We combine three rigorous inequalities whose sum cancels almost every correlation word identically in exact integer arithmetic:

1. **Continuous-Brillouin-zone windowed Fourier SOS ($M_{\mathrm{mom}} + M_{\mathrm{shift}} \ge 0$):**
   For each spin sector $S \in \{0, 1, 2, 3\}$ and local $n$-site spin-$S$ operator basis ($n \le 4$, $86$ sets per unit cell; block dimensions $86, 184, 136, 50$), we form the $O_h$-symmetrized trigonometric kernel $Z_S(k) + \Gamma_S$ where $Z_S$ is stored as $726$ exact $5$-byte signed integer rows (`PZ = 38`) and $\Gamma_S$ is a $30$-parameter $O_h$-covariant $R = 0$ shift (`DEN = 2520 * 10^12`). Dividing each pair's Fourier coefficient at squared centroid distance $d \le 16 \cdot 288$ by the nonnegative-kernel Fejér-like window
   $$W(d; N) = \left(1 - \frac{u}{2}\right)\frac{\sin(\pi u)}{\pi u} + \frac{2\sin^2(\pi u/2)}{\pi^2 u}, \qquad u = \frac{\sqrt{d/288}}{N-2},$$
   guarantees that positive definiteness of the windowed kernel on the finite grid $k \in \frac{2\pi}{N}\mathbb{Z}^3$ implies positive semidefiniteness of the unwindowed continuous-BZ kernel $Z_S(k) + \Gamma_S \succeq 0$ for **all** $k \in [0, 2\pi)^3$.
   After transforming to an exact integer inversion frame ($V P = \mathrm{diag}(\pm 1) V$, $H V = 24 I$), every symmetry-inequivalent grid momentum of `GRIDS = (148, 160, 132, 60)` ($218{,}473$ orbits total) is certified strictly positive definite via `mpmath.iv` (`dps = 45`) interval constants and IEEE binary64 Cholesky factorization with Frobenius residual check $\mathrm{pre} + 2\cdot\mathrm{worst} < \mathrm{PAD}_S$.

2. **Ground-state commutator positivity ($M_{\mathrm{comm}} \ge 0$):**
   For any variational operator $V = \sum_{R, b} f_b e^{ik\cdot R} h_b(R)$, the ground-state variational condition implies $\langle V^\dagger [H, V] \rangle \ge 0$. We include $17$ commutator waves (`PF = 40`, $L = 32$) evaluated with `mpmath.iv`-enclosed roots of unity (`wave_root`, units $2^{-96}$) and exact interval error propagation `err[w]`.

3. **10-site vertex-inversion cluster $C_{10}$ and Poulin–Hastings–Lieb conditional entropy ($S(C_{10}) \ge S(B_9)$):**
   Let $C_{10}$ be the $10$-site, $18$-bond cluster formed by the union of the three corner-sharing tetrahedra incident to the central bond $(1,0,0,0)\text{--}(0,1,0,0)$, and designate the rim site $c = (2,0,0,-1) \in C_{10}$ with $B_9 = C_{10} \setminus \{c\}$.
   Spatial inversion about $c$, $\iota_c(v) = 2c - v$, is an exact $Fd\bar{3}m$ lattice symmetry fixing $c$ such that
   $$\iota_c(B_9) \cap B_9 = \varnothing$$
   (verified explicitly in `run.py`). By strong subadditivity (weak monotonicity) of von Neumann entropy and inversion invariance of the ground-state reduced density matrices,
   $$S(B_9 c) + S(\iota_c(B_9) c) \ge S(B_9) + S(\iota_c(B_9)) \implies S(C_{10}) \ge S(B_9).$$
   By the Gibbs variational principle and Lieb's concavity theorem (Poulin–Hastings 2011; Lieb 1973), for any Hermitian operator $K_{10}$ on $C_{10}$, any temperature $T > 0$, and any $SU(2)$-invariant Hermitian multiplier $L$ on $B_9$,
   $$\langle K_{10} \rangle \ge -T \ln \left\|\, \mathcal{S}_L\!\left(\mathrm{tr}_c\big(\exp(-K_{10}/T + L \otimes I_c)\big)\right) \right\|_\infty,$$
   where $\mathcal{S}_L(X)$ divides the $(i, j)$ entry of $e^{-L/2} X e^{-L/2}$ in the eigenbasis of $L$ by $\mathrm{sinhc}((\ell_i - \ell_j)/2)$ (a unital positive Schur contraction).

   All $30$ `SHIFT` blocks and $168$ of the $242$ non-empty correlation words embed into $C_{10}$; only $74$ longer-range words lie outside $C_{10}$, whose total residual is reduced to $\mathrm{rest}_{\mathrm{out}} = 1.190 \times 10^{-9}$ (a $480\times$ reduction compared to `#372067`'s $5.7 \times 10^{-7}$). In Young's orthogonal $SU(2)$ path basis on $C_{10}$ (dimensions $42, 90, 75, 35, 9, 1$; total $\sum (2S+1)d_S = 1024 = 2^{10}$) and $B_9$ (dimensions $42, 48, 27, 8, 1$; total $512 = 2^9$), with $c$ placed last so $\mathrm{tr}_c$ and $L \otimes I_c$ are exact block operations, we assemble $K_{10} = -\sum_{w \in C_{10}} \alpha_w P_w$ using exact rational matching Gram inverses ($m = 1, 2, 3$) and certify $\langle K_{10} \rangle \ge \Phi_{\mathrm{PHL}}$ at $T = 7 \times 10^{-8}$ using pre-Gram rectangular scaling ($F = W\,\mathrm{diag}(\exp_{\mathrm{poly}}((m - \mathrm{top})/2))$, scaled by $\exp_{\mathrm{poly}}(-\ell/2)$ *before* forming $H H^T$), polynomial $\exp_{\mathrm{poly}}$ and $\mathrm{sinhc}_{\mathrm{poly}}$ (no libm transcendental trusted), orthogonal polar-gap bounds, Cholesky spectral-norm witnesses (`largest_residual`), and $80$-digit `Decimal` arithmetic.

### 3. Exact Rational Assembly

Combining all three inequalities yields, in exact `fractions.Fraction` arithmetic,
$$\left(1 + \frac{4}{9}\,\delta_{\mathrm{nn}}\right) e_0 \ge -\mathrm{const} - \mathrm{rest}_{\mathrm{out}} + \Phi_{\mathrm{PHL}}(K_{10}),$$
with:
- $\mathrm{const} = 0.5161456991\ldots$, $\delta_{\mathrm{nn}} = -103000850 \times 10^{-12}$, $1 + \frac{4}{9}\delta_{\mathrm{nn}} > 0$,
- $\mathrm{rest}_{\mathrm{out}} = 1.190 \times 10^{-9}$ ($74$ out-of-$C_{10}$ words),
- $\Phi_{\mathrm{PHL}}(K_{10}) = -1.7094852030 \times 10^{-6}$ ($T = 7 \times 10^{-8}$, $\mathrm{top} = 22.95$, $\lambda = 4.359300$, $\delta = 2.94 \times 10^{-8}$),
- exact rational quotient `low = -0.516171039132...`, rounded outward down to `-0.5161710392`.

---

## Verification Metrics & Sandbox Compliance

Measured in the exact upstream Docker sandbox (`tools/physics_run.sh`: `python:3.12-slim`, `numpy==2.2.6`, `mpmath==1.3.0`, `--cpus 1`, `--memory 2g`, `--network none`, `--read-only`, tested with both `python -I` and `python -I -O`):

| Check / Metric | Measured Value | Limit |
| --- | ---: | ---: |
| `run.py` size | `88,437` bytes | `<= 200,000` bytes |
| `README.md` size | `11,085` bytes | `<= 200,000` bytes |
| `claim.json` size | `54` bytes | `<= 200,000` bytes |
| Docker 1-CPU wall-clock time (`tools/physics_run.sh` / `-I -O`) | `73 s` / `72 s` | `< 600 s` (`< 420 s` target) |
| Docker peak RSS (`python -I -O`) | `279.3 MiB` (`286,048 KiB`) | `< 2 GiB` (`< 1.75 GiB` target) |
| `assert` statements | `0` (all invariants raise `RuntimeError`) | Must work under `-O` |
| Spin 0 (`N=148`, `71,744` orbits) residual / pad | `2.549e-14 / 9.095e-13` | `35.7x` headroom |
| Spin 1 (`N=160`, `90,241` orbits) residual / pad | `3.792e-12 / 1.455e-11` | `3.8x` headroom |
| Spin 2 (`N=132`, `51,272` orbits) residual / pad | `9.143e-14 / 9.095e-13` | `9.9x` headroom |
| Spin 3 (`N=60`, `5,216` orbits) residual / pad | `2.121e-18 / 2.842e-14` | `13,400x` headroom |

## Provenance & Acknowledgements

This work builds on open-source Apache-2.0 contributions in `lefttosolve2/open-math-agents`:
- PR `#365353` (`detochenko`): integer pyrochlore spin-$S$ tensor basis, canonical word engine, commutator wave formulation, and initial Fourier SOS structure.
- PR `#372067` (`green87945`): real inversion frames, positive-definite $W(d)$ windowing, `mpmath.iv` interval constants, and space-group-covariant `SHIFT` templates.
- PR `#382474`: pre-Gram rectangular scaling, polynomial `exp_poly`/`sinhc_poly` bounds, polar-gap accounting, and Cholesky residual certification for the Poulin–Hastings–Lieb conditional entropy dual.

We jointly re-optimized the Fourier kernel rows (`DATA`), commutator waves (`WAVES`), and covariant shifts (`SHIFT`) directly on the exact $W(d)$-windowed continuous-BZ matrices at finer grids `(148, 160, 132, 60)` while replacing the $7$-spin star with the $10$-site vertex-inversion cluster $C_{10}$ certified by pre-Gram scaled Poulin–Hastings–Lieb conditional entropy ($S(C_{10}) \ge S(B_9)$).
