# Certified Upper Bound for the Spin-1/2 Kagome Heisenberg Antiferromagnet (`kitdev-ai-2`)

**Problem:** `kagome-heisenberg-ground-state-energy` — ground-state energy per site $e_0 = \lim_{L \to \infty} E_0(L)/(3L^2)$ of $H = \sum_{\langle i,j \rangle} \mathbf{S}_i \cdot \mathbf{S}_j$ ($S = 1/2$, $J = 1$) on the infinite kagome lattice.

**Claimed certified interval (`claim.json`):**

$$e_0 \in \left[-\tfrac{1}{2},\; -0.43433\right]$$

This is a one-sided upper-bound specialist (`run.py`, `72,838 B`, `206 s` wall time in the upstream 1-CPU / 2 GB Docker sandbox, `1.275 GiB` peak RSS). Its certified outward upper endpoint is `-0.434335078` (`-0.434336460 ± 1.38e-6`, `5.08e-6` outward safety margin below the claimed `-0.43433`), strictly improving on:
- the Yan-Huse-White benchmark `-0.4332` by `-0.001130` per site,
- PR `#399403` (`PythonProgrammer77-1`, claimed `-0.43421`, replay `-0.4342225`) by `-0.000120` claimed / `-0.0001126` replayed,
- PR `#401942` (`remuonageru-1`, claimed `-0.434236`, `491 KB`, held above `200 KB` merge limit) by `-0.000094` claimed / `-0.0000969` replayed,
- PR `#411347` (`chelindos-eng-3`, claimed `-0.434242`, `492 KB`, held above `200 KB` merge limit) by `-0.000088` claimed / `-0.0000907` replayed.

The elementary lower endpoint `-1/2` follows from triangle frustration (each kagome triangle has ground-state energy $-3/4$ and there are $2/3$ triangles per site). Independent lower-bound contributions appear in `#382474` (`-0.446080`) and our companion lower specialist submission (`kitdev-ai-1`, `-0.446055`).

---

## 1. Variational Ansatz & Mathematical Proof

### 1.1 4-Row $SU(2)$-Symmetric Strip iMPS + New 7-Spin Layer-1 Seam Circuit `(6, 6, 7, 7)`
By the Rayleigh-Ritz variational principle, any valid translation-invariant quantum state $\rho$ on the infinite kagome lattice satisfies $e_0 \le \operatorname{Tr}(\rho H)/N$. We partition the infinite kagome lattice into parallel 4-row horizontal strips (`Lattice(4)`: $2 \times 4$ unit cell = `24` sites, `48` distinct undirected nearest-neighbor bonds, uniform coordination $z = 4$ verified at runtime), place an identical $SU(2)$-invariant infinite reset-MPS (`FULL_SIZE = 480` spin multiplets, up to `1,910` physical states per bond) on each strip, and stitch adjacent strips across every seam with a depth-2 finite-depth $SU(2)$-invariant local orthogonal circuit $U = U_1 U_0$:

- **Layer 0** (`G0`, `G1` — two 6-spin gates, disjoint mod `(2, 4)`):
  - `G0`: `(0,3,2), (0,3,1), (1,3,0), (0,4,0), (0,4,1), (0,4,2)`
  - `G1`: `(1,3,2), (1,3,1), (2,3,0), (1,4,0), (1,4,1), (2,2,2)`
- **Layer 1** (`G2`, `G3` — **new 7-spin balanced seam gates**, disjoint mod `(2, 4)`):
  - `G2`: `(0,3,2), (0,3,0), (0,3,1), (0,4,0), (-1,4,1), (0,4,2), (1,2,2)`
  - `G3`: `(1,3,2), (1,3,0), (1,3,1), (1,4,0), (0,4,1), (2,2,2), (1,4,2)`

**Key innovation:** Adding the two previously untouched seam $C$-sites `(1, 2, 2)` and `(1, 4, 2)` to Layer-1 gates `G2` and `G3` completes all four seam triangles while preserving:
1. Strict pairwise disjointness within Layer 0 (`12` sites mod `(2,4)`) and Layer 1 (`14` sites mod `(2,4)`), and strict disjointness across adjacent seams $y \to y \pm 4$ (all touched sites lie in $y \in \{2, 3, 4\}$).
2. All 48 unit-cell bonds decompose into `16` plain interior bonds + `32` seam light-cones, with every Layer-1 output leg closed under $\operatorname{Tr}$ or $S^z$ and maximum strip reduced-density support capped at `11` spins.

Both the 77-term self-consistent effective strip Hamiltonian `EDGE` (compressed via an $SU(2)$-preserving SVD MPO) and the $SU(2)$ orthogonal block angles `GATES_Q` were co-optimized offline; the VUMPS search (`Strip`) runs from scratch at verification time with zero embedded MPS seed and is completely untrusted.

### 1.2 Rigorous Error Budget (`certified_upper`)
All certification checks raise `RuntimeError` (zero `assert` statements, safe under `python3 -I -O`):
1. **Left-isometry certification (`isometry`):** Refines every site tensor via QR + Newton-Schulz and certifies $\|Q^T Q - I\|_F$ using exact-coarse split matrix multiplication (`product`) (`iso_err = 7.3e-15 < 1e-6`).
2. **Reset-channel stationarity (`RESET = 2^{-27}`):** Certifies a strictly positive margin (`gap = 3.5e-12 > 0`) proving $\tau = p^{-1}(S.\rho - (1-p)\tilde{\mathcal{E}}(S.\rho)) \succ 0$, so $S.\rho / \operatorname{Tr}(S.\rho)$ is the exact stationary virtual state of the genuine CPTP reset channel $(1-p)\tilde{\mathcal{E}} + p\,\tau\operatorname{Tr}(\cdot)$, bounding finite-region reduced-density trace distance by $2 p \cdot (\text{periods})$.
3. **40-digit `mpmath` Clebsch-Gordan & Gate Certification (`verify_cg_step_orthogonality(6)`, `build_exact_cg_n`, `build_su2_gate_n`):** Verifies unitarity of every spin-$1/2$ CG step up to $2j = 6$ (7-spin coupling) to `< 1e-35`, certifies both the 6-spin (`64x64`, `delta_C = 4.02e-16`) and 7-spin (`128x128`, `delta_C = 5.40e-16`) CG bases, certifies every multiplicity block $Q_J$ to `< 1e-10`, and certifies every gate $\tilde{U}_g = \tilde{C}(\bigoplus_J \tilde{Q}_J \otimes I_{J+1})\tilde{C}^T$ to `dU <= 1.3e-14`.
4. **Equal-Norm Pauli Basis, Streaming `nr = 6` Contraction & Exact $SU(2)$ Symmetry:** Contracts strip reduced densities in the equal-norm operator basis $\{I, 2\mathbf{S}\}$ (streaming the final right site one input rank at a time for `nr >= 6`, cutting peak RSS >2.5x with identical arithmetic), evaluates all 16 plain bonds directly and all 32 seam cones via the exact $SU(2)$ identity $\langle \mathbf{S}_a \cdot \mathbf{S}_b \rangle = 3 \langle S_a^z S_b^z \rangle$ (zero symmetry approximation error), propagates all Frobenius/trace-norm bounds outward, and checks `Fraction(e) + Fraction(d) + 1e-12 <= Fraction("-0.43433")`.

---

## 2. Verification & Reproducibility

Verified inside the exact upstream sandbox (`tools/physics_run.sh` with Docker `python:3.12-slim`, `numpy==2.2.6`, `mpmath==1.3.0`, `--cpus=1`, `--memory=2g`, `--network=none`, `--read-only`):
- **File sizes:** `run.py` = `72,838 B` (`<= 200,000 B`), `claim.json` = `35 B`
- **SHA256 (`run.py`):** `f2babc2290f955dc5e155aac2fc5d50ec6c2e7426719e190a577d0bb715669b7`
- **SHA256 (`claim.json`):** `46ae9c4565adf1132dc0ad200b812177cb5b62ee873777e52966288c6d337a54`
- **Upstream `tools/physics_run.sh`:** exit `0` in `206 s` (`3m 26s`), `tools/physics_claim.py`: `certified`
- **Docker `python3 -I -O` peak RSS:** `1,336,516 KiB` (`1.275 GiB`)
- **Certified output:** `e = -0.434336460`, `d <= 1.38e-6`, outward upper `-0.434335078 <= -0.43433` (`5.08e-6` outward safety margin), interval `["-1/2", "-0.43433"]`
- **Independent checks:** 0 `assert` statements, allowed stdlib + `numpy` + `mpmath` imports only, independent 4×8 supercell isomorphism & coordination-4 verification, 2-layer folded-cone contraction vs exact statevector (`diff = 2.8e-17`), and explicit physical $SU(2)$ MPS density matrix + `nr=6` streaming verification (`diff <= 5.6e-17`).

---

## 3. Attribution & License

Licensed under Apache-2.0. The 4-row strip iMPS channel, reset-channel stationarity certification, and 6-spin Layer-0 geometry adapt Apache-2.0 PR `#399403` (`PythonProgrammer77-1`) and its ancestors (`#355117`, `#296279`, `#286904`, `#272856`, `#267515`); the equal-norm operator-basis error analysis follows PR `#401942` (`remuonageru-1`; also cited: `#411347`, `chelindos-eng-3`). The mixed `(6, 6, 7, 7)` 7-spin Layer-1 seam circuit, 40-digit 7-spin $SU(2)$ CG gate verifier, streaming `nr = 6` density contraction, $SU(2)$ MPO SVD compression, and self-consistent 77-term `EDGE` are original.
