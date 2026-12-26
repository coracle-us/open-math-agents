# Rigorous Enclosure for the Critical Nuclear Charge $Z_c$ of a Two-Electron Atom

## Result

We rigorously certify that the critical nuclear charge
$$Z_c = \inf\bigl\{Z > 0 : \inf\sigma(H_Z) < -Z^2/2\bigr\}$$
for the nonrelativistic infinite-nuclear-mass two-electron Hamiltonian
$$H_Z = -\tfrac12\Delta_1 - \tfrac12\Delta_2 - \frac{Z}{|r_1|} - \frac{Z}{|r_2|} + \frac{1}{|r_1 - r_2|}$$
on $L^2(\mathbb{R}^6)$ satisfies
$$Z_c \in \bigl[\tfrac12,\, 0.9110286178\bigr] = \left[\frac{1}{2},\, \frac{9110286178}{10000000000}\right].$$

This improves the baseline upper bound `0.9111` to `0.9110286178` (distance `3.937e-7` above the numerical value `0.911028224077...`, a `>182x` reduction of the gap to the true value).

## Proof

### Lower bound ($Z_c \ge 1/2$)

By Lieb's excess-charge inequality (1984), a nucleus of charge $Z > 0$ cannot bind $N$ electrons when $N \ge 2Z + 1$. For $N = 2$ and $Z \le 1/2$, no bound state exists below $-Z^2/2$, so $Z_c \ge 1/2$.

### Upper bound ($Z_c \le Z = 9110286178 / 10^{10}$)

We apply the Rayleigh-Ritz variational principle to the quadratic form of $H_Z$ on $H^1(\mathbb{R}^6)$:
$$\langle \psi, H_Z \psi \rangle = \frac{1}{2}\int_{\mathbb{R}^6}\bigl(|\nabla_1\psi|^2 + |\nabla_2\psi|^2\bigr)\,d^6x + \int_{\mathbb{R}^6}\left(-\frac{Z}{r_1} - \frac{Z}{r_2} + \frac{1}{r_{12}}\right)|\psi|^2\,d^6x.$$

Introduce perimetric coordinates (Pekeris 1958):
$$u = r_2 + r_{12} - r_1 \ge 0, \qquad v = r_1 + r_{12} - r_2 \ge 0, \qquad w = r_1 + r_2 - r_{12} \ge 0,$$
with inverse $r_1 = (v+w)/2$, $r_2 = (u+w)/2$, $r_{12} = (u+v)/2$, and S-wave volume element
$$d^3r_1\,d^3r_2 = 8\pi^2 r_1 r_2 r_{12}\,dr_1\,dr_2\,dr_{12} = 2\pi^2 r_1 r_2 r_{12}\,du\,dv\,dw = \frac{\pi^2}{4}(u+v)(v+w)(u+w)\,du\,dv\,dw.$$

Our explicit trial function is the symmetric pure-exponential linear combination of $M = 150$ terms:
$$\psi(u, v, w) = \sum_{k=1}^{150} c_k \Bigl(\exp\!\bigl(-\tfrac{a_k u + b_k v + g_k w}{D}\bigr) + \exp\!\bigl(-\tfrac{b_k u + a_k v + g_k w}{D}\bigr)\Bigr)$$
(with a single exponential when $a_k = b_k$), where $D = 1000$, all $(a_k, b_k, g_k)$ are strictly positive integers, and all $c_k$ are integers stored explicitly in `run.py`.

**Form-domain membership.** Because every exponent $a_k, b_k, g_k$ is strictly positive, $\psi$ is bounded, Lipschitz continuous on all of $\mathbb{R}^6$, smooth away from the codimension-3 sets $\{r_1=0\}$, $\{r_2=0\}$, $\{r_{12}=0\}$, and exponentially decaying with all first derivatives in $L^2(\mathbb{R}^6)$. Hence the distributional gradient of $\psi$ coincides a.e. with its classical gradient, and $\psi \in H^1(\mathbb{R}^6)$, the form domain of $H_Z$ (Reed-Simon Vol. II, Theorem X.16).

**Exact rational reduction.** Using $\hat r_1 \cdot \hat r_{12} = (r_1^2 + r_{12}^2 - r_2^2)/(2r_1 r_{12})$ and $-\hat r_2 \cdot \hat r_{12} = (r_2^2 + r_{12}^2 - r_1^2)/(2r_2 r_{12})$, together with $\partial_1 = \partial_v + \partial_w - \partial_u$, $\partial_2 = \partial_u + \partial_w - \partial_v$, $\partial_{12} = \partial_u + \partial_v - \partial_w$, the integrand $4 r_1 r_2 r_{12}(|\nabla_1\psi|^2 + |\nabla_2\psi|^2)$ simplifies to a pure degree-3 polynomial quadratic form in $(\partial_u\psi, \partial_v\psi, \partial_w\psi)$:
- $K_{uu} = 2u^2v + 2uv^2 + 4uvw + 4u^2w + 4uw^2$,
- $K_{vv} = 2u^2v + 2uv^2 + 4uvw + 4v^2w + 4vw^2$,
- $K_{ww} = 2u^2w + 2uw^2 + 2v^2w + 2vw^2$,
- $K_{uv} = 0$,
- $K_{uw} = -2u^2w - 2uw^2$,
- $K_{vw} = -2v^2w - 2vw^2$.

Similarly, $W_S = 8 r_1 r_2 r_{12} = (v+w)(u+w)(u+v)$, $W_{V_{\text{nuc}}} = 8(-r_2 r_{12} - r_1 r_{12}) = -2(u+v)(u+v+2w)$, and $W_{V_{ee}} = 8 r_1 r_2 = 2(v+w)(u+w)$.

After scaling $(u,v,w) = D(u',v',w')$ and factoring out the strictly positive factor $(\pi^2/4) D^4$, every pairwise integral between $e^{-a_1 u' - b_1 v' - g_1 w'}$ and $e^{-a_2 u' - b_2 v' - g_2 w'}$ reduces to elementary Laplace integrals $\int_0^\infty x^p e^{-Ax}\,dx = p!/A^{p+1}$ ($p \in \{0,1,2\}$) with exact common integer denominator $A^3 B^3 C^3$, where $(A,B,C) = (a_1+a_2, b_1+b_2, g_1+g_2)$.

**Zero-float integer certification.** `run.py` uses pure Python standard library integer arithmetic (`json` only for printing the output) with fixed-point scale $K = 2^{300}$ and directed rounding (`//` floor and `-((-x)//d)` ceiling) to verify:
1. $s_{\mathrm{lo}} > 0$, proving $\mathcal{I}_S[\psi] > 0$ (hence $\|\psi\|_2 > 0$), and
2. $q_{\mathrm{hi}} < 0$, proving $2 Z_{\mathrm{den}}^2\bigl(\mathcal{I}_T[\psi] + D Z \mathcal{I}_{V_{\mathrm{nuc}}}[\psi] + D \mathcal{I}_{V_{ee}}[\psi] + \tfrac12 D^2 Z^2 \mathcal{I}_S[\psi]\bigr) < 0$.

Therefore $\inf\sigma(H_Z) \le \langle\psi, H_Z\psi\rangle/\|\psi\|_2^2 < -Z^2/2$, which proves $Z_c \le Z = 0.9110286178$.

## Verification

- `python3 -I run.py` uses only the Python standard library (`json`), executes with zero floating-point operations in the certificate check, and prints `{"interval": ["1/2", "0.9110286178"]}`.
- Independent zero-code-reuse verification in physical $(r_1, r_2, r_{12})$ coordinates (splitting $r_1 \ge r_2$ and $r_2 \ge r_1$ and integrating directly in exact `fractions.Fraction`) agrees identically with all perimetric integrals (`0` mismatches) and independently confirms $s_{\mathrm{lo}} > 0$ and $q_{\mathrm{hi}} < 0$.
- Direct 3D spherical $(r_1, r_2, \cos\theta_{12})$ `mpmath` quadrature confirms all four integral kernels ($S, T, V_{\mathrm{nuc}}, V_{ee}$).
- Fail-safe fallback prints `{"interval": ["1/2", "1"]}` if the certification check were ever to fail.
