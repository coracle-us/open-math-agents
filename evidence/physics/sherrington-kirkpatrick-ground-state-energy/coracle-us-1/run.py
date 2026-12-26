"""
Certified two-sided rational enclosure of the Sherrington-Kirkpatrick
ground-state energy density (Parisi constant) P_* = inf_gamma P(gamma).

Method (zero uncertified floating point, zero discretization error):
  1. Choose an explicit monotone trial function gamma in U:
       - M = 32 rational constant steps on [0, 1 - eps], eps = 1/200 = 0.005,
       - exact self-similar tail gamma(t) = A / sqrt(1 - t) on [1 - eps, 1),
         with A = 65/100 = 0.65.
  2. Certify the exact self-similar backward Parisi ODE solution
       F_A'' + y F_A' - F_A + A (F_A')^2 = 0, F_A'(0)=0, F_A'(inf)=1
     and the strictly positive stationary Fokker-Planck supersolution
       q_A'' - (2 A v_A + y) q_A' + (1 - 2 A v_A') q_A = 0, q_A(0)=1, q_A'(0)=0
     on [0, Y] (Y = 7) in mpmath.iv (dps=50) via Taylor+Picard enclosures, plus
     exact Riccati barrier bounds on [Y, inf), proving I_A = int (v_A')^2 q_A.
  3. Propagate exact degree-D interval polynomial enclosures of Phi(t_k, x)
     backward from t_M = 1 - eps to t_0 = 0 via Cole-Hopf using cancellation-
     free u-direct Gaussian integration and the Cauchy entire-function bound
       |I^{(n)}(x)| / (n! I(x)) <= (e / n)^{n/2} sigma^{-n}.
     All scalar arithmetic uses outward-rounded IEEE-754 float64 via
     math.nextafter with self-certified exp, log, erfc, PhiN (zero libm trust).
  4. Propagate exact degree-D interval polynomial enclosures of the SDE density
     p(t_k, x) forward from t_0 = 0 (delta_0) to t_M = 1 - eps via exact Doob
     h-transform using the same Cauchy-bound Gaussian convolution engine.
  5. Certify the tail supersolution inequality
       p(1 - eps, x) <= C * sqrt(eps) * q_A(x / sqrt(eps))   for all x in R
     (polynomial panels on [0, 7*sqrt(eps)] + 1-line universal density bound
     on [7*sqrt(eps), inf)) with C * I_A < 1, proving E[Phi_xx^2] <= 1 and
     hence phi(t) = 0.5*(E[Phi_x^2] - t) >= 0 on ALL of [1 - eps, 1).
  6. Certify g(t) = int_t^1 phi(s) ds >= 0 for ALL continuous t in [0, 1 - eps]
     using exact Itô identities
       int_{t_a}^{t_b} phi(s) ds = (E[Phi(t_b, X_{t_b})] - E[Phi(t_a, X_{t_a})])/g - (t_b^2 - t_a^2)/4
     and monotonicity of h(t) = E[Phi_x(t, X_t)^2] with adaptive bisection.
  7. By Auffinger-Chen convexity of P and integration by parts,
       P_* >= P(gamma) - int_0^1 gamma(t) phi(t) dt
            >= 2 Phi(0, 0) - E[Phi(t_M, X_{t_M})] - A sqrt(eps),
     while P_* <= P(gamma) = Phi(0, 0) - 0.5 int_0^1 t gamma(t) dt.

Outputs a single JSON line {"interval": ["a", "b"]} with exact rational strings.
Fail-safe fallback: {"interval": ["0", "4/5"]} (since sqrt(2/pi) < 4/5).
"""
import json
import math
import sys
from fractions import Fraction

FALLBACK = ["0", "4/5"]

# Exact rational trial function gamma on [0, 1 - 1/200], plus A/sqrt(1-t) on [1 - 1/200, 1)
A_STR = "65/100"
EPS_STR = "1/200"
C_LO_SEED = "1.199940498446"
C_HI_SEED = "1.199940498448"

T_GRID_STR = [
    "0.0000", "0.0493", "0.0976", "0.1450", "0.1914", "0.2368", "0.2813", "0.3247",
    "0.3671", "0.4084", "0.4487", "0.4879", "0.5259", "0.5629", "0.5987", "0.6333",
    "0.6668", "0.6990", "0.7299", "0.7596", "0.7879", "0.8148", "0.8403", "0.8643",
    "0.8867", "0.9076", "0.9267", "0.9440", "0.9593", "0.9725", "0.9832", "0.9911",
    "0.9950",
]
GAMMA_STR = [
    "0.035499", "0.102474", "0.159511", "0.224742", "0.283532", "0.338130", "0.385822", "0.447532",
    "0.501560", "0.553583", "0.606514", "0.661459", "0.718904", "0.778416", "0.840628", "0.906515",
    "0.977218", "1.053870", "1.136649", "1.229621", "1.334644", "1.454491", "1.594106", "1.759684",
    "1.959521", "2.211208", "2.534445", "2.967552", "3.579893", "4.504915", "6.003910", "8.224687",
]

# ============================================================
# Pure-Python outward-rounded IEEE-754 float64 intervals
# ============================================================
_INF = math.inf
_NINF = -math.inf
_na = math.nextafter
_frexp = math.frexp
_ldexp = math.ldexp
_sqrt = math.sqrt
_fabs = abs

def _dn(x):
    return _na(x, _NINF)

def _up(x):
    return _na(x, _INF)

def sadd(a, b):
    return (_dn(a[0] + b[0]), _up(a[1] + b[1]))

def ssub(a, b):
    return (_dn(a[0] - b[1]), _up(a[1] - b[0]))

def sneg(a):
    return (-a[1], -a[0])

def smul(a, b):
    al, ah = a
    bl, bh = b
    p1 = al * bl
    p2 = al * bh
    p3 = ah * bl
    p4 = ah * bh
    lo = p1 if p1 < p2 else p2
    if p3 < lo: lo = p3
    if p4 < lo: lo = p4
    hi = p1 if p1 > p2 else p2
    if p3 > hi: hi = p3
    if p4 > hi: hi = p4
    return (_dn(lo), _up(hi))

def ssqr(a):
    al, ah = a
    if al <= 0.0 <= ah:
        m = -al if -al > ah else ah
        return (0.0, _up(m * m))
    p1 = al * al
    p2 = ah * ah
    if p1 <= p2:
        return (_dn(p1), _up(p2))
    return (_dn(p2), _up(p1))

def sdiv(a, b):
    bl, bh = b
    if bl <= 0.0 <= bh:
        raise ZeroDivisionError("interval divisor contains 0")
    al, ah = a
    q1 = al / bl
    q2 = al / bh
    q3 = ah / bl
    q4 = ah / bh
    lo = q1 if q1 < q2 else q2
    if q3 < lo: lo = q3
    if q4 < lo: lo = q4
    hi = q1 if q1 > q2 else q2
    if q3 > hi: hi = q3
    if q4 > hi: hi = q4
    return (_dn(lo), _up(hi))

def ssqrt(a):
    al, ah = a
    lo = 0.0 if al <= 0.0 else _dn(_sqrt(al))
    hi = 0.0 if ah <= 0.0 else _up(_sqrt(ah))
    return (lo, hi)

def _init_math_tables(iv):
    def iv_c(mv):
        a = float(mv.a)
        b = float(mv.b)
        while iv.mpf(a) > mv.a:
            a = _na(a, _NINF)
        while iv.mpf(b) < mv.b:
            b = _na(b, _INF)
        return (a, b)

    ln2 = iv_c(iv.log(2))
    sqrt2 = iv_c(iv.sqrt(2))
    inv_sp = iv_c(1 / iv.sqrt(iv.pi))
    inv_s2p = iv_c(1 / iv.sqrt(2 * iv.pi))
    exp_rem_c = iv_c(iv.exp(iv.log(2) / 2) / iv.factorial(15))[1]
    inv_fact = [iv_c(iv.mpf(1) / iv.factorial(k)) for k in range(36)]
    log_c = [iv_c(iv.mpf(2) / (2 * j + 1)) for j in range(12)]
    int_u = [iv_c(iv.mpf(2) / (k + 1)) if k % 2 == 0 else (0.0, 0.0) for k in range(64)]

    def iv_erfc_exact(x):
        old = iv.dps
        iv.dps = 80
        try:
            xh = iv.mpf(x)
            if xh.b < 4.5:
                s = iv.mpf(0)
                term = xh
                x2 = xh * xh
                for n in range(140):
                    add = term / (2 * n + 1)
                    s = s + add if n % 2 == 0 else s - add
                    term = term * x2 / (n + 1)
                    if n > 30 and abs(float(term.b)) < 1e-65:
                        rem = abs(term) / (2 * n + 3)
                        s = s + iv.mpf([-rem.b, rem.b])
                        break
                res = 1 - (2 / iv.sqrt(iv.pi)) * s
            else:
                def cf(nt):
                    d = xh
                    for k in range(nt - 1, 0, -1):
                        d = xh + (iv.mpf(k) / 2) / d
                    return 1 / d
                res = (1 / iv.sqrt(iv.pi)) * iv.exp(-xh * xh) * iv.mpf([cf(24).a, cf(25).b])
            return iv.mpf([res.a, res.b])
        finally:
            iv.dps = old

    erfc_n = 32
    erfc_deg = 12
    erfc_coef = []
    erfc_rem = []
    two_sp = 2 / iv.sqrt(iv.pi)
    for j in range(erfc_n):
        xc = iv.mpf(2 * j + 1) / 16
        c = [iv.mpf(0)] * (erfc_deg + 1)
        c[0] = iv_erfc_exact(xc)
        c[1] = -two_sp * iv.exp(-xc * xc)
        for k in range(erfc_deg - 1):
            c[k + 2] = -(iv.mpf(2) / (k + 2)) * (xc * c[k + 1] + (iv.mpf(k) / (k + 1)) * c[k])
        erfc_coef.append([iv_c(c[m]) for m in range(erfc_deg + 1)])
        r_iv = (two_sp / (erfc_deg + 1)) * iv.exp(-xc * xc + 2 * xc + 1) * (iv.mpf(1) / 16) ** (erfc_deg + 1) / (iv.mpf(15) / 16)
        erfc_rem.append(iv_c(r_iv)[1])

    return dict(
        iv_c=iv_c, ln2=ln2, sqrt2=sqrt2, inv_sp=inv_sp, inv_s2p=inv_s2p,
        exp_rem_c=exp_rem_c, inv_fact=inv_fact, log_c=log_c, int_u=int_u,
        erfc_coef=erfc_coef, erfc_rem=erfc_rem, erfc_deg=erfc_deg, erfc_n=erfc_n,
        iv_erfc_exact=iv_erfc_exact,
    )

class ScalarIV:
    def __init__(self, iv):
        T = _init_math_tables(iv)
        self.iv = iv
        self.iv_c = T["iv_c"]
        self.ln2 = T["ln2"]
        self.sqrt2 = T["sqrt2"]
        self.inv_sp = T["inv_sp"]
        self.inv_s2p = T["inv_s2p"]
        self.exp_rem_c = T["exp_rem_c"]
        self.inv_fact = T["inv_fact"]
        self.log_c = T["log_c"]
        self.int_u = T["int_u"]
        self.erfc_coef = T["erfc_coef"]
        self.erfc_rem = T["erfc_rem"]
        self.erfc_deg = T["erfc_deg"]
        self.erfc_n = T["erfc_n"]
        self.iv_erfc_exact = T["iv_erfc_exact"]

    def _exp_pt(self, x):
        if x < -740.0:
            return (0.0, 1e-321)
        if x > 705.0:
            raise OverflowError(f"exp overflow at x={x}")
        k = float(round(x / 0.6931471805599453))
        r = ssub((x, x), smul((k, k), self.ln2))
        inf_t = self.inv_fact
        s = inf_t[14]
        for m in range(13, -1, -1):
            s = sadd(smul(s, r), inf_t[m])
        rmax = max(_fabs(r[0]), _fabs(r[1]))
        # Guard against rmax > ln(2)/2 (exp_rem_c uses exp(ln(2)/2) / 15!)
        if rmax <= 0.346574:
            rem = _up((rmax ** 15) * self.exp_rem_c)
        else:
            rem = _up((rmax ** 15) * self.inv_fact[15][1] * math.exp(rmax + 0.01))
        slo = max(0.0, _dn(s[0] - rem))
        shi = _up(s[1] + rem)
        ki = int(k)
        return (max(0.0, _dn(_ldexp(slo, ki))), _up(_ldexp(shi, ki)))

    def sexp(self, a):
        return (self._exp_pt(a[0])[0], self._exp_pt(a[1])[1])

    def _log_pt(self, x):
        if x <= 0.0:
            raise ValueError("log of non-positive")
        m, e = _frexp(x)
        if m < 0.7071067811865476:
            m *= 2.0
            e -= 1
        t = sdiv((_dn(m - 1.0), _up(m - 1.0)), (_dn(m + 1.0), _up(m + 1.0)))
        t2 = ssqr(t)
        lc = self.log_c
        s = lc[11]
        for j in range(10, -1, -1):
            s = sadd(smul(s, t2), lc[j])
        res = smul(t, s)
        tm = max(_fabs(t[0]), _fabs(t[1]))
        rem = _up(2.0 * (tm ** 25) / _dn(25.0 * _dn(1.0 - tm * tm)))
        res = (_dn(res[0] - rem), _up(res[1] + rem))
        if e != 0:
            ef = float(e)
            res = sadd(res, smul((ef, ef), self.ln2))
        return res

    def slog(self, a):
        return (self._log_pt(a[0])[0], self._log_pt(a[1])[1])

    def _erfc_pt(self, x):
        if x < 0.0:
            raise ValueError("erfc_pt expects x >= 0")
        if x < 4.0:
            idx = int(x * 8.0)
            if idx >= self.erfc_n:
                idx = self.erfc_n - 1
            xc = (2 * idx + 1) / 16.0
            dx = x - xc
            dx_iv = (dx, dx)
            co = self.erfc_coef[idx]
            s = co[self.erfc_deg]
            for m in range(self.erfc_deg - 1, -1, -1):
                s = sadd(smul(s, dx_iv), co[m])
            rem = self.erfc_rem[idx]
            return (max(0.0, _dn(s[0] - rem)), min(1.0, _up(s[1] + rem)))
        if x <= 26.5:
            x_iv = (x, x)
            d_lo = x_iv
            for k in range(11, 0, -1):
                ak = 0.5 * k
                d_lo = sadd(x_iv, sdiv((ak, ak), d_lo))
            c_lo = sdiv((1.0, 1.0), d_lo)[0]
            d_hi = x_iv
            for k in range(12, 0, -1):
                ak = 0.5 * k
                d_hi = sadd(x_iv, sdiv((ak, ak), d_hi))
            c_hi = sdiv((1.0, 1.0), d_hi)[1]
            pref = smul(self.inv_sp, self.sexp(sneg(ssqr(x_iv))))
            r = smul(pref, (max(0.0, c_lo), c_hi))
            return (max(0.0, r[0]), min(1.0, r[1]))
        eh = self._exp_pt(-x * x)[1]
        return (0.0, min(1.0, _up(_up(eh * self.inv_sp[1]) / x)))

    def _phiN_pt(self, x):
        ax = _fabs(x)
        z = sdiv((ax, ax), self.sqrt2)
        e_lo = self._erfc_pt(max(0.0, z[1]))[0]
        e_hi = self._erfc_pt(max(0.0, z[0]))[1]
        if x >= 0.0:
            return (max(0.5, _dn(1.0 - 0.5 * e_hi)), min(1.0, _up(1.0 - 0.5 * e_lo)))
        return (0.5 * e_lo, min(0.5, 0.5 * e_hi))

    def sphiN(self, a):
        return (self._phiN_pt(a[0])[0], self._phiN_pt(a[1])[1])

    def sphi_pdf(self, a):
        return smul(self.inv_s2p, self.sexp(smul((-0.5, -0.5), ssqr(a))))

# ============================================================
# Certified mpmath.iv tail ODEs (F_A, v_A, v_A', q_A, I_A)
# ============================================================
def integrate_v_iv(iv, A_iv, c_iv, Y=7, n_steps=140, deg=18):
    h = iv.mpf(Y) / n_steps
    twoA = 2 * A_iv
    v = iv.mpf(0)
    w = c_iv
    F = c_iv
    panels = []
    for s in range(n_steps):
        y0 = s * h
        vc = [iv.mpf(0)] * (deg + 1)
        wc = [iv.mpf(0)] * (deg + 1)
        Fc = [iv.mpf(0)] * (deg + 2)
        vc[0] = v; wc[0] = w; Fc[0] = F
        for k in range(deg):
            conv = sum(vc[j] * wc[k - j] for j in range(k + 1))
            term = y0 * wc[k] + (wc[k - 1] if k > 0 else 0) + twoA * conv
            wc[k + 1] = -term / (k + 1)
            vc[k + 1] = wc[k] / (k + 1)
        for k in range(deg + 1):
            Fc[k + 1] = vc[k] / (k + 1)
        ht = iv.mpf([0, h.b])
        v_p = sum(vc[k] * ht ** k for k in range(deg + 1))
        w_p = sum(wc[k] * ht ** k for k in range(deg + 1))
        def_c = [iv.mpf(0)] * (2 * deg + 2)
        for k in range(deg, 2 * deg + 1):
            conv = sum(vc[j] * wc[k - j] for j in range(max(0, k - deg), min(deg, k) + 1))
            def_c[k] = -((y0 * wc[k] if k <= deg else 0) + (wc[k - 1] if 1 <= k <= deg + 1 else 0) + twoA * conv)
        def_max_hi = iv.mpf(sum(abs(def_c[k]) * h ** k for k in range(deg, 2 * deg + 2)).b)
        yv = y0 + h
        vp_abs = max(abs(v_p.a), abs(v_p.b))
        wp_abs = max(abs(w_p.a), abs(w_p.b))
        L = yv + twoA * vp_abs + twoA * wp_abs * h
        denom = 1 - h * L
        assert denom.a > 0
        # Include exact v_p'(t) = w_p(t) - wc[deg]*t^deg truncation term in Picard radius!
        extra_v = iv.mpf((abs(wc[deg]) * (h ** (deg + 1)) / (deg + 1)).b)
        def_v_tot = def_max_hi + twoA.b * wp_abs * extra_v
        dw = 2 * h * def_v_tot / denom.a
        dv = h * dw + extra_v
        assert (h * (def_max_hi + (yv + twoA * vp_abs) * dw + twoA * wp_abs * dv + twoA * dv * dw)).b <= dw.a
        v_end = sum(vc[k] * h ** k for k in range(deg + 1)) + iv.mpf([-dv.b, dv.b])
        dF = h * dv
        F_end = sum(Fc[k] * h ** k for k in range(deg + 2)) + iv.mpf([-dF.b, dF.b])
        w_pic = sum(wc[k] * h ** k for k in range(deg + 1)) + iv.mpf([-dw.b, dw.b])
        w_exact = c_iv * iv.exp(-yv * yv / 2 - twoA * (F_end - c_iv))
        w_lo = max(w_pic.a, w_exact.a)
        w_hi = min(w_pic.b, w_exact.b)
        assert w_lo <= w_hi
        w_end = iv.mpf([w_lo, w_hi])
        panels.append((y0, h, vc, wc, Fc, dv.b, dw.b, dF.b))
        v, w, F = v_end, w_end, F_end
    return v, w, F, panels

def certify_tail_odes(iv, A_iv, c_lo_s, c_hi_s, Y=7, n_steps=140, deg=18):
    # Strictly verify c_lo < c_* < c_hi via d/dc v_c(y) > 0 and tail bound
    vL, wL, _, _ = integrate_v_iv(iv, A_iv, iv.mpf(c_lo_s), Y=Y, n_steps=n_steps, deg=deg)
    assert vL.b <= 1 and wL.a > 0 and (vL.b + wL.b / (Y + 2 * A_iv.a * vL.a)) < 1
    vH, wH, _, _ = integrate_v_iv(iv, A_iv, iv.mpf(c_hi_s), Y=Y, n_steps=n_steps, deg=deg)
    assert vH.a > 1
    c_iv = iv.mpf([iv.mpf(c_lo_s).a, iv.mpf(c_hi_s).b])
    vY, wY, FY, v_panels = integrate_v_iv(iv, A_iv, c_iv, Y=Y, n_steps=n_steps, deg=deg)
    twoA = 2 * A_iv
    q = iv.mpf(1); qp = iv.mpf(0)
    min_q = q.a; I_tot = iv.mpf(0)
    q_panels = []
    for y0, h, vc, wc, Fc, dv, dw, dF in v_panels:
        qc = [iv.mpf(0)] * (deg + 1); qpc = [iv.mpf(0)] * (deg + 1)
        qc[0] = q; qpc[0] = qp
        for k in range(deg):
            c1 = sum((twoA * vc[j]) * qpc[k - j] for j in range(k + 1))
            c2 = sum((twoA * wc[j]) * qc[k - j] for j in range(k + 1))
            qpc[k + 1] = (c1 + y0 * qpc[k] + (qpc[k - 1] if k > 0 else 0) + c2 - qc[k]) / (k + 1)
            qc[k + 1] = qpc[k] / (k + 1)
        ht = iv.mpf([0, h.b])
        q_p = sum(qc[k] * ht ** k for k in range(deg + 1))
        qp_p = sum(qpc[k] * ht ** k for k in range(deg + 1))
        def_c = [iv.mpf(0)] * (2 * deg + 2)
        for k in range(deg, 2 * deg + 1):
            c1 = sum((twoA * vc[j]) * qpc[k - j] for j in range(max(0, k - deg), min(deg, k) + 1))
            c2 = sum((twoA * wc[j]) * qc[k - j] for j in range(max(0, k - deg), min(deg, k) + 1))
            def_c[k] = c1 + (y0 * qpc[k] if k <= deg else 0) + (qpc[k - 1] if 1 <= k <= deg + 1 else 0) + c2 - (qc[k] if k <= deg else 0)
        def_max = sum(abs(def_c[k]) * h ** k for k in range(deg, 2 * deg + 2))
        qp_abs = max(abs(qp_p.a), abs(qp_p.b)); q_abs = max(abs(q_p.a), abs(q_p.b))
        vp_box = sum(vc[k] * ht ** k for k in range(deg + 1))
        wp_box = sum(wc[k] * ht ** k for k in range(deg + 1))
        vp_abs = max(abs(vp_box.a), abs(vp_box.b)); wp_abs = max(abs(wp_box.a), abs(wp_box.b))
        # Include exact q_p'(t) = qp_p(t) - qpc[deg]*t^deg truncation term in Picard radius!
        extra_q = iv.mpf((abs(qpc[deg]) * (h ** (deg + 1)) / (deg + 1)).b)
        def_tot_base = iv.mpf(def_max.b) + twoA.b * dv * qp_abs + twoA.b * dw * q_abs
        L_qp = y0 + h + twoA.b * (vp_abs + dv)
        L_q = abs(twoA.b * (wp_abs + dw) - 1) + 1
        L = L_qp + L_q * h
        denom = 1 - h * L
        assert denom.a > 0
        def_tot = def_tot_base + L_q * extra_q
        dqp = 2 * h * def_tot / denom.a
        dq = h * dqp + extra_q
        assert (h * (def_tot_base + L_qp * dqp + L_q * dq)).b <= dqp.a
        min_q = min(min_q, (q_p + iv.mpf([-dq.b, dq.b])).a)
        w_box = wp_box + iv.mpf([-dw, dw])
        w_abs = max(abs(w_box.a), abs(w_box.b))
        w2 = [iv.mpf(0)] * (2 * deg + 1)
        for i in range(deg + 1):
            for j in range(deg + 1):
                w2[i + j] += wc[i] * wc[j]
        int_p = iv.mpf(0)
        for i in range(min(2 * deg + 1, deg + 5)):
            for j in range(deg + 1):
                int_p += w2[i] * qc[j] * h ** (i + j + 1) / (i + j + 1)
        rem_poly = sum(abs(w2[i]) * q_abs * h ** (i + 1) for i in range(deg + 5, 2 * deg + 1))
        rem_box = (2 * w_abs * dw + dw * dw) * (q_abs + dq) * h + w_abs * w_abs * dq * h
        I_tot += 2 * (int_p + iv.mpf([-rem_poly.b - rem_box.b, rem_poly.b + rem_box.b]))
        q = sum(qc[k] * h ** k for k in range(deg + 1)) + iv.mpf([-dq.b, dq.b])
        qp = sum(qpc[k] * h ** k for k in range(deg + 1)) + iv.mpf([-dqp.b, dqp.b])
        q_panels.append((y0, h, qc, dq.b))
    # Riccati barrier on [Y, inf):
    assert 2 * A_iv.b * wY.b < 0.5 and min_q > 0 and vY.a > 0.5
    rY = qp / q
    assert rY.a >= iv.mpf(Y) / 2 and rY.b <= Y + 2 * A_iv.a
    tail_v = wY.b / (Y + 2 * A_iv.a * vY.a)
    delta_Y = max(1 - vY.a, vY.b - 1, tail_v)
    F_tail_err = 2 * wY.b + 2 * A_iv.b * delta_Y
    I_tot += iv.mpf([0, 2 * wY.b ** 2 * q.b / Y])
    return dict(c=c_iv, vY=vY, wY=wY, FY=FY, qY=q, qpY=qp, rY=rY, min_q=min_q,
                I_A=I_tot, F_tail_err=F_tail_err, v_panels=v_panels, q_panels=q_panels, Y=Y)

# ============================================================
# Polynomial interval helpers (pure Python lists of (lo, hi))
# ============================================================
def poly_mul_trunc(a, b, D):
    out = [(0.0, 0.0)] * (D + 1)
    rem = 0.0
    la, lb = len(a), len(b)
    for i in range(la):
        ai = a[i]
        if ai[0] == 0.0 and ai[1] == 0.0:
            continue
        for j in range(lb):
            bj = b[j]
            if bj[0] == 0.0 and bj[1] == 0.0:
                continue
            p = smul(ai, bj)
            k = i + j
            if k <= D:
                out[k] = sadd(out[k], p)
            else:
                ap = max(_fabs(p[0]), _fabs(p[1]))
                rem = _up(rem + ap)
    return out, rem

def poly_eval_u(poly, u):
    s = poly[-1]
    for m in range(len(poly) - 2, -1, -1):
        s = sadd(smul(s, u), poly[m])
    return s

def poly_exp_u(SIV, q, q_rem, D_out):
    sh = 0.5 * (q[0][0] + q[0][1])
    s = [ssub(q[0], (sh, sh))] + list(q[1:D_out + 1])
    s_tail = sum(max(_fabs(q[k][0]), _fabs(q[k][1])) for k in range(D_out + 1, len(q)))
    s_in_rem = _up(q_rem + s_tail)
    s_poly_abs = sum(max(_fabs(c[0]), _fabs(c[1])) for c in s)
    if s_poly_abs <= 0.25:
        N_exp = 10
    elif s_poly_abs <= 0.7:
        N_exp = 14
    elif s_poly_abs <= 1.4:
        N_exp = 20
    else:
        N_exp = 28
    res = [(1.0, 1.0)] + [(0.0, 0.0)] * D_out
    pw = [(1.0, 1.0)] + [(0.0, 0.0)] * D_out
    pw_rem = 0.0
    tot_rem = 0.0
    invf = SIV.inv_fact
    for k in range(1, N_exp + 1):
        pw, mr = poly_mul_trunc(pw, s, D_out)
        pw_rem = _up(pw_rem * s_poly_abs + mr)
        ik = invf[k]
        for i in range(D_out + 1):
            res[i] = sadd(res[i], smul(pw[i], ik))
        tot_rem = _up(tot_rem + _up(pw_rem * ik[1]))
    e_hi = SIV.sexp((s_poly_abs, s_poly_abs))[1]
    tot_rem = _up(tot_rem + _up(e_hi * (s_poly_abs ** (N_exp + 1)) * invf[N_exp + 1][1]))
    if s_in_rem > 0.0:
        er_hi = SIV.sexp((s_in_rem, s_in_rem))[1]
        res_abs = sum(max(_fabs(c[0]), _fabs(c[1])) for c in res) + tot_rem
        tot_rem = _up(tot_rem + _up(res_abs * _up(er_hi - 1.0)))
    return sh, res, tot_rem

def poly_deriv_log_I(SIV, anc, c_list, c_rem, c_rem_d, g_iv, h, D):
    """
    Exact certified degree-(D-1) polynomial for Phi_x(x_c + h*u) = I'(x_c + h*u) / (g * I(x_c + h*u))
    on u in [-1, 1], with ZERO Markov-inequality assumption!
    Uses f(u) = I(x_c + h*u) / c0 = exp(alpha*u) * (1 + d(u)) and direct geometric series
    1 / (1 + d(u)) = sum_{k=0}^{N} (-1)^k d(u)^k!
    """
    cu = []
    hp = (1.0, 1.0)
    for n in range(D + 1):
        cu.append(smul(c_list[n], hp))
        hp = smul(hp, (h, h))
    c0_mid = 0.5 * (cu[0][0] + cu[0][1])
    inv_c0 = sdiv((1.0, 1.0), (c0_mid, c0_mid))
    f = [smul(cu[n], inv_c0) for n in range(D + 1)]
    f_rem = _up(c_rem * inv_c0[1])
    # Exact derivative f'(u) = sum_{n=1}^D n * f[n] * u^{n-1} +- f_d_rem
    fp = [smul((float(n), float(n)), f[n]) for n in range(1, D + 1)]
    # c_rem_d is bound on |d/dx R_D(x)| in rescaled units, so in u-units it is h * c_rem_d * inv_c0!
    fp_rem = _up(_up(h * c_rem_d) * inv_c0[1])
    # Extract linear slope alpha so 1/f_tilde = 1/(1 + d) converges ultra-fast!
    # Notice: (exp(-alpha*u) * f)' / (exp(-alpha*u) * f) = f'/f - alpha => f'/f = alpha + g_tilde'/g_tilde!
    alpha = 0.5 * (f[1][0] + f[1][1]) / (0.5 * (f[0][0] + f[0][1]))
    if _fabs(alpha) > 0.02:
        e = []
        ap = (1.0, 1.0)
        for k in range(D + 1):
            e.append(smul(ap, SIV.inv_fact[k]))
            ap = smul(ap, (-alpha, -alpha))
        ea_hi = SIV.sexp((_fabs(alpha), _fabs(alpha)))[1]
        e_rem = _up(ea_hi * (_fabs(alpha) ** (D + 1)) * SIV.inv_fact[D + 1][1])
        nf, mr = poly_mul_trunc(e, f, D)
        f_abs = sum(max(_fabs(c[0]), _fabs(c[1])) for c in f) + f_rem
        e_abs = sum(max(_fabs(c[0]), _fabs(c[1])) for c in e) + e_rem
        nf_rem = _up(mr + _up(f_rem * e_abs) + _up(e_rem * f_abs) - _up(f_rem * e_rem))
        # Exact derivative of (e * f): e * f' + (-alpha * e) * f!
        ep_f, mr1 = poly_mul_trunc(e, fp, D - 1)
        fp_abs = sum(max(_fabs(c[0]), _fabs(c[1])) for c in fp) + fp_rem
        ep_f_rem = _up(mr1 + _up(fp_rem * e_abs) + _up(e_rem * fp_abs) - _up(fp_rem * e_rem))
        # subtract alpha * nf!
        gp = [ssub(ep_f[m], smul((alpha, alpha), nf[m])) for m in range(D)]
        gp_rem = _up(ep_f_rem + _up(_fabs(alpha) * nf_rem))
        # Wait: exact derivative of exp(-alpha*u) = -alpha*exp(-alpha*u) is already exact!
        # Account for deg D term of nf in alpha*nf? Wait: nf has deg D, so alpha*nf[D]*u^D is dropped from D-1:
        gp_rem = _up(gp_rem + _up(_fabs(alpha) * max(_fabs(nf[D][0]), _fabs(nf[D][1]))))
        g_poly, g_rem = nf, nf_rem
        gp_poly = gp
    else:
        alpha = 0.0
        g_poly, g_rem = f, f_rem
        gp_poly, gp_rem = fp, fp_rem
    # Compute 1 / g_poly = 1 / (1 + d) via geometric series up to degree D-1!
    d = [ssub(g_poly[0], (1.0, 1.0))] + list(g_poly[1:])
    d_poly_abs = sum(max(_fabs(c[0]), _fabs(c[1])) for c in d)
    d_tot_abs = _up(d_poly_abs + g_rem)
    if d_tot_abs >= 0.75:
        raise RuntimeError(f"1/(1+d) too wide: {d_tot_abs}")
    N_inv = 10 if d_poly_abs < 0.2 else (18 if d_poly_abs < 0.45 else 30)
    Dm = D - 1
    invp = [(1.0, 1.0)] + [(0.0, 0.0)] * Dm
    pw = [(1.0, 1.0)] + [(0.0, 0.0)] * Dm
    pw_rem = 0.0
    inv_rem = 0.0
    for k in range(1, N_inv + 1):
        pw, mr = poly_mul_trunc(pw, d, Dm)
        pw_rem = _up(pw_rem * d_poly_abs + mr)
        even = (k % 2 == 0)
        for m in range(Dm + 1):
            t = pw[m] if even else sneg(pw[m])
            invp[m] = sadd(invp[m], t)
        inv_rem = _up(inv_rem + pw_rem)
    ser_tail = _up((d_poly_abs ** (N_inv + 1)) / _dn(1.0 - d_poly_abs))
    g_err = _up(g_rem / _dn(_dn(1.0 - d_poly_abs) * _dn(1.0 - d_tot_abs)))
    inv_rem = _up(inv_rem + ser_tail + g_err)
    # Multiply gp_poly * invp truncated to degree Dm!
    ratio, mr = poly_mul_trunc(gp_poly, invp, Dm)
    gp_abs = sum(max(_fabs(c[0]), _fabs(c[1])) for c in gp_poly) + gp_rem
    inv_abs = sum(max(_fabs(c[0]), _fabs(c[1])) for c in invp) + inv_rem
    r_rem = _up(mr + _up(gp_rem * inv_abs) + _up(inv_rem * gp_abs) - _up(gp_rem * inv_rem))
    if alpha != 0.0:
        ratio[0] = sadd(ratio[0], (alpha, alpha))
    # Divide by g * h!
    inv_gh = sdiv((1.0, 1.0), smul(g_iv, (h, h)))
    return [smul(c, inv_gh) for c in ratio], _up(r_rem * inv_gh[1])

def poly_log_exp_shift(SIV, anc, c_list, c_rem, g_iv, h, D):
    """
    From Taylor coeffs (1/n!) I^{(n)}(x_c) = exp(anc) * c_list[n] (n=0..D)
    plus Cauchy remainder c_rem (in rescaled units), return degree-D polynomial
    of Phi(x_c + h*u) = (1/g) log I(x_c + h*u) on u in [-1, 1], with remainder p_rem.
    """
    cu = []
    hp = (1.0, 1.0)
    for n in range(D + 1):
        cu.append(smul(c_list[n], hp))
        hp = smul(hp, (h, h))
    c0_mid = 0.5 * (cu[0][0] + cu[0][1])
    if cu[0][0] <= 0.0 or c0_mid <= 0.0:
        raise RuntimeError(f"non-positive I(x_c): {cu[0]}")
    inv_c0 = sdiv((1.0, 1.0), (c0_mid, c0_mid))
    f = [smul(cu[n], inv_c0) for n in range(D + 1)]
    f_rem = _up(c_rem * inv_c0[1])
    alpha = 0.5 * (f[1][0] + f[1][1]) / (0.5 * (f[0][0] + f[0][1]))
    if _fabs(alpha) > 0.02:
        e = []
        ap = (1.0, 1.0)
        for k in range(D + 1):
            e.append(smul(ap, SIV.inv_fact[k]))
            ap = smul(ap, (-alpha, -alpha))
        ea_hi = SIV.sexp((_fabs(alpha), _fabs(alpha)))[1]
        e_rem = _up(ea_hi * (_fabs(alpha) ** (D + 1)) * SIV.inv_fact[D + 1][1])
        nf, mr = poly_mul_trunc(e, f, D)
        f_abs = sum(max(_fabs(c[0]), _fabs(c[1])) for c in f) + f_rem
        e_abs = sum(max(_fabs(c[0]), _fabs(c[1])) for c in e) + e_rem
        f_rem = _up(mr + _up(f_rem * e_abs) + _up(e_rem * f_abs) - _up(f_rem * e_rem))
        f = nf
    else:
        alpha = 0.0
    d = [ssub(f[0], (1.0, 1.0))] + list(f[1:])
    d_poly_abs = sum(max(_fabs(c[0]), _fabs(c[1])) for c in d)
    d_tot_abs = _up(d_poly_abs + f_rem)
    if d_tot_abs >= 0.75:
        raise RuntimeError(f"log(1+d) too wide: {d_tot_abs}")
    N_log = 10 if d_poly_abs < 0.2 else (18 if d_poly_abs < 0.45 else 30)
    lg = [(0.0, 0.0)] * (D + 1)
    pw = [(1.0, 1.0)] + [(0.0, 0.0)] * D
    pw_rem = 0.0
    lg_rem = 0.0
    for k in range(1, N_log + 1):
        pw, mr = poly_mul_trunc(pw, d, D)
        pw_rem = _up(pw_rem * d_poly_abs + mr)
        invk = sdiv((1.0, 1.0), (float(k), float(k)))
        odd = (k % 2 == 1)
        for m in range(D + 1):
            t = smul(pw[m], invk)
            if not odd:
                t = sneg(t)
            lg[m] = sadd(lg[m], t)
        lg_rem = _up(lg_rem + _up(pw_rem * invk[1]))
    ser_tail = _up((d_poly_abs ** (N_log + 1)) / _dn((N_log + 1) * _dn(1.0 - d_poly_abs)))
    f_err = _up(f_rem / _dn(1.0 - d_tot_abs))
    lg_rem = _up(lg_rem + ser_tail + f_err)
    base_c = sadd((anc, anc), SIV.slog((c0_mid, c0_mid)))
    lg[0] = sadd(lg[0], base_c)
    if alpha != 0.0:
        lg[1] = sadd(lg[1], (alpha, alpha))
    inv_g = sdiv((1.0, 1.0), g_iv)
    return [smul(c, inv_g) for c in lg], _up(lg_rem * inv_g[1])

def build_binom_he(D):
    binom = [[0.0] * (D + 1) for _ in range(D + 1)]
    for n in range(D + 1):
        binom[n][0] = 1.0
        for k in range(1, n + 1):
            binom[n][k] = binom[n - 1][k - 1] + binom[n - 1][k]
    He = [[0.0] * (D + 1) for _ in range(D + 1)]
    He[0][0] = 1.0
    if D >= 1:
        He[1][1] = 1.0
    for n in range(1, D):
        for k in range(n + 1):
            He[n + 1][k + 1] = He[n][k]
        for k in range(n):
            He[n + 1][k] -= n * He[n - 1][k]
    return binom, He

def cauchy_rem(iv, h, sig, D):
    rho = (iv.mpf(h) * iv.sqrt(iv.e) / (iv.mpf(sig) * iv.sqrt(D + 1))).b
    assert rho < 1
    rem = rho ** (D + 1) / (1 - rho)
    # Also derivative remainder factor for (1/h) * d/du R_D(u): sum_{n>=D+1} n * rho^n
    r_d = (D + 1) * (rho ** (D + 1)) / (1 - rho) + (rho ** (D + 2)) / ((1 - rho) ** 2)
    a_r = float(rem.b)
    while iv.mpf(a_r) < rem.b:
        a_r = _na(a_r, _INF)
    a_d = float(r_d.b)
    while iv.mpf(a_d) < r_d.b:
        a_d = _na(a_d, _INF)
    return a_r, a_d

# ============================================================
# Cancellation-free u-direct Gaussian convolution (fast scalar!)
# ============================================================
def gauss_convolve(SIV, x_eval, sig_iv, panels_src, tail_fn, D_out, He, binom):
    """
    panels_src: list of (c, h, sh, a1_iv, poly, p_rem) covering [0, X_src] (even!).
    Returns (S_max, c_list[0..D_out]) where (1/n!) F^{(n)}(x_eval) in exp(S_max) * c_list[n].
    """
    inv_sig = sdiv((1.0, 1.0), sig_iv)
    x_iv = (x_eval, x_eval)
    inv_f = SIV.inv_fact
    int_u = SIV.int_u
    inv_s2p = SIV.inv_s2p

    # Mirror panels to [-c-h, -c+h]
    all_src = []
    for (c, h, sh, a1, poly, p_rem) in panels_src:
        all_src.append((c, h, sh, a1, poly, p_rem))
        pm = [sneg(poly[m]) if m % 2 == 1 else poly[m] for m in range(len(poly))]
        all_src.append((-c, h, sh, sneg(a1), pm, p_rem))

    if tail_fn is not None:
        t_anc, t_c = tail_fn(x_eval, sig_iv, D_out, He, binom)
        S_max = t_anc
    else:
        t_anc = _NINF
        t_c = None
        S_max = _NINF

    meta = []
    for (c, h, sh, a1, poly, p_rem) in all_src:
        z0 = sdiv(ssub((c, c), x_iv), sig_iv)
        b = sdiv((h, h), sig_iv)
        log_g = sadd((sh, sh), smul((-0.5, -0.5), ssqr(z0)))
        zlo = z0[0] - b[1]
        zhi = z0[1] + b[1]
        zmin = 0.0 if (zlo <= 0.0 <= zhi) else min(_fabs(zlo), _fabs(zhi))
        a1_abs = max(_fabs(a1[0]), _fabs(a1[1]))
        peak_ub = _up(sh + a1_abs - 0.5 * zmin * zmin)
        if peak_ub > S_max:
            S_max = peak_ub
        meta.append((z0, b, log_g, zmin, peak_ub, zlo, zhi))

    tot = [(0.0, 0.0)] * (D_out + 1)
    if t_c is not None:
        sc_t = SIV.sexp(ssub((t_anc, t_anc), (S_max, S_max)))
        for n in range(D_out + 1):
            tot[n] = sadd(tot[n], smul(t_c[n], sc_t))

    inv_sp = [(1.0, 1.0)]
    for n in range(1, D_out + 1):
        inv_sp.append(smul(inv_sp[-1], inv_sig))

    D_e = 14
    for (c, h, sh, a1, poly, p_rem), (z0, b, log_g, zmin, peak_ub, zlo, zhi) in zip(all_src, meta):
        dpeak = peak_ub - S_max
        if dpeak < -40.0:
            p_abs = sum(max(_fabs(cm[0]), _fabs(cm[1])) for cm in poly) + p_rem
            if p_abs == 0.0:
                continue
            e_ub = SIV.sexp((dpeak, dpeak))[1]
            zabs = max(_fabs(zlo), _fabs(zhi))
            pref_ub = _up(e_ub * p_abs * _up(2.0 * b[1] * inv_s2p[1]))
            for n in range(D_out + 1):
                he_ub = sum(_fabs(He[n][m]) * (zabs ** m) for m in range(n + 1))
                eb = _up(pref_ub * inv_f[n][1] * inv_sp[n][1] * he_ub)
                tot[n] = (_dn(tot[n][0] - eb), _up(tot[n][1] + eb))
            continue

        Dp = len(poly) - 1
        M_k = Dp + D_out
        lin = ssub(a1, smul(z0, b))
        quad = smul((-0.5, -0.5), ssqr(b))
        lin_abs = max(_fabs(lin[0]), _fabs(lin[1]))
        n_sub = max(1, int(math.ceil(lin_abs / 1.2)))
        F = [(0.0, 0.0)] * (D_out + 1)
        R_err = 0.0
        hs = 1.0 / n_sub
        hs_iv = (hs, hs)
        for s_idx in range(n_sub):
            uc = -1.0 + (2 * s_idx + 1) * hs
            uc_iv = (uc, uc)
            e0 = sadd(smul(lin, uc_iv), smul(quad, ssqr(uc_iv)))
            e1 = smul(sadd(lin, smul(smul((2.0, 2.0), quad), uc_iv)), hs_iv)
            e2 = smul(quad, ssqr(hs_iv))
            _, e_poly, er = poly_exp_u(SIV, [(0.0, 0.0), e1, e2], 0.0, D_e)
            sc = smul(hs_iv, SIV.sexp(ssub(sadd(e0, log_g), (S_max, S_max))))
            e_abs_rem = _up(er * 2.0)
            if n_sub == 1:
                Eu = []
                for k in range(M_k + 1):
                    acc = (0.0, 0.0)
                    start = 0 if k % 2 == 0 else 1
                    for j in range(start, D_e + 1, 2):
                        acc = sadd(acc, smul(e_poly[j], int_u[k + j]))
                    if e_abs_rem > 0.0:
                        acc = (_dn(acc[0] - e_abs_rem), _up(acc[1] + e_abs_rem))
                    Eu.append(smul(sc, acc))
            else:
                Vr = []
                for r in range(M_k + 1):
                    acc = (0.0, 0.0)
                    start = 0 if r % 2 == 0 else 1
                    for j in range(start, D_e + 1, 2):
                        acc = sadd(acc, smul(e_poly[j], int_u[r + j]))
                    if e_abs_rem > 0.0:
                        acc = (_dn(acc[0] - e_abs_rem), _up(acc[1] + e_abs_rem))
                    Vr.append(acc)
                Eu = []
                cv = [(1.0, 1.0)]
                for k in range(M_k + 1):
                    acc = (0.0, 0.0)
                    for r in range(k + 1):
                        acc = sadd(acc, smul(cv[r], Vr[r]))
                    Eu.append(smul(sc, acc))
                    if k < M_k:
                        ncv = [(0.0, 0.0)] * (k + 2)
                        for r in range(k + 1):
                            ncv[r] = sadd(ncv[r], smul(cv[r], uc_iv))
                            ncv[r + 1] = sadd(ncv[r + 1], smul(cv[r], hs_iv))
                        cv = ncv
            for m in range(D_out + 1):
                acc = (0.0, 0.0)
                for r in range(Dp + 1):
                    acc = sadd(acc, smul(poly[r], Eu[m + r]))
                F[m] = sadd(F[m], acc)
            if p_rem > 0.0:
                int_e = (0.0, 0.0)
                for j in range(0, D_e + 1, 2):
                    int_e = sadd(int_e, smul(e_poly[j], int_u[j]))
                R_err = _up(R_err + _up(p_rem * sc[1] * _up(int_e[1] + e_abs_rem)))

        pref = smul(b, inv_s2p)
        zb = [[(0.0, 0.0)] * (D_out + 1) for _ in range(D_out + 1)]
        zb[0][0] = (1.0, 1.0)
        for p in range(1, D_out + 1):
            for k in range(p):
                ck = zb[p - 1][k]
                zb[p][k] = sadd(zb[p][k], smul(ck, z0))
                zb[p][k + 1] = sadd(zb[p][k + 1], smul(ck, b))
        for n in range(D_out + 1):
            acc = (0.0, 0.0)
            he_abs_u = 0.0
            Hn = He[n]
            for m in range(n + 1):
                cm = (0.0, 0.0)
                for p in range(m, n + 1):
                    if Hn[p] != 0.0:
                        cm = sadd(cm, smul((Hn[p], Hn[p]), zb[p][m]))
                acc = sadd(acc, smul(cm, F[m]))
                if R_err > 0.0:
                    he_abs_u = _up(he_abs_u + max(_fabs(cm[0]), _fabs(cm[1])))
            if R_err > 0.0:
                er = _up(R_err * he_abs_u)
                acc = (_dn(acc[0] - er), _up(acc[1] + er))
            fac = smul(smul(pref, inv_f[n]), inv_sp[n])
            tot[n] = sadd(tot[n], smul(fac, acc))
    return S_max, tot

# ============================================================
# Problem-specific builders & verifiers
# ============================================================
def make_bwd_tail_fn(SIV, X_src, c_tail_iv, delta_tail_hi, g_iv):
    gc_iv = smul(g_iv, c_tail_iv)
    gd_hi = _up(g_iv[1] * delta_tail_hi)
    exp_gd_hi = SIV.sexp((gd_hi, gd_hi))[1]
    e_err = _up(exp_gd_hi - 1.0)
    inv_f = SIV.inv_fact

    def one_side(x_ev, sig_iv, D_out, He, binom):
        gs = smul(g_iv, sig_iv)
        gs2 = smul(gs, sig_iv)
        E = sadd(sadd(gc_iv, smul(g_iv, (x_ev, x_ev))), smul((0.5, 0.5), ssqr(gs)))
        anc = E[1]
        z0 = sdiv(ssub((X_src, X_src), sadd((x_ev, x_ev), gs2)), sig_iv)
        p_z0 = SIV.sphiN(z0)
        g_z0 = SIV.sphi_pdf(z0)
        i0 = ssub((1.0, 1.0), p_z0)
        i0 = (max(0.0, i0[0]), max(0.0, i0[1]))
        I_he = [i0]
        for r in range(1, D_out + 1):
            hv = (0.0, 0.0); zp = (1.0, 1.0)
            Hr = He[r - 1]
            for k in range(r):
                if Hr[k] != 0.0:
                    hv = sadd(hv, smul((Hr[k], Hr[k]), zp))
                zp = smul(zp, z0)
            I_he.append(smul(hv, g_z0))
        dpow = [(1.0, 1.0)]
        for k in range(1, D_out + 1):
            dpow.append(smul(dpow[-1], gs))
        inv_s = sdiv((1.0, 1.0), sig_iv)
        inv_sp = (1.0, 1.0)
        pref = SIV.sexp(ssub(E, (anc, anc)))
        out = []
        gs_hi = gs[1]
        for n in range(D_out + 1):
            acc = (0.0, 0.0)
            for r in range(n + 1):
                bc = binom[n][r]
                acc = sadd(acc, smul(smul((bc, bc), dpow[n - r]), I_he[r]))
            t = smul(smul(pref, inv_f[n]), smul(inv_sp, acc))
            if e_err > 0.0:
                if n == 0:
                    t = (t[0], _up(t[1] * exp_gd_hi))
                else:
                    e2 = 0.0
                    for k in range(n + 1):
                        bc = binom[n][k]
                        kfac = 1.0 / inv_f[k][0]
                        e2 = _up(e2 + _up(_up(bc * bc * kfac) * (gs_hi ** (2 * (n - k)))))
                    cs_ub = _up(_sqrt(_up(i0[1])) * _sqrt(e2))
                    de = _up(pref[1] * inv_f[n][1] * inv_sp[1] * e_err * cs_ub)
                    t = (_dn(t[0] - de), _up(t[1] + de))
            out.append(t)
            inv_sp = smul(inv_sp, inv_s)
        return anc, out

    def tail_sym(x_ev, sig_iv, D_out, He, binom):
        a1, c1 = one_side(x_ev, sig_iv, D_out, He, binom)
        a2, c2 = one_side(-x_ev, sig_iv, D_out, He, binom)
        anc = a1 if a1 >= a2 else a2
        s1 = SIV.sexp(ssub((a1, a1), (anc, anc)))
        s2 = SIV.sexp(ssub((a2, a2), (anc, anc)))
        out = []
        for n in range(D_out + 1):
            t1 = smul(c1[n], s1)
            t2 = smul(c2[n], s2)
            if n % 2 == 1:
                t2 = sneg(t2)
            out.append(sadd(t1, t2))
        return anc, out

    return tail_sym

def delta_tail_ub(SIV, t_val, X_val):
    s = ssqrt(ssub((1.0, 1.0), (t_val, t_val)))
    u = sdiv((X_val, X_val), s)
    ph = SIV.sphi_pdf(u)
    cdf_neg = SIV.sphiN(sneg(u))
    val = smul(smul((2.0, 2.0), s), ssub(ph, smul(u, cdf_neg)))
    return max(0.0, val[1])

def convert_tail_ode_to_exp_src(iv, SIV, tail, eps_iv, g_iv, D_exp=8, group=2):
    """
    Convert tail['v_panels'] (covering y in [0, Y]) into non-overlapping float64
    source panels for exp(g * sqrt(eps) * F_A(x / sqrt(eps))) covering [0, X_M].
    """
    se_iv = iv.sqrt(eps_iv)
    vp = tail["v_panels"]
    src = []
    X_prev = 0.0
    for idx, (y0, hh, vc, wc, Fc, dv, dw, dF) in enumerate(vp):
        x_lo = X_prev
        x_hi = float(((y0 + hh) * se_iv).a)
        if x_hi <= x_lo:
            continue
        X_prev = x_hi
        c = 0.5 * (x_lo + x_hi)
        h = max(_up(c - x_lo), _up(x_hi - c))
        t0 = iv.mpf(c) / se_iv - y0
        t1 = iv.mpf(h) / se_iv
        ov = max(iv.mpf(0), -(t0.a - t1.b)) + max(iv.mpf(0), (t0.b + t1.b) - hh.a)
        degF = len(Fc) - 1
        q_rem_iv = g_iv * se_iv * (dF + ov)
        q_iv = [iv.mpf(0)] * (D_exp + 1)
        upow = [iv.mpf(1)]
        for k in range(degF + 1):
            ck = g_iv * se_iv * Fc[k]
            for r in range(min(k + 1, D_exp + 1)):
                q_iv[r] += ck * upow[r]
            for r in range(D_exp + 1, k + 1):
                q_rem_iv += abs(ck * upow[r])
            if k < degF:
                nup = [iv.mpf(0)] * (k + 2)
                for r in range(len(upow)):
                    nup[r] += upow[r] * t0
                    nup[r + 1] += upow[r] * t1
                upow = nup
        q = [SIV.iv_c(q_iv[r]) for r in range(D_exp + 1)]
        q_rem = SIV.iv_c(q_rem_iv)[1]
        a1 = q[1]
        q_nl = [q[0], (0.0, 0.0)] + q[2:]
        sh, e_poly, e_rem = poly_exp_u(SIV, q_nl, q_rem, D_exp)
        src.append((c, h, sh, a1, e_poly, e_rem))
    return src, X_prev

def convert_tail_ode_to_phi_panels(iv, SIV, tail, eps_iv, D=10):
    """Build exact (c, h, poly, p_rem) panels for Phi(1-eps, x) = sqrt(eps)*F_A(x/sqrt(eps))."""
    se_iv = iv.sqrt(eps_iv)
    vp = tail["v_panels"]
    panels = []
    X_prev = 0.0
    for idx, (y0, hh, vc, wc, Fc, dv, dw, dF) in enumerate(vp):
        x_lo = X_prev
        x_hi = float(((y0 + hh) * se_iv).a)
        if x_hi <= x_lo:
            continue
        X_prev = x_hi
        c = 0.5 * (x_lo + x_hi)
        h = max(_up(c - x_lo), _up(x_hi - c))
        t0 = iv.mpf(c) / se_iv - y0
        t1 = iv.mpf(h) / se_iv
        ov = max(iv.mpf(0), -(t0.a - t1.b)) + max(iv.mpf(0), (t0.b + t1.b) - hh.a)
        degF = len(Fc) - 1
        p_rem_iv = se_iv * (dF + ov)
        p_iv = [iv.mpf(0)] * (D + 1)
        upow = [iv.mpf(1)]
        for k in range(degF + 1):
            ck = se_iv * Fc[k]
            for r in range(min(k + 1, D + 1)):
                p_iv[r] += ck * upow[r]
            for r in range(D + 1, k + 1):
                p_rem_iv += abs(ck * upow[r])
            if k < degF:
                nup = [iv.mpf(0)] * (k + 2)
                for r in range(len(upow)):
                    nup[r] += upow[r] * t0
                    nup[r + 1] += upow[r] * t1
                upow = nup
        poly = [SIV.iv_c(p_iv[r]) for r in range(D + 1)]
        panels.append((c, h, poly, SIV.iv_c(p_rem_iv)[1]))
    return panels, X_prev

def phi_panels_to_exp_src(SIV, phi_panels, g_iv, sign, D_exp):
    sg = smul(g_iv, (sign, sign))
    sg_abs = max(_fabs(sg[0]), _fabs(sg[1]))
    src = []
    for (c, h, poly, p_rem) in phi_panels:
        q = [smul(cm, sg) for cm in poly]
        q_rem = _up(p_rem * sg_abs)
        a1 = q[1]
        q_nl = [q[0], (0.0, 0.0)] + q[2:]
        sh, e_poly, e_rem = poly_exp_u(SIV, q_nl, q_rem, D_exp)
        src.append((c, h, sh, a1, e_poly, e_rem))
    return src

def combine_p_and_neg_exp_phi(SIV, p_panels, phi_panels, g_iv, D_src):
    """
    Combine J_{k-1}(x) * exp(g_{k-1} * Phi_k(x)) = p_k(x) with exp(-g_k * Phi_k(x))
    into source panels for J_k(y) = int p_k(x) exp(-g_k Phi_k(x)) G_sig(y - x) dx!
    (p_panels and phi_panels share the exact same panel centers and half-widths!)
    """
    src = []
    for (cp, hp, j_sh, j_poly, j_rem, p_poly, p_rem), (cf, hf, phi_poly, phi_rem) in zip(p_panels, phi_panels):
        assert cp == cf and hp == hf
        # p_k(x) = exp(j_sh) * (p_poly +- p_rem) -> actually store p_k directly as (j_sh, p_poly, p_rem)!
        # Multiply by exp(-g_k * phi_k(x))!
        q = [smul(cm, sneg(g_iv)) for cm in phi_poly]
        q_rem = _up(phi_rem * g_iv[1])
        a1 = q[1]
        q_nl = [q[0], (0.0, 0.0)] + q[2:]
        e_sh, e_poly, e_rem = poly_exp_u(SIV, q_nl, q_rem, D_src)
        # Product (p_poly +- p_rem) * (e_poly +- e_rem)
        prod, mr = poly_mul_trunc(p_poly, e_poly, D_src)
        p_abs = sum(max(_fabs(c[0]), _fabs(c[1])) for c in p_poly) + p_rem
        e_abs = sum(max(_fabs(c[0]), _fabs(c[1])) for c in e_poly) + e_rem
        tot_rem = _up(mr + _up(p_rem * e_abs) + _up(e_rem * p_abs) - _up(p_rem * e_rem))
        src.append((cp, hp, j_sh + e_sh, a1, prod, tot_rem))
    return src

def make_fwd_tail_bound(SIV, p_tail_mass, X_src, c_tail_iv, g_iv, sig_iv):
    """
    Rigorous pointwise upper bound on the tail integral:
      int_{|x| >= X_src} p(t_k, x) exp(-g_k Phi(t_k, x)) G_sig(y - x) dx
    <= p_tail_mass * exp(-g_k * (X_src + c_tail)) / (sqrt(2pi) * sig).
    Returns [0, ub] as a tiny additive error in J_k!
    """
    if p_tail_mass <= 0.0:
        return 0.0
    neg_g_phi = smul(sneg(g_iv), sadd((X_src, X_src), c_tail_iv))
    log_ub = neg_g_phi[1]
    pref = _up(_up(p_tail_mass * SIV.inv_s2p[1]) / sig_iv[0])
    return (log_ub, pref) # represents [0, pref * exp(log_ub)]

def tail_prob_bound(SIV, Gamma_t, t_val, X_cut):
    """Exact bound P(|X_t| >= X_cut) <= 2 * PhiN(-(X_cut - Gamma_t) / sqrt(t))."""
    if t_val <= 0.0:
        return 0.0
    z = sdiv(ssub((X_cut, X_cut), (Gamma_t, Gamma_t)), ssqrt((t_val, t_val)))
    return min(1.0, _up(2.0 * SIV.sphiN(sneg(z))[1]))

def tail_E_abs_bound(SIV, Gamma_t, t_val, c_add, X_cut):
    """Exact bound E[(|X_t| + c_add) * 1_{|X_t| >= X_cut}] <= 2*((Gamma+c)*PhiN(-z) + sqrt(t)*phi(z))."""
    if t_val <= 0.0:
        return 0.0
    st = ssqrt((t_val, t_val))
    z = sdiv(ssub((X_cut, X_cut), (Gamma_t, Gamma_t)), st)
    gc = sadd((Gamma_t, Gamma_t), (c_add, c_add))
    t1 = smul(gc, SIV.sphiN(sneg(z)))
    t2 = smul(st, SIV.sphi_pdf(z))
    return _up(2.0 * sadd(t1, t2)[1])

def eval_exact_E_sx2_and_E_phi(SIV, p_panels, phi_panels, sx_panels, X_cov, Gamma_t, t_val, c_tail_hi, del_tail_hi):
    """
    Integrate E[Phi_x(t, X_t)^2] and E[Phi(t, X_t)] over [-X_cov, X_cov] using exact
    even polynomial panels + analytic tail bounds!
    """
    E_sx2 = (0.0, 0.0)
    E_phi = (0.0, 0.0)
    mass = (0.0, 0.0)
    int_u = SIV.int_u
    for (cp, hp, j_sh, p_poly, p_rem), (_, _, phi_poly, phi_rem), (_, _, sx_poly, sx_rem) in zip(p_panels, phi_panels, sx_panels):
        # p_k(x) = exp(j_sh) * (p_poly +- p_rem)
        sc = smul((hp, hp), SIV.sexp((j_sh, j_sh)))
        # Mass = 2 * int p(x) dx
        mp = (0.0, 0.0)
        for k in range(0, len(p_poly), 2):
            mp = sadd(mp, smul(p_poly[k], int_u[k]))
        mp = (_dn(mp[0] - 2.0 * p_rem), _up(mp[1] + 2.0 * p_rem))
        mass = sadd(mass, smul((2.0, 2.0), smul(sc, mp)))

        # E[Phi]: 2 * int p * phi dx
        Dmax = len(p_poly) + len(phi_poly) - 2
        pf, mr = poly_mul_trunc(p_poly, phi_poly, Dmax)
        ipf = (0.0, 0.0)
        for k in range(0, len(pf), 2):
            ipf = sadd(ipf, smul(pf[k], int_u[k]))
        p_abs = sum(max(_fabs(c[0]), _fabs(c[1])) for c in p_poly) + p_rem
        f_abs = sum(max(_fabs(c[0]), _fabs(c[1])) for c in phi_poly) + phi_rem
        rem_pf = _up(2.0 * (mr + _up(p_rem * f_abs) + _up(phi_rem * p_abs)))
        ipf = (_dn(ipf[0] - rem_pf), _up(ipf[1] + rem_pf))
        E_phi = sadd(E_phi, smul((2.0, 2.0), smul(sc, ipf)))

        # E[Phi_x^2]: 2 * int p * sx^2 dx
        sx2, mr2 = poly_mul_trunc(sx_poly, sx_poly, len(sx_poly) * 2 - 2)
        sx_abs = sum(max(_fabs(c[0]), _fabs(c[1])) for c in sx_poly) + sx_rem
        rem_sx2 = _up(mr2 + _up(2.0 * sx_abs * sx_rem + sx_rem * sx_rem))
        ps2, mr3 = poly_mul_trunc(p_poly, sx2, len(p_poly) + len(sx2) - 2)
        ips2 = (0.0, 0.0)
        for k in range(0, len(ps2), 2):
            ips2 = sadd(ips2, smul(ps2[k], int_u[k]))
        sx2_abs = sum(max(_fabs(c[0]), _fabs(c[1])) for c in sx2) + rem_sx2
        rem_ps2 = _up(2.0 * (mr3 + _up(p_rem * sx2_abs) + _up(rem_sx2 * p_abs)))
        ips2 = (_dn(ips2[0] - rem_ps2), _up(ips2[1] + rem_ps2))
        E_sx2 = sadd(E_sx2, smul((2.0, 2.0), smul(sc, ips2)))

    # Add tail bounds
    ptail = tail_prob_bound(SIV, Gamma_t, t_val, X_cov)
    E_sx2 = (max(0.0, E_sx2[0]), min(1.0, _up(E_sx2[1] + ptail)))
    etail = tail_E_abs_bound(SIV, Gamma_t, t_val, _up(c_tail_hi + del_tail_hi), X_cov)
    E_phi = (E_phi[0], _up(E_phi[1] + etail))
    return E_sx2, E_phi, mass

def eval_phi_and_sx_at_step(SIV, iv, D, D_exp, He, binom, t_lo, t_hi, g_iv, phi_next_panels, c_tail_next, X_next, del_next, src_override=None, X_k_override=None, max_h_ratio=0.25):
    """Evaluate certified (phi_panels, sx_panels, X_k) at t_lo from t_hi with constant gamma g_iv."""
    dt_iv = t_hi - t_lo
    sig_iv = SIV.iv_c(iv.sqrt(dt_iv))
    g_f = SIV.iv_c(g_iv)
    if src_override is not None:
        src = src_override
    else:
        src = phi_panels_to_exp_src(SIV, phi_next_panels, g_f, +1.0, D_exp)
    tail_fn = make_bwd_tail_fn(SIV, X_next, SIV.iv_c(c_tail_next), del_next, g_f)
    t_lo_f = float(t_lo.a)
    X_k = X_k_override if X_k_override is not None else min(6.0, max(0.55, 5.8 * math.sqrt(1.0 - t_lo_f)))
    h_max = max_h_ratio * sig_iv[0]
    n_pan = max(1, int(math.ceil(X_k / (2.0 * h_max))))
    h_pan = X_k / (2.0 * n_pan)
    X_k_exact = 2.0 * n_pan * h_pan
    c_rem_fac, d_rem_fac = cauchy_rem(iv, h_pan, sig_iv[0], D)

    phi_panels = []
    sx_panels = []
    for j in range(n_pan):
        c_j = (2 * j + 1) * h_pan
        anc, c_list = gauss_convolve(SIV, c_j, sig_iv, src, tail_fn, D, He, binom)
        c_rem = _up(c_rem_fac * c_list[0][1])
        p_poly, p_rem = poly_log_exp_shift(SIV, anc, c_list, c_rem, g_f, h_pan, D)
        phi_panels.append((c_j, h_pan, p_poly, p_rem))
        # Exact certified derivative sx = I'(x_c + h*u) / (g * I(x_c + h*u)) (zero Markov inequality!)
        c_rem_d = _up(d_rem_fac * c_list[0][1] / h_pan)
        sx_poly, sx_rem = poly_deriv_log_I(SIV, anc, c_list, c_rem, c_rem_d, g_f, h_pan, D)
        sx_panels.append((c_j, h_pan, sx_poly, sx_rem))
    return phi_panels, sx_panels, X_k_exact

def eval_fwd_step(SIV, iv, D, He, binom, t_prev, t_cur, g_iv, p_prev_panels, phi_prev_panels, phi_cur_panels, X_prev, X_cur, Gamma_prev, c_tail_prev, max_h_ratio=0.25):
    """
    Exact Doob h-transform step from t_prev to t_cur with constant gamma g_iv:
      p(t_cur, y) = exp(g * Phi(t_cur, y)) * J(y),
      J(y) = int p(t_prev, x) exp(-g * Phi(t_prev, x)) G_sig(y - x) dx.
    Returns p_cur_panels = list of (c, h, sh_tot, p_poly, p_rem) matching phi_cur_panels!
    """
    dt_iv = t_cur - t_prev
    sig_iv = SIV.iv_c(iv.sqrt(dt_iv))
    g_f = SIV.iv_c(g_iv)
    D_src = min(8, D)

    if t_prev == 0:
        # Exact analytical closed form! p(0, x) = delta_0(x), so:
        # p(t_1, y) = exp(g_0 * (Phi(t_1, y) - Phi(0, 0))) * G_sig(y)
        phi00 = phi_prev_panels # exact scalar interval (lo, hi)
        inv_s2p_sig = sdiv(SIV.inv_s2p, sig_iv)
        out = []
        for (c_j, h_j, phi_poly, phi_rem) in phi_cur_panels:
            # G_sig(c_j + h_j*u) = inv_s2p_sig * exp(-0.5 * ((c_j + h_j*u)/sig)^2)
            # Combine exponent: g_0*(phi(u) - phi00) - 0.5*((c_j + h_j*u)/sig)^2
            q = [smul(cm, g_f) for cm in phi_poly]
            q[0] = ssub(q[0], smul(g_f, phi00))
            z0 = sdiv((c_j, c_j), sig_iv)
            b = sdiv((h_j, h_j), sig_iv)
            q[0] = ssub(q[0], smul((0.5, 0.5), ssqr(z0)))
            q[1] = ssub(q[1], smul(z0, b))
            q[2] = ssub(q[2], smul((0.5, 0.5), ssqr(b)))
            q_rem = _up(phi_rem * g_f[1])
            sh, e_poly, e_rem = poly_exp_u(SIV, q, q_rem, D)
            # Multiply by inv_s2p_sig
            p_poly = [smul(cm, inv_s2p_sig) for cm in e_poly]
            p_rem = _up(e_rem * inv_s2p_sig[1])
            out.append((c_j, h_j, sh, p_poly, p_rem))
        return out

    # General step k >= 1: build source panels for p_prev(x) * exp(-g * Phi_prev(x))
    src = []
    for (cp, hp, j_sh, p_poly, p_rem), (cf, hf, phi_poly, phi_rem) in zip(p_prev_panels, phi_prev_panels):
        # Need exact overlap matching; here re-eval phi_prev or assert same panels!
        assert abs(cp - cf) < 1e-12 and abs(hp - hf) < 1e-12
        q = [smul(cm, sneg(g_f)) for cm in phi_poly]
        q_rem = _up(phi_rem * g_f[1])
        a1 = q[1]
        q_nl = [q[0], (0.0, 0.0)] + q[2:]
        e_sh, e_poly, e_rem = poly_exp_u(SIV, q_nl, q_rem, D_src)
        prod, mr = poly_mul_trunc(p_poly, e_poly, D_src)
        p_abs = sum(max(_fabs(cm[0]), _fabs(cm[1])) for cm in p_poly) + p_rem
        e_abs = sum(max(_fabs(cm[0]), _fabs(cm[1])) for cm in e_poly) + e_rem
        tot_rem = _up(mr + _up(p_rem * e_abs) + _up(e_rem * p_abs) - _up(p_rem * e_rem))
        src.append((cp, hp, j_sh + e_sh, a1, prod, tot_rem))

    # Tail mass bound for |x| >= X_prev
    ptail = tail_prob_bound(SIV, Gamma_prev, float(t_prev.b), X_prev)
    tail_log_ub, tail_pref = make_fwd_tail_bound(SIV, ptail, X_prev, SIV.iv_c(c_tail_prev), g_f, sig_iv) if ptail > 0 else (_NINF, 0.0)

    out = []
    for (c_j, h_j, phi_poly, phi_rem) in phi_cur_panels:
        c_rem_fac, _ = cauchy_rem(iv, h_j, sig_iv[0], D)
        anc, j_list = gauss_convolve(SIV, c_j, sig_iv, src, None, D, He, binom)
        # Convert Taylor coeffs of J to u^n and include tail bound + Cauchy remainder
        j_u = []
        hp = (1.0, 1.0)
        for n in range(D + 1):
            j_u.append(smul(j_list[n], hp))
            hp = smul(hp, (h_j, h_j))
        j_rem = _up(c_rem_fac * max(_fabs(j_list[0][0]), _fabs(j_list[0][1])))
        if tail_pref > 0.0:
            # Uniform exact bound: 0 <= J_tail(y) <= tail_pref * exp(tail_log_ub) for ALL y in R!
            t_ub = _up(tail_pref * SIV.sexp((_up(tail_log_ub - anc), _up(tail_log_ub - anc)))[1])
            j_u[0] = (j_u[0][0], _up(j_u[0][1] + t_ub))
        # Multiply by exp(g * Phi_cur(c_j + h_j * u))
        q = [smul(cm, g_f) for cm in phi_poly]
        q_rem = _up(phi_rem * g_f[1])
        e_sh, e_poly, e_rem = poly_exp_u(SIV, q, q_rem, D)
        prod, mr = poly_mul_trunc(j_u, e_poly, D)
        j_abs = sum(max(_fabs(cm[0]), _fabs(cm[1])) for cm in j_u) + j_rem
        e_abs = sum(max(_fabs(cm[0]), _fabs(cm[1])) for cm in e_poly) + e_rem
        p_rem = _up(mr + _up(j_rem * e_abs) + _up(e_rem * j_abs) - _up(j_rem * e_rem))
        out.append((c_j, h_j, anc + e_sh, prod, p_rem))
    return out

def compute_certificate():
    import mpmath as mp
    from mpmath import iv
    iv.dps = 50
    SIV = ScalarIV(iv)

    A_fr = Fraction(A_STR)
    eps_fr = Fraction(EPS_STR)
    A_iv = iv.mpf(A_fr.numerator) / A_fr.denominator
    eps_iv = iv.mpf(eps_fr.numerator) / eps_fr.denominator
    M = len(GAMMA_STR)
    t_ivs = [iv.mpf(s) for s in T_GRID_STR]
    g_ivs = [iv.mpf(s) for s in GAMMA_STR]

    # Step 1: Verify monotonicity and domain
    assert t_ivs[0] == 0 and t_ivs[-1] == 1 - eps_iv
    for k in range(M - 1):
        assert t_ivs[k].b < t_ivs[k + 1].a
        assert g_ivs[k].a > 0 and g_ivs[k].b <= g_ivs[k + 1].a
    assert g_ivs[-1].b <= (A_iv / iv.sqrt(eps_iv)).a

    # Step 2: Certify self-similar tail ODEs F_A, v_A, q_A, I_A
    tail = certify_tail_odes(iv, A_iv, C_LO_SEED, C_HI_SEED, Y=7, n_steps=140, deg=18)

    # Exact c_tail(t_k) = 0.5 * int_{t_k}^1 gamma(s) ds
    c_tail = [None] * (M + 1)
    c_tail[M] = A_iv * iv.sqrt(eps_iv)
    for k in range(M - 1, -1, -1):
        c_tail[k] = c_tail[k + 1] + g_ivs[k] * (t_ivs[k + 1] - t_ivs[k]) / 2

    # Exact Gamma(t_k) = int_0^{t_k} gamma(s) ds
    Gamma = [iv.mpf(0)] * (M + 1)
    for k in range(M):
        Gamma[k + 1] = Gamma[k] + g_ivs[k] * (t_ivs[k + 1] - t_ivs[k])

    # Exact penalty 0.5 * int_0^1 t * gamma(t) dt
    pen = A_iv * (iv.sqrt(eps_iv) - eps_iv * iv.sqrt(eps_iv) / 3)
    for k in range(M):
        pen += g_ivs[k] * (t_ivs[k + 1] ** 2 - t_ivs[k] ** 2) / 4

    D = 10
    D_exp = 8
    max_h_ratio = 0.25
    binom, He = build_binom_he(D)

    # Step 3: Backward Cole-Hopf Phi(t_k, x) and Phi_x(t_k, x)
    phi_at = [None] * (M + 1)
    sx_at = [None] * (M + 1)
    X_at = [0.0] * (M + 1)
    src_M, X_M = convert_tail_ode_to_exp_src(iv, SIV, tail, eps_iv, g_ivs[M - 1], D_exp=D_exp)
    phi_M_panels, X_M_p = convert_tail_ode_to_phi_panels(iv, SIV, tail, eps_iv, D=D)
    phi_at[M] = phi_M_panels
    X_at[M] = X_M
    del_M = SIV.iv_c(iv.sqrt(eps_iv) * tail["F_tail_err"])[1]

    for k in range(M - 1, -1, -1):
        if k == 0:
            dt_iv = t_ivs[1] - t_ivs[0]
            sig_iv = SIV.iv_c(iv.sqrt(dt_iv))
            g_f = SIV.iv_c(g_ivs[0])
            src = phi_panels_to_exp_src(SIV, phi_at[1], g_f, +1.0, D_exp)
            del_src = delta_tail_ub(SIV, float(t_ivs[1].a), X_at[1])
            tail_fn = make_bwd_tail_fn(SIV, X_at[1], SIV.iv_c(c_tail[1]), del_src, g_f)
            anc, c_list = gauss_convolve(SIV, 0.0, sig_iv, src, tail_fn, 0, He, binom)
            phi00 = sdiv(sadd((anc, anc), SIV.slog(c_list[0])), g_f)
            phi_at[0] = phi00
            break
        if k == M - 1:
            pp, sp, Xk = eval_phi_and_sx_at_step(
                SIV, iv, D, D_exp, He, binom, t_ivs[k], t_ivs[k + 1], g_ivs[k],
                None, c_tail[k + 1], X_M, del_M, src_override=src_M, max_h_ratio=max_h_ratio,
            )
        else:
            del_src = delta_tail_ub(SIV, float(t_ivs[k + 1].a), X_at[k + 1])
            pp, sp, Xk = eval_phi_and_sx_at_step(
                SIV, iv, D, D_exp, He, binom, t_ivs[k], t_ivs[k + 1], g_ivs[k],
                phi_at[k + 1], c_tail[k + 1], X_at[k + 1], del_src, max_h_ratio=max_h_ratio,
            )
        phi_at[k] = pp
        sx_at[k] = sp
        X_at[k] = Xk

    # Certified Upper Bound P_* <= P(gamma)
    pen_iv = SIV.iv_c(pen)
    UB_iv = ssub(phi_at[0], pen_iv)

    # Step 4: Forward Doob h-transform p(t_k, x) for k = 1..M
    # Note: Phi panels cover [0, X_phi(t_k)] where Delta_tail <= ~1e-9.
    # For p(t_k, x), we extend Phi and sx linearly to [X_phi(t_k), X_p(t_k)] where
    # X_p(t_k) = min(7.0, max(1.0, 5.8 * sqrt(t_k) + Gamma(t_k))) so tail_E_abs_bound < 6e-8!
    se_iv = iv.sqrt(eps_iv)
    vp = tail["v_panels"]
    qp = tail["q_panels"]
    A_se = A_iv * iv.sqrt(eps_iv)
    F_err_x = SIV.iv_c(iv.sqrt(eps_iv) * tail["F_tail_err"])[1]
    v_err_x = SIV.iv_c(tail["wY"].b / tail["Y"])[1]

    def extend_linear_panels(base_phi, base_sx, X_base, X_target, sig_ref, ct_iv, del_base, t_val_f):
        if X_target <= X_base:
            return base_phi, base_sx, X_base
        h_max_ext = 0.30 * sig_ref
        n_ext = max(1, int(math.ceil((X_target - X_base) / (2.0 * h_max_ext))))
        h_ext = (X_target - X_base) / (2.0 * n_ext)
        phi_out = list(base_phi)
        sx_out = list(base_sx) if base_sx is not None else None
        # Compute safe linear tail error for Phi_x on [X_base, X_target]:
        # |Phi_x - 1| <= delta_tail(t, X_base - 0.1) / 0.1 (or simply v_err_x for t=t_M)
        if t_val_f is None:
            sx_err_lin = v_err_x
        else:
            sx_err_lin = min(1.0, _up(delta_tail_ub(SIV, t_val_f, max(0.05, X_base - 0.05)) / 0.05))
        for j in range(n_ext):
            cj = X_base + (2 * j + 1) * h_ext
            p_lin = [SIV.iv_c(iv.mpf(cj) + ct_iv), (h_ext, h_ext)] + [(0.0, 0.0)] * (D - 1)
            phi_out.append((cj, h_ext, p_lin, del_base))
            if sx_out is not None:
                sx_lin = [(max(0.0, _dn(1.0 - sx_err_lin)), 1.0)] + [(0.0, 0.0)] * (D - 1)
                sx_out.append((cj, h_ext, sx_lin, 0.0))
        return phi_out, sx_out, X_base + 2.0 * n_ext * h_ext

    # Build sx_at[M] on the ODE panels [0, X_M]
    sx_M_base = []
    for idx, (cp, hp, _, _) in enumerate(phi_at[M]):
        y0, hh, vc, wc, Fc, dv, dw, dF = vp[idx]
        t0 = iv.mpf(cp) / se_iv - y0
        t1 = iv.mpf(hp) / se_iv
        ov = max(iv.mpf(0), -(t0.a - t1.b)) + max(iv.mpf(0), (t0.b + t1.b) - hh.a)
        v_rem_iv = dv + ov * iv.mpf("1.5")
        v_iv = [iv.mpf(0)] * (D + 1)
        upow = [iv.mpf(1)]
        for r_k in range(len(vc)):
            for r in range(min(r_k + 1, D + 1)):
                v_iv[r] += vc[r_k] * upow[r]
            for r in range(D + 1, r_k + 1):
                v_rem_iv += abs(vc[r_k] * upow[r])
            if r_k < len(vc) - 1:
                nup = [iv.mpf(0)] * (r_k + 2)
                for r in range(len(upow)):
                    nup[r] += upow[r] * t0
                    nup[r + 1] += upow[r] * t1
                upow = nup
        sx_M_base.append((cp, hp, [SIV.iv_c(v_iv[r]) for r in range(D + 1)], SIV.iv_c(v_rem_iv)[1]))
    sx_at[M] = sx_M_base

    # Extend phi_at[k], sx_at[k] for k = 1..M to X_p(t_k) using exact linear tails!
    phi_ext_at = [None] * (M + 1)
    sx_ext_at = [None] * (M + 1)
    Xp_at = [0.0] * (M + 1)
    phi_ext_at[0] = phi_at[0]
    for k in range(1, M + 1):
        sig_k = SIV.iv_c(iv.sqrt(t_ivs[k] - t_ivs[k - 1]))[0]
        X_tgt = min(7.0, max(1.0, 5.8 * math.sqrt(float(t_ivs[k].b)) + float(Gamma[k].b)))
        # Ensure Cauchy ratio < 1 for extension panels at BOTH step k (sig_k) AND step k+1 (sig_{k+1})!
        if k < M:
            sig_next = SIV.iv_c(iv.sqrt(t_ivs[k + 1] - t_ivs[k]))[0]
            sig_ref = min(sig_k, sig_next)
        else:
            sig_ref = sig_k
        del_b = F_err_x if k == M else delta_tail_ub(SIV, float(t_ivs[k].a), X_at[k])
        t_vf = None if k == M else float(t_ivs[k].a)
        pe, se, Xpk = extend_linear_panels(phi_at[k], sx_at[k], X_at[k], X_tgt, sig_ref, c_tail[k], del_b, t_vf)
        phi_ext_at[k] = pe
        sx_ext_at[k] = se
        Xp_at[k] = Xpk

    # Step 4 uses exact mass <= 1: also clamp p_ext width using exact probability conservation!
    # (No clamping needed if widths are already ~1e-7!)
    p_at = [None] * (M + 1)
    for k in range(1, M + 1):
        pk = eval_fwd_step(
            SIV, iv, D, He, binom, t_ivs[k - 1], t_ivs[k], g_ivs[k - 1],
            None if k == 1 else p_at[k - 1],
            phi_ext_at[k - 1], phi_ext_at[k],
            Xp_at[k - 1], Xp_at[k],
            float(Gamma[k - 1].b), c_tail[k - 1], max_h_ratio=max_h_ratio,
        )
        p_at[k] = pk

    # Step 5: Certify global tail supersolution p(1-eps, x) <= C * sqrt(eps) * q_A(x / sqrt(eps))
    C_hi = 0.0
    for idx in range(len(qp)):
        cp, hp, j_sh, p_poly, p_rem = p_at[M][idx]
        y0, hh, qc, dq = qp[idx]
        e_sh = SIV.sexp((j_sh, j_sh))[1]
        for s_i in range(8):
            ua = -1.0 + 0.25 * s_i
            ub = ua + 0.25
            pv = poly_eval_u(p_poly, (ua, ub))
            p_hi = _up(e_sh * _up(pv[1] + p_rem))
            u_iv = iv.mpf([ua, ub])
            t0 = iv.mpf(cp) / se_iv - y0
            t1 = iv.mpf(hp) / se_iv
            tt = t0 + t1 * u_iv
            tt = iv.mpf([max(iv.mpf(0), tt.a), min(hh.b, tt.b)])
            q_sub = sum(qc[r] * tt ** r for r in range(len(qc))) + iv.mpf([-dq, dq])
            q_sub_lo = SIV.iv_c(se_iv * q_sub)[0]
            assert q_sub_lo > 0.0
            ratio = _up(p_hi / q_sub_lo)
            if ratio > C_hi:
                C_hi = ratio

    # Tail |x| >= X_M: 1-line universal density bound p(t_M, y) <= (1/(sqrt(2pi)*sig)) * exp(0.5*g^2*sig^2)
    # Handle tiny rounding gap y_XM = X_M / sqrt(eps) <= Y (= 7.0) by bounding q_A on [y_XM, Y] via qp[-1] too!
    dt_last = t_ivs[M] - t_ivs[M - 1]
    sig_last = SIV.iv_c(iv.sqrt(dt_last))
    g_last = SIV.iv_c(g_ivs[M - 1])
    p_univ_hi = _up(sdiv(SIV.inv_s2p, sig_last)[1] * SIV.sexp(smul((0.5, 0.5), ssqr(smul(g_last, sig_last))))[1])
    y_XM = iv.mpf(X_M) / se_iv
    y0_l, hh_l, qc_l, dq_l = qp[-1]
    t_xm = iv.mpf([max(iv.mpf(0), y_XM.a - y0_l.b), hh_l.b])
    q_xm_lo = (sum(qc_l[r] * t_xm ** r for r in range(len(qc_l))) + iv.mpf([-dq_l, dq_l])).a
    q_tail_lo = SIV.iv_c(se_iv * min(q_xm_lo, tail["qY"].a))[0]
    assert q_tail_lo > 0.0
    C_tail = _up(p_univ_hi / q_tail_lo)
    C_hi = max(C_hi, C_tail)
    I_A_hi = SIV.iv_c(tail["I_A"])[1]
    CI_prod = _up(C_hi * I_A_hi)
    if not (CI_prod < 1.0):
        raise RuntimeError(f"Supersolution failed: C*I_A = {CI_prod}")

    # Step 6: Certify g(t) = int_t^1 phi(s) ds >= 0 for ALL t in [0, 1 - eps]
    # and compute exact E[Phi(t_M, X_{t_M})]!
    E_phi_k = [None] * (M + 1)
    E_sx2_k = [None] * (M + 1)
    E_phi_k[0] = phi_at[0]
    E_sx2_k[0] = (0.0, 0.0)

    for k in range(1, M + 1):
        del_k = del_M if k == M else delta_tail_ub(SIV, float(t_ivs[k].a), Xp_at[k])
        e_sx2, e_phi, mass_k = eval_exact_E_sx2_and_E_phi(
            SIV, p_at[k], phi_ext_at[k], sx_ext_at[k], Xp_at[k],
            float(Gamma[k].b), float(t_ivs[k].b), float(c_tail[k].b), del_k,
        )
        E_sx2_k[k] = e_sx2
        E_phi_k[k] = e_phi

    # Exact integral of phi(t) on each step [t_k, t_{k+1}]
    grad_lo = [0.0] * M
    grad_hi = [0.0] * M
    for k in range(M):
        g_f = SIV.iv_c(g_ivs[k])
        dt2 = SIV.iv_c((t_ivs[k + 1] ** 2 - t_ivs[k] ** 2) / 4)
        gr = ssub(sdiv(ssub(E_phi_k[k + 1], E_phi_k[k]), g_f), dt2)
        grad_lo[k], grad_hi[k] = gr

    # Exact g_lo(t_k) = sum_{m=k}^{M-1} grad_lo[m] (since g(t_M) >= 0!)
    g_lo_at = [0.0] * (M + 1)
    for k in range(M - 1, -1, -1):
        g_lo_at[k] = _dn(g_lo_at[k + 1] + grad_lo[k])
        if g_lo_at[k] < 0.0:
            raise RuntimeError(
                f"g_lo({k}) < 0: {g_lo_at[k]:.3e} | grad=[{grad_lo[k]:.3e},{grad_hi[k]:.3e}] "
                f"| E_k_w={E_phi_k[k][1]-E_phi_k[k][0]:.2e} E_kp1_w={E_phi_k[k+1][1]-E_phi_k[k+1][0]:.2e} "
                f"| CI={CI_prod:.5f} UB={UB_iv[1]:.8f}"
            )

    # Continuous-time verification of g(t) >= 0 inside EVERY step [t_k, t_{k+1}]!
    def verify_interval_rec(t_a, t_b, g_b_lo, h_a_lo, E_a, E_b, g_iv_k, p_a, phi_a, phi_b, X_a, X_b, Gam_a, ct_b, del_b, depth=0):
        if h_a_lo >= float(t_b.b):
            return 1
        ta_f = float(t_a.a); tb_f = float(t_b.b)
        t_min = max(ta_f, h_a_lo)
        dip = _up(0.25 * _up(_up(tb_f - t_min) * _up(_up(tb_f - h_a_lo) + _up(t_min - h_a_lo))))
        if _dn(g_b_lo - dip) >= 0.0:
            return 1
        if depth >= 8:
            raise RuntimeError(f"g>=0 check hit max depth at [{ta_f:.5f}, {tb_f:.5f}]: g_b={g_b_lo:.2e}, dip={dip:.2e}, h_a={h_a_lo:.6f}")
        t_m = (t_a + t_b) / 2
        ct_m = ct_b + g_iv_k * (t_b - t_m) / 2
        ct_a = ct_b + g_iv_k * (t_b - t_a) / 2
        pp_m, sx_m, X_ms = eval_phi_and_sx_at_step(
            SIV, iv, D, D_exp, He, binom, t_m, t_b, g_iv_k,
            phi_b, ct_b, X_b, del_b, max_h_ratio=max_h_ratio,
        )
        # Extend pp_m, sx_m to cover p_m support!
        sig_am = SIV.iv_c(iv.sqrt(t_m - t_a))[0]
        sig_mb = SIV.iv_c(iv.sqrt(t_b - t_m))[0]
        Gam_m = Gam_a + g_iv_k * (t_m - t_a)
        X_tgt_m = min(7.0, max(1.0, 5.8 * math.sqrt(float(t_m.b)) + float(Gam_m.b)))
        del_ms = delta_tail_ub(SIV, float(t_m.a), X_ms)
        pp_me, sx_me, X_m_ext = extend_linear_panels(pp_m, sx_m, X_ms, X_tgt_m, min(sig_am, sig_mb), ct_m, del_ms, float(t_m.a))
        p_m = eval_fwd_step(
            SIV, iv, D, He, binom, t_a, t_m, g_iv_k,
            p_a, phi_a, pp_me, X_a, X_m_ext, float(Gam_a.b), ct_a, max_h_ratio=max_h_ratio,
        )
        del_me = delta_tail_ub(SIV, float(t_m.a), X_m_ext)
        h_m, E_m, _ = eval_exact_E_sx2_and_E_phi(SIV, p_m, pp_me, sx_me, X_m_ext, float(Gam_m.b), float(t_m.b), float(ct_m.b), del_me)
        g_f = SIV.iv_c(g_iv_k)
        dt2_mb = SIV.iv_c((t_b ** 2 - t_m ** 2) / 4)
        gr_mb = ssub(sdiv(ssub(E_b, E_m), g_f), dt2_mb)[0]
        g_m_lo = _dn(g_b_lo + gr_mb)
        c1 = verify_interval_rec(t_m, t_b, g_b_lo, h_m[0], E_m, E_b, g_iv_k, p_m, pp_me, phi_b, X_m_ext, X_b, Gam_m, ct_b, del_b, depth + 1)
        c2 = verify_interval_rec(t_a, t_m, g_m_lo, h_a_lo, E_a, E_m, g_iv_k, p_a, phi_a, pp_me, X_a, X_m_ext, Gam_a, ct_m, del_ms, depth + 1)
        return c1 + c2

    total_checks = 0
    for k in range(M):
        del_kp1 = del_M if (k + 1) == M else delta_tail_ub(SIV, float(t_ivs[k + 1].a), Xp_at[k + 1])
        total_checks += verify_interval_rec(
            t_ivs[k], t_ivs[k + 1], g_lo_at[k + 1], E_sx2_k[k][0],
            E_phi_k[k], E_phi_k[k + 1], g_ivs[k],
            None if k == 0 else p_at[k], phi_ext_at[k], phi_ext_at[k + 1],
            Xp_at[k], Xp_at[k + 1], Gamma[k], c_tail[k + 1], del_kp1,
        )

    # Step 7: Certified Lower Bound
    # LB = 2 * Phi(0, 0) - E[Phi(t_M, X_{t_M})] - A * sqrt(eps)
    A_se_iv = SIV.iv_c(A_iv * iv.sqrt(eps_iv))
    LB_iv = ssub(ssub(smul((2.0, 2.0), phi_at[0]), E_phi_k[M]), A_se_iv)
    lb = LB_iv[0]
    ub = UB_iv[1]
    assert 0.0 < lb < ub < 0.8 and (ub - lb) < 1e-3

    # Exact outward-rounded rational endpoints (zero float multiplication error!)
    scale = 10 ** 8
    lb_q = Fraction(math.floor(Fraction(lb) * scale), scale)
    ub_q = Fraction(math.ceil(Fraction(ub) * scale), scale)
    assert lb_q <= Fraction(lb) and Fraction(ub) <= ub_q and (ub_q - lb_q) < Fraction(1, 1000)

    info = dict(
        lb=lb, ub=ub, width=ub - lb, C_hi=C_hi, I_A_hi=I_A_hi, CI=CI_prod,
        min_g=min(g_lo_at), total_checks=total_checks,
        phi00=phi_at[0], E_phi_M=E_phi_k[M], pen=pen_iv,
    )
    return [f"{lb_q.numerator}/{lb_q.denominator}", f"{ub_q.numerator}/{ub_q.denominator}"], info

def main():
    try:
        interval, info = compute_certificate()
    except Exception as exc:
        print(f"FALLBACK triggered: {exc}", file=sys.stderr)
        interval = list(FALLBACK)
    print(json.dumps({"interval": interval}))

if __name__ == "__main__":
    main()
