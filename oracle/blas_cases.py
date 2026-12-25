"""Case generators for the BLAS oracle."""
import math, random
from blas_suite import *
from blas_suite import Suite, check_scalar, check_vector, check_error

def alphas(kind):
    return [fb(kind, v) for v in (0.0, 1.0, -1.0, 0.5, -2.25)]

def build_level1(S, rng):
    for kind in "sd":
        sfx = kind
        for n in SIZES:
            for incx in INCS:
                for incy in INCS:
                    for ai, alpha in enumerate(alphas(kind)):
                        xv = [randval(kind, rng) for _ in range(n)]
                        yv = [randval(kind, rng) for _ in range(n)]
                        # ---- dot
                        if ai == 0:
                            xs = vec_storage(kind, xv, incx)
                            ys = vec_storage(kind, yv, incy)
                            line = line_l1_bin(sfx + "dot", kind, n, None, incx, incy, xs, ys)
                            terms = [prod_class(kind, a, b) for a, b in zip(xv, yv)]
                            cls = sum_class(kind, terms) if n else ("fin", Fraction(0))
                            sab = sum((abs(fr(kind, a) * fr(kind, b)) for a, b in zip(xv, yv)), Fraction(0))
                            S.add("xblat1.dot", line, check_scalar(kind, sab, max(n, 1), cls),
                                  f"{sfx}dot n={n} incx={incx} incy={incy}")
                        # ---- axpy
                        xs = vec_storage(kind, xv, incx)
                        ys = vec_storage(kind, yv, incy)
                        line = line_l1_bin(sfx + "axpy", kind, n, alpha, incx, incy, xs, ys)
                        pos, exp, bnd = [], [], []
                        for i in range(n):
                            pos.append(i * incy)
                            if fr(kind, alpha) == 0:
                                exp.append(("nan",) if isnan_b(kind, yv[i]) else (("inf", sign_b(kind, yv[i])) if isinf_b(kind, yv[i]) else ("fin", fr(kind, yv[i]))))
                                bnd.append((1, abs(fr(kind, yv[i]) or 0)))
                            else:
                                exp.append(sum_class(kind, [prod_class(kind, alpha, xv[i]), prod_class(kind, fb(kind, 1.0), yv[i])]))
                                bnd.append((3, abs((fr(kind, alpha) or 0) * (fr(kind, xv[i]) or 0)) + abs(fr(kind, yv[i]) or 0)))
                        untouched = {j: ys[j] for j in range(len(ys)) if j not in set(pos)}
                        S.add("xblat1.axpy", line, check_vector(kind, pos, exp, bnd, untouched),
                              f"{sfx}axpy n={n} alpha={fv(kind, alpha)} incx={incx} incy={incy}")
                    # ---- scal
                    for alpha in alphas(kind):
                        xv = [randval(kind, rng) for _ in range(n)]
                        xs = vec_storage(kind, xv, incx)
                        line = line_l1_un(sfx + "scal", kind, n, alpha, incx, xs)
                        pos, exp, bnd = [], [], []
                        for i in range(n):
                            pos.append(i * incx)
                            if fr(kind, alpha) == 1:
                                exp.append(("nan",) if isnan_b(kind, xv[i]) else (("inf", sign_b(kind, xv[i])) if isinf_b(kind, xv[i]) else ("fin", fr(kind, xv[i]))))
                            else:
                                exp.append(prod_class(kind, alpha, xv[i]))
                            bnd.append((1, abs((fr(kind, alpha) or 0) * (fr(kind, xv[i]) or 0))))
                        untouched = {j: xs[j] for j in range(len(xs)) if j not in set(pos)}
                        S.add("xblat1.scal", line, check_vector(kind, pos, exp, bnd, untouched),
                              f"{sfx}scal n={n} alpha={fv(kind, alpha)} incx={incx}")
                    # ---- nrm2 ordinary
                    xv = [randval(kind, rng) for _ in range(n)]
                    xs = vec_storage(kind, xv, incx)
                    line = line_l1_un(sfx + "nrm2", kind, n, None, incx, xs)
                    S.add("xblat1.nrm2", line, check_nrm2(kind, xv), f"{sfx}nrm2 n={n} incx={incx}")

def nrm2_expected(kind, xv):
    if any(isnan_b(kind, v) for v in xv):
        return ("nan",), None
    if any(isinf_b(kind, v) for v in xv):
        return ("+inf",), None
    ss = sum((fr(kind, v) ** 2 for v in xv), Fraction(0))
    return ("fin", mpmath.sqrt(mpf(ss.numerator) / mpf(ss.denominator)) if ss else mpf(0)), ss

def check_nrm2(kind, xv, tol_ulp=2):
    def chk(provider, cat, out, desc, line):
        st, vals = parse(out)
        if st != "ok" or len(vals) != 1:
            return fail(provider, cat, desc, line, out, "expected ok scalar")
        got = vals[0]
        cls, ss = nrm2_expected(kind, xv)
        if cls[0] == "nan":
            if isnan_b(kind, got):
                return ok(provider, cat)
            return fail(provider, cat, desc, line, out, "expected NaN", {"blood_value": showv(kind, got)})
        if cls[0] == "+inf":
            if isinf_b(kind, got) and not sign_b(kind, got):
                return ok(provider, cat)
            return fail(provider, cat, desc, line, out, "expected +Inf", {"blood_value": showv(kind, got)})
        want = rnd32(cls[1]) if kind == "s" else rnd64(cls[1])
        u = ulp32(got, want) if kind == "s" else ulp64(got, want)
        if u is None:
            return fail(provider, cat, desc, line, out, "non-finite result for finite norm", {"blood_value": showv(kind, got), "oracle": showv(kind, want)})
        if u <= tol_ulp:
            return ok(provider, cat, u, "ulp")
        return fail(provider, cat, desc, line, out, f"norm differs by {u} ulp from correctly rounded oracle",
                    {"blood_value": showv(kind, got), "oracle": showv(kind, want), "ulp": u})
    return chk

def build_nrm2_scaling(S, rng):
    for kind in "sd":
        big = 30 if kind == "s" else 200
        cases = []
        for n in (1, 3, 7, 17):
            base = [rng.uniform(-1, 1) for _ in range(n)]
            for scale in (10.0 ** big, 10.0 ** -big, 10.0 ** (big + 8 if kind == "s" else big + 100), 10.0 ** -(big + 8 if kind == "s" else big + 100)):
                cases.append((f"scaled {scale:g} n={n}", [fb(kind, b * scale) for b in base]))
            cases.append((f"max-magnitude n={n}", [fb(kind, math.copysign(fv(kind, 0x7F7FFFFF if kind == 's' else 0x7FEFFFFFFFFFFFFF), b)) for b in base]))
            sub = 0x00000001 if kind == "s" else 1
            cases.append((f"subnormal n={n}", [sub + rng.randint(0, 1000) | (0x80000000 if kind == "s" and rng.random() < 0.5 else 0) for _ in range(n)]))
            cases.append((f"mixed huge/tiny n={n}", [fb(kind, 10.0 ** big)] + [fb(kind, 10.0 ** -big)] * (n - 1)))
        cases.append(("all zeros", [PZ[kind]] * 5))
        cases.append(("negative zeros", [NZ[kind]] * 5))
        cases.append(("with +Inf", [fb(kind, 1.0), INF[kind], fb(kind, 2.0)]))
        cases.append(("with -Inf", [NINF[kind], fb(kind, 2.0)]))
        cases.append(("Inf and NaN", [INF[kind], NAN[kind]]))
        cases.append(("NaN and Inf", [NAN[kind], NINF[kind]]))
        cases.append(("with NaN", [fb(kind, 1.0), NAN[kind]]))
        cases.append(("empty n=0", []))
        # overflow boundary: norm close to MAX
        mx = fv(kind, 0x7F7FFFFF if kind == "s" else 0x7FEFFFFFFFFFFFFF)
        cases.append(("near overflow boundary equal elements", [fb(kind, mx / math.sqrt(2) * (1 + 1e-7 if kind == "s" else 1 + 1e-16))] * 2))
        cases.append(("near overflow boundary below", [fb(kind, mx / math.sqrt(2) * 0.999)] * 2))
        for inc in (1, 2):
            for desc, xv in cases:
                xs = vec_storage(kind, xv, inc)
                line = line_l1_un(kind + "nrm2", kind, len(xv), None, inc, xs)
                S.add("nrm2.scaling", line, check_nrm2(kind, xv), f"{kind}nrm2 {desc} inc={inc} x={[showv(kind, v) for v in xv]}")

def build_level23(S, rng):
    for kind in "sd":
        for m in SIZES:
            for n in SIZES:
                if (m * n) > 600:
                    continue
                for trans in (0, 1):
                    for incx in (1, 2):
                        for incy in (1, 3):
                            for alpha, beta in ((1.0, 0.0), (1.0, 1.0), (-1.0, 0.5), (0.0, 1.0), (0.7, -1.0), (0.0, 0.0)):
                                pad = rng.choice([0, 2])
                                lda = max(1, n) + pad
                                A = [[randval(kind, rng) for _ in range(n)] for _ in range(m)]
                                a = mat_storage(kind, m, n, lda, lambda i, j: A[i][j])
                                lx, ly = (n, m) if trans == 0 else (m, n)
                                xv = [randval(kind, rng) for _ in range(lx)]
                                yv = [randval(kind, rng) for _ in range(ly)]
                                x = vec_storage(kind, xv, incx)
                                y = vec_storage(kind, yv, incy)
                                al, be = fb(kind, alpha), fb(kind, beta)
                                line = line_gemv(kind + "gemv", kind, trans, m, n, al, lda, a, incx, x, be, incy, y)
                                pos, exp, bnd = [], [], []
                                for i in range(ly):
                                    terms = []
                                    sab = Fraction(0)
                                    kk = 0
                                    if beta == 0.0:
                                        terms.append(("fin", Fraction(0)))
                                    else:
                                        terms.append(prod_class(kind, be, yv[i]))
                                        sab += abs((fr(kind, be) or 0) * (fr(kind, yv[i]) or 0))
                                    if alpha != 0.0:
                                        for p in range(lx):
                                            ai = A[i][p] if trans == 0 else A[p][i]
                                            terms.append(scaled_prod(kind, al, ai, xv[p]))
                                            sab += abs((fr(kind, al) or 0) * (fr(kind, ai) or 0) * (fr(kind, xv[p]) or 0))
                                        kk = lx
                                    cls = sum_class(kind, terms)
                                    pos.append(i * incy)
                                    exp.append(cls)
                                    bnd.append((kk + 3, sab))
                                untouched = {j: y[j] for j in range(len(y)) if j not in set(pos)}
                                S.add("xblat2.gemv", line, check_vector(kind, pos, exp, bnd, untouched),
                                      f"{kind}gemv trans={trans} m={m} n={n} alpha={alpha} beta={beta} lda={lda} incx={incx} incy={incy}")

def fb_prod(kind, p, q):
    """bits of correctly rounded product p*q (used only to carry class through prod_class when finite)."""
    if not finite_b(kind, p) or not finite_b(kind, q):
        # produce a representative nonfinite bits
        c = prod_class(kind, p, q)
        if c[0] == "nan":
            return NAN[kind]
        return NINF[kind] if c[1] else INF[kind]
    pr = fr(kind, p) * fr(kind, q)
    # exact product is representable in double width; rounding to working precision would lose exactness,
    # so return bits only for classification. Use exact via a wrapper: store product? Simpler: caller uses prod2.
    return None

def prod2(kind, p, q):
    return prod_class(kind, p, q)


def scaled_prod(kind, al, p, q):
    """Class of al*p*q computed exactly (no intermediate rounding in the oracle)."""
    c = prod_class(kind, p, q)
    if c[0] != "fin":
        if c[0] == "nan":
            return ("nan",) if not fr_zero(kind, al) or isnan_b(kind, al) else ("nan",)
        # inf * alpha
        if isnan_b(kind, al):
            return ("nan",)
        if fr(kind, al) == 0:
            return ("nan",)
        return ("inf", c[1] ^ sign_b(kind, al))
    if isnan_b(kind, al):
        return ("nan",)
    if isinf_b(kind, al):
        if c[1] == 0:
            return ("nan",)
        sg = c[1] if c[1] > 0 else -1
        return ("inf", sign_b(kind, al) ^ (0 if sg > 0 else 1))
    return ("fin", fr(kind, al) * c[1])

def fr_zero(kind, bits):
    return finite_b(kind, bits) and fr(kind, bits) == 0
