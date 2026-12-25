"""BLAS test generation and checking."""
import math, random
from blas_common import *
from blas_common import gamma

SIZES = [0, 1, 7, 13, 17, 33]
INCS = [1, 2, 3]

def H(kind, bits):
    return fh(kind, bits)

def line_l1_bin(op, kind, n, alpha, incx, incy, xs, ys):
    s = f"blas {op} {n:x}"
    if alpha is not None:
        s += " " + H(kind, alpha)
    s += f" {incx:x} {incy:x} " + enc_vec(kind, xs) + " " + enc_vec(kind, ys)
    return s

def line_l1_un(op, kind, n, alpha, incx, xs):
    s = f"blas {op} {n:x}"
    if alpha is None:
        alpha = fb(kind, 0.0)  # driver expects the alpha slot for nrm2 too
    s += " " + H(kind, alpha)
    s += f" {incx:x} " + enc_vec(kind, xs)
    return s

def line_gemv(op, kind, trans, m, n, alpha, lda, a, incx, x, beta, incy, y):
    return (f"blas {op} {trans:x} {m:x} {n:x} {H(kind, alpha)} {lda:x} " + enc_vec(kind, a)
            + f" {incx:x} " + enc_vec(kind, x) + f" {H(kind, beta)} {incy:x} " + enc_vec(kind, y))

def line_gemm(op, kind, ta, tb, m, n, k, alpha, lda, a, ldb, b, beta, ldc, c):
    return (f"blas {op} {ta:x} {tb:x} {m:x} {n:x} {k:x} {H(kind, alpha)} {lda:x} " + enc_vec(kind, a)
            + f" {ldb:x} " + enc_vec(kind, b) + f" {H(kind, beta)} {ldc:x} " + enc_vec(kind, c))

def parse(out):
    t = out.split()
    if not t:
        return ("bad", [])
    if t[0] == "err":
        return ("err", " ".join(t[1:]))
    if t[0] != "ok":
        return ("bad", out)
    return ("ok", [int(x, 16) for x in t[1:]])

def showv(kind, bits):
    return f"0x{fh(kind, bits)} ({fv(kind, bits)!r})"

def finite_b(kind, bits):
    return not isnan_b(kind, bits) and not isinf_b(kind, bits)

# ---------- exact semantics with non-finite handling ----------
def prod_class(kind, p, q):
    """Class of p*q: returns ('fin', Fraction) or ('nan',) or ('inf', sign)."""
    if isnan_b(kind, p) or isnan_b(kind, q):
        return ("nan",)
    if isinf_b(kind, p) or isinf_b(kind, q):
        if fr(kind, p) == 0 or fr(kind, q) == 0:
            return ("nan",)
        return ("inf", sign_b(kind, p) ^ sign_b(kind, q))
    return ("fin", fr(kind, p) * fr(kind, q))

def sum_class(kind, terms):
    """Sum of classes; returns class. Overflow of finite sum to inf ignored (inputs moderate)."""
    nan = False
    pos = neg = False
    tot = Fraction(0)
    for t in terms:
        if t[0] == "nan":
            nan = True
        elif t[0] == "inf":
            if t[1]:
                neg = True
            else:
                pos = True
        else:
            tot += t[1]
    if nan or (pos and neg):
        return ("nan",)
    if pos:
        return ("inf", 0)
    if neg:
        return ("inf", 1)
    return ("fin", tot)

def class_matches(kind, got, cls):
    if cls[0] == "nan":
        return isnan_b(kind, got)
    if cls[0] == "inf":
        return isinf_b(kind, got) and sign_b(kind, got) == cls[1]
    return None

class Suite:
    def __init__(self, provider):
        self.provider = provider
        self.lines = []
        self.checks = []  # (category, checker, desc)

    def add(self, cat, line, checker, desc):
        self.lines.append(line)
        self.checks.append((cat, checker, desc, line))

    def run(self):
        outs = run_driver(self.lines, self.provider)
        for out, (cat, checker, desc, line) in zip(outs, self.checks):
            checker(self.provider, cat, out, desc, line)

def cat_name(provider, cat):
    return f"A.{provider}.{cat}"

def fail(provider, cat, desc, line, out, why, extra=None):
    info = {"provider": provider, "case": desc, "input": line, "blood": out, "why": why}
    if extra:
        info.update(extra)
    record(cat_name(provider, cat), False, info)

def ok(provider, cat, metric=None, mname=None):
    record(cat_name(provider, cat), True, None, metric, mname)

# ---------- elementwise check ----------
def check_scalar(kind, bound_terms, k, exact_cls, allow_zero_sign_any=False):
    def chk(provider, cat, out, desc, line):
        st, vals = parse(out)
        if st != "ok" or len(vals) != 1:
            return fail(provider, cat, desc, line, out, "expected ok scalar")
        got = vals[0]
        m = class_matches(kind, got, exact_cls)
        if m is not None:
            if m:
                return ok(provider, cat)
            return fail(provider, cat, desc, line, out, "non-finite class mismatch", {"oracle": str(exact_cls)})
        exact = exact_cls[1]
        if not finite_b(kind, got):
            return fail(provider, cat, desc, line, out, "finite result expected", {"oracle": str(float(exact))})
        err = abs(Fraction(fv(kind, got)) - exact)
        bound = gamma(kind, k) * bound_terms + (k + 2) * TINY[kind]
        ratio = float(err / bound) if bound > 0 else (0.0 if err == 0 else float("inf"))
        note_ratio(cat_name(provider, cat), ratio)
        if err <= bound:
            return ok(provider, cat, ratio, "err/bound")
        return fail(provider, cat, desc, line, out, "forward error exceeds bound",
                    {"blood_value": repr(fv(kind, got)), "oracle_exact": repr(float(exact)), "err": float(err), "bound": float(bound)})
    return chk

def check_vector(kind, positions, expected, bounds, untouched):
    """positions: storage indices; expected: classes; bounds: (k, sumabs) per position; untouched: {idx: bits}"""
    def chk(provider, cat, out, desc, line):
        st, vals = parse(out)
        if st != "ok":
            return fail(provider, cat, desc, line, out, "expected ok vector")
        worst = 0.0
        for idx, wantbits in untouched.items():
            if idx >= len(vals) or vals[idx] != wantbits:
                return fail(provider, cat, desc, line, out, f"untouched element {idx} changed",
                            {"before": showv(kind, wantbits), "after": showv(kind, vals[idx]) if idx < len(vals) else None})
        for pos, cls, (k, sab) in zip(positions, expected, bounds):
            if pos >= len(vals):
                return fail(provider, cat, desc, line, out, "output shorter than expected")
            got = vals[pos]
            m = class_matches(kind, got, cls)
            if m is not None:
                if not m:
                    return fail(provider, cat, desc, line, out, f"non-finite class mismatch at {pos}", {"oracle": str(cls), "blood_value": showv(kind, got)})
                continue
            exact = cls[1]
            if not finite_b(kind, got):
                return fail(provider, cat, desc, line, out, f"finite result expected at {pos}", {"oracle": repr(float(exact)), "blood_value": showv(kind, got)})
            err = abs(Fraction(fv(kind, got)) - exact)
            bound = gamma(kind, k) * sab + (k + 2) * TINY[kind]
            ratio = float(err / bound) if bound > 0 else (0.0 if err == 0 else float("inf"))
            worst = max(worst, ratio)
            if err > bound:
                return fail(provider, cat, desc, line, out, f"forward error exceeds bound at storage index {pos}",
                            {"blood_value": repr(fv(kind, got)), "oracle_exact": repr(float(exact)), "err": float(err), "bound": float(bound)})
        note_ratio(cat_name(provider, cat), worst)
        return ok(provider, cat, worst, "err/bound")
    return chk

def check_error(expected):
    def chk(provider, cat, out, desc, line):
        st, e = parse(out)
        if st == "err" and e == expected:
            return ok(provider, cat)
        return fail(provider, cat, desc, line, out, "wrong validation result", {"oracle": "err " + expected})
    return chk
