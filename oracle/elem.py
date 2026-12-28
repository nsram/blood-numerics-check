"""std.f32 / std.f64 elementary functions: special values and ULP spot checks against mpmath."""
import math, random
from common import *
from common import _round_fraction_bits

F32_SPECIAL = {
    "+0": 0x00000000, "-0": 0x80000000, "1": b32(1.0), "-1": b32(-1.0),
    "minsub": 0x00000001, "maxsub": 0x007FFFFF, "-minsub": 0x80000001,
    "minnorm": 0x00800000, "max": 0x7F7FFFFF, "-max": 0xFF7FFFFF,
    "+inf": 0x7F800000, "-inf": 0xFF800000, "nan": 0x7FC00000, "-nan": 0xFFC00001,
    "1e30": b32(1e30), "-1e30": b32(-1e30), "1e-30": b32(1e-30), "2": b32(2.0), "0.5": b32(0.5),
}
F64_SPECIAL = {
    "+0": 0, "-0": 0x8000000000000000, "1": b64(1.0), "-1": b64(-1.0),
    "minsub": 1, "maxsub": 0x000FFFFFFFFFFFFF, "-minsub": 0x8000000000000001,
    "minnorm": 0x0010000000000000, "max": 0x7FEFFFFFFFFFFFFF, "-max": 0xFFEFFFFFFFFFFFFF,
    "+inf": 0x7FF0000000000000, "-inf": 0xFFF0000000000000, "nan": 0x7FF8000000000000, "-nan": 0xFFF8000000000001,
    "1e200": b64(1e200), "-1e200": b64(-1e200), "1e-200": b64(1e-200), "2": b64(2.0), "0.5": b64(0.5),
}

class Fmt:
    def __init__(s, kind):
        s.kind = kind
        s.single = kind == "f32"
        s.p = 24 if s.single else 53
        s.emin = -126 if s.single else -1022
        s.emax = 127 if s.single else 1023
        s.ebits = 8 if s.single else 11
        s.signbit = 0x80000000 if s.single else 0x8000000000000000
        s.inf = 0x7F800000 if s.single else 0x7FF0000000000000
        s.nan = 0x7FC00000 if s.single else 0x7FF8000000000000
        s.special = F32_SPECIAL if s.single else F64_SPECIAL
    def val(s, bits):
        return f32(bits) if s.single else f64(bits)
    def bits(s, x):
        return b32(x) if s.single else b64(x)
    def hx(s, bits):
        return format(bits, "08x" if s.single else "016x")
    def rnd(s, x):
        return round_mpf_bits(x, s.p, s.emin, s.emax, s.ebits)
    def ulp(s, a, b):
        return ulp32(a, b) if s.single else ulp64(a, b)
    def isnan(s, bits):
        return (bits & ~s.signbit) > s.inf
    def isinf(s, bits):
        return (bits & ~s.signbit) == s.inf
    def iszero(s, bits):
        return (bits & ~s.signbit) == 0
    def neg(s, bits):
        return bool(bits & s.signbit)
    def finite(s, bits):
        return (bits & ~s.signbit) < s.inf
    def mp(s, bits):
        return mpf(s.val(bits))
    def exact(s, bits):
        return Fraction(s.val(bits))

def show(F, bits):
    v = F.val(bits)
    return f"0x{F.hx(bits)} ({v!r})"

def classify_expected(F, x):
    """Return expected bits descriptor: ('nan',) ('bits', b)"""

# ---------- exact oracle functions on mpmath ----------
def o_atan(x): return mp.atan(x)
def o_asin(x): return mp.asin(x)
def o_acos(x): return mp.acos(x)
def o_exp(x): return mp.exp(x)
def o_hypot(x, y): return mp.sqrt(x * x + y * y)
def o_atan2(y, x): return mp.atan2(y, x)

PI = mp.pi

def expected_unary(F, op, a):
    """Expected result bits for unary op; signed zeros handled."""
    v = F.val(a)
    if F.isnan(a):
        return ("nan",)
    if op == "atan":
        if F.isinf(a):
            r = F.rnd(PI / 2)
            return ("bits", r | (F.signbit if F.neg(a) else 0))
        if F.iszero(a):
            return ("bits", a)
        return ("bits", F.rnd(mp.atan(F.mp(a))))
    if op == "asin":
        if F.iszero(a):
            return ("bits", a)
        if abs(v) > 1:
            return ("nan",)
        return ("bits", F.rnd(mp.asin(F.mp(a))))
    if op == "acos":
        if F.isinf(a) or abs(v) > 1:
            return ("nan",)
        return ("bits", F.rnd(mp.acos(F.mp(a))))
    if op == "exp":
        if F.isinf(a):
            return ("bits", 0 if F.neg(a) else F.inf)
        if F.iszero(a):
            return ("bits", F.bits(1.0))
        return ("bits", F.rnd(mp.exp(F.mp(a))))
    raise ValueError(op)

def expected_atan2(F, y, x):
    yv, xv = F.val(y), F.val(x)
    if F.isnan(y) or F.isnan(x):
        return ("nan",)
    sy = F.signbit if F.neg(y) else 0
    if F.iszero(x):
        if F.iszero(y):
            if not F.neg(x):
                return ("bits", y)  # +-0
            return ("bits", F.rnd(PI) | sy)
        if not F.neg(x):
            return ("bits", F.rnd(PI / 2) | sy)
        return ("bits", F.rnd(PI / 2) | sy)
    if F.iszero(y):
        if xv > 0:
            return ("bits", y)
        return ("bits", F.rnd(PI) | sy)
    yi, xi = F.isinf(y), F.isinf(x)
    if yi and xi:
        if xv > 0:
            return ("bits", F.rnd(PI / 4) | sy)
        return ("bits", F.rnd(3 * PI / 4) | sy)
    if yi:
        return ("bits", F.rnd(PI / 2) | sy)
    if xi:
        if xv > 0:
            return ("bits", 0 | sy)
        return ("bits", F.rnd(PI) | sy)
    return ("bits", F.rnd(mp.atan2(F.mp(y), F.mp(x))))

def expected_hypot(F, x, y):
    if F.isinf(x) or F.isinf(y):
        return ("bits", F.inf)
    if F.isnan(x) or F.isnan(y):
        return ("nan",)
    if F.iszero(x) and F.iszero(y):
        return ("bits", 0)
    return ("bits", F.rnd(mp.sqrt(F.mp(x) ** 2 + F.mp(y) ** 2)))

def expected_fma(F, a, b, c):
    if F.isnan(a) or F.isnan(b) or F.isnan(c):
        return ("nan",)
    ai, bi, ci = F.isinf(a), F.isinf(b), F.isinf(c)
    if (ai and F.iszero(b)) or (bi and F.iszero(a)):
        return ("nan",)
    if ai or bi:
        s = F.neg(a) ^ F.neg(b)
        if ci and (F.neg(c) != s):
            return ("nan",)
        return ("bits", F.inf | (F.signbit if s else 0))
    if ci:
        return ("bits", c)
    ex = F.exact(a) * F.exact(b) + F.exact(c)
    if ex == 0:
        # sign of zero: negative only if both products/addends are negative zero (round to nearest)
        ps = (F.neg(a) ^ F.neg(b))
        if F.exact(a) * F.exact(b) == 0 and F.exact(c) == 0:
            negz = ps and F.neg(c)
        else:
            negz = False  # exact cancellation gives +0 in round-to-nearest
        return ("bits", F.signbit if negz else 0)
    return ("bits", _round_fraction_bits(ex, F.p, F.emin, F.emax, F.ebits))

def expected_rem_euclid(F, x, r):
    """Blood 0.0.26 rule: rem = x - r * trunc(x / r); if rem < 0 then rem + |r|.
    If that shift rounds up to a finite |r|, the result wraps to +0.0, which keeps
    0 <= result < |r| for finite r. Exact."""
    if F.isnan(x) or F.isnan(r) or F.isinf(x) or F.iszero(r):
        return ("nan",)
    if F.isinf(r):
        # x % +-inf == x; for x < 0 the Euclidean adjustment adds +inf, giving +inf
        # (matches Rust f32::rem_euclid / f64::rem_euclid).
        if F.neg(x) and not F.iszero(x):
            return ("bits", F.inf)
        return ("bits", x)
    fx, fr = F.exact(x), F.exact(r)
    q = fx / fr
    t = int(q)  # trunc toward zero
    rem = fx - fr * t
    shifted = rem < 0
    if shifted:
        rem += abs(fr)
    if rem == 0:
        return ("bits", F.signbit if F.neg(x) else 0)
    bits = _round_fraction_bits(rem, F.p, F.emin, F.emax, F.ebits)
    # Blood 0.0.26 wraps to +0.0 when the shift rounds up to a finite |r|.
    if shifted and F.finite(r) and bits == (r & ~F.signbit):
        return ("bits", 0)
    return ("bits", bits)

def check_result(F, exp, got):
    if exp[0] == "nan":
        return F.isnan(got), None
    e = exp[1]
    if F.isnan(e):
        return F.isnan(got), None
    if F.isnan(got):
        return False, None
    if e == got:
        return True, 0
    # signed zero difference
    u = F.ulp(e, got)
    return False, u

def rand_bits(F, rng, lo_exp, hi_exp):
    e = rng.randint(lo_exp, hi_exp)
    m = rng.random() * 2 - 1
    if m == 0:
        m = 0.5
    x = math.ldexp(m, e)
    b = F.bits(x)
    if not F.finite(b):
        b = F.bits(math.copysign(1.0, x))
    return b

def run():
    rng = random.Random(SEED)
    for kind in ("f32", "f64"):
        F = Fmt(kind)
        lines, meta = [], []
        sp = list(F.special.items())
        # unary specials
        for op in ("atan", "asin", "acos", "exp"):
            for name, a in sp:
                lines.append(f"{kind} {op} {F.hx(a)}")
                meta.append((op, (a,), f"special {name}", expected_unary(F, op, a)))
        # binary specials
        for op in ("atan2", "hypot", "rem_euclid"):
            for n1, a in sp:
                for n2, b in sp:
                    lines.append(f"{kind} {op} {F.hx(a)} {F.hx(b)}")
                    exp = {"atan2": expected_atan2, "hypot": expected_hypot, "rem_euclid": expected_rem_euclid}[op](F, a, b)
                    meta.append((op, (a, b), f"special {n1},{n2}", exp))
        for n1, a in sp:
            for n2, b in sp[::3]:
                for n3, c in sp[::4]:
                    lines.append(f"{kind} fma {F.hx(a)} {F.hx(b)} {F.hx(c)}")
                    meta.append(("fma", (a, b, c), f"special {n1},{n2},{n3}", expected_fma(F, a, b, c)))
        # random vectors
        N = 3000
        ranges = {
            "atan": [(-30, 30)], "asin": None, "acos": None, "exp": None,
        }
        big = 120 if F.single else 1000
        for op in ("atan", "asin", "acos", "exp"):
            for i in range(N):
                if op in ("asin", "acos"):
                    a = F.bits(rng.uniform(-1, 1))
                elif op == "exp":
                    lim = 100 if F.single else 700
                    a = F.bits(rng.uniform(-lim, lim))
                else:
                    a = rand_bits(F, rng, -big // 4, big // 4)
                lines.append(f"{kind} {op} {F.hx(a)}")
                meta.append((op, (a,), "random", expected_unary(F, op, a)))
        for op in ("atan2", "hypot"):
            for i in range(N):
                a = rand_bits(F, rng, -big // 3, big // 3)
                b = rand_bits(F, rng, -big // 3, big // 3)
                if op == "hypot" and i % 5 == 0:
                    sc = 30 if F.single else 200
                    a = F.bits(F.val(a) * 10.0 ** (sc if i % 10 == 0 else -sc))
                    b = F.bits(F.val(b) * 10.0 ** (sc if i % 10 == 0 else -sc))
                lines.append(f"{kind} {op} {F.hx(a)} {F.hx(b)}")
                exp = expected_atan2(F, a, b) if op == "atan2" else expected_hypot(F, a, b)
                meta.append((op, (a, b), "random", exp))
        for i in range(N):
            a = rand_bits(F, rng, -big // 4, big // 4)
            b = rand_bits(F, rng, -big // 4, big // 4)
            lines.append(f"{kind} rem_euclid {F.hx(a)} {F.hx(b)}")
            meta.append(("rem_euclid", (a, b), "random", expected_rem_euclid(F, a, b)))
        for i in range(N):
            a = rand_bits(F, rng, -big // 4, big // 4)
            b = rand_bits(F, rng, -big // 4, big // 4)
            c = rand_bits(F, rng, -big // 4, big // 4)
            if i % 7 == 0:  # cancellation: c near -a*b
                c = F.bits(-F.val(a) * F.val(b))
            lines.append(f"{kind} fma {F.hx(a)} {F.hx(b)} {F.hx(c)}")
            meta.append(("fma", (a, b, c), "random", expected_fma(F, a, b, c)))
        # hard cases near domain edges for asin/acos
        for op in ("asin", "acos"):
            for d in range(1, 40):
                for sgn in (1, -1):
                    one = F.bits(1.0)
                    a = one - d if sgn > 0 else (F.bits(-1.0) + d)
                    lines.append(f"{kind} {op} {F.hx(a)}")
                    meta.append((op, (a,), "near +-1", expected_unary(F, op, a)))
        outs = run_driver(lines)
        for line, out, (op, args, tag, exp) in zip(lines, outs, meta):
            t = out.split()
            cat = f"C.{kind}.{op}" + (".special" if tag.startswith("special") else "")
            if len(t) != 2 or t[0] != "ok":
                record(cat, False, {"input": line, "blood": out, "oracle": str(exp)})
                continue
            got = int(t[1], 16)
            ok, u = check_result(F, exp, got)
            if exp[0] == "bits" and not ok and u is not None and op != "fma":
                # allow nothing: correctly rounded reference; record ulp
                pass
            if op == "fma" and not ok and u is not None:
                pass
            info = None
            if not ok:
                expshow = "NaN" if exp[0] == "nan" else show(F, exp[1])
                info = {"input": line, "args": [show(F, a) for a in args], "tag": tag,
                        "blood": show(F, got), "oracle": expshow, "ulp": u}
            record(cat, ok, info, metric=(u if u is not None else (0 if ok else None)), metric_name="ulp")
            if ok and exp[0] == "bits":
                pass
