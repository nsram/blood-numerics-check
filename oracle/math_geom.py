"""Ray/Aabb and closest_seg_seg checks with exact Fraction geometry."""
from math_common import *
from common import _round_fraction_bits
from math_mats import norm3

def Fq(x):
    return Fraction(x)

def exact_ray_aabb(o, d, bmin, bmax):
    """Exact slab test. Returns ('none',) or ('hit', Fraction t_entry)."""
    if any(bmin[i] > bmax[i] for i in range(3)) or any(math.isnan(x) for x in list(bmin) + list(bmax)):
        return ("none",)
    if any(not math.isfinite(x) for x in list(o) + list(d) + list(bmin) + list(bmax)):
        return ("none",)
    tmin = Fraction(0)
    tmax = None
    for i in range(3):
        oi, di = Fq(o[i]), Fq(d[i])
        lo, hi = Fq(bmin[i]), Fq(bmax[i])
        if lo > hi:
            return ("none",)
        if di == 0:
            if not (lo <= oi <= hi):
                return ("none",)
            continue
        t0 = (lo - oi) / di
        t1 = (hi - oi) / di
        a, b = (t1, t0) if di < 0 else (t0, t1)
        if a > tmin:
            tmin = a
        if tmax is None or b < tmax:
            tmax = b
        if tmin > tmax:
            return ("none",)
    return ("hit", tmin)

def run_rays():
    PZ, NZ = 0.0, -0.0
    b0 = ([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
    cases = [
        ("hit front", [0.0, 0.0, 5.0], [0.0, 0.0, -1.0], b0),
        ("miss", [0.0, 5.0, 5.0], [0.0, 0.0, -1.0], b0),
        ("origin inside", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], b0),
        ("origin on face", [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], b0),
        ("origin on face inward", [0.0, 0.0, 1.0], [0.0, 0.0, -1.0], b0),
        ("away", [0.0, 0.0, 5.0], [0.0, 0.0, 1.0], b0),
        ("parallel +0 +0 outside x", [5.0, 0.0, 5.0], [PZ, PZ, -1.0], b0),
        ("parallel -0 -0 outside x", [5.0, 0.0, 5.0], [NZ, NZ, -1.0], b0),
        ("parallel +0 -0 inside slab", [0.0, 0.0, 5.0], [PZ, NZ, -1.0], b0),
        ("parallel -0 +0 inside slab", [0.5, -0.5, 5.0], [NZ, PZ, -1.0], b0),
        ("parallel on face x=+1 +0", [1.0, 0.0, 5.0], [PZ, 0.0, -1.0], b0),
        ("parallel on face x=+1 -0", [1.0, 0.0, 5.0], [NZ, -0.0, -1.0], b0),
        ("parallel outside x=+1 +0", [1.0000001, 0.0, 5.0], [PZ, PZ, -1.0], b0),
        ("all parallel +0 inside", [0.0, 0.0, 0.0], [PZ, PZ, PZ], b0),
        ("all parallel -0 outside", [3.0, 0.0, 0.0], [NZ, NZ, NZ], b0),
        ("grazing edge", [-5.0, 1.0, 1.0], [1.0, 0.0, PZ], b0),
        ("diagonal hit", [-3.0, -3.0, -3.0], [1.0, 1.0, 1.0], b0),
        ("empty box", [0.0, 0.0, 5.0], [0.0, 0.0, -1.0], ([1.0, -1.0, -1.0], [-1.0, 1.0, 1.0])),
        ("empty default", [0.0, 0.0, 5.0], [0.0, 0.0, -1.0], ([math.inf] * 3, [-math.inf] * 3)),
        ("flat box hit", [0.0, 0.0, 5.0], [0.0, PZ, -1.0], ([-1.0, 0.0, -1.0], [1.0, 0.0, 1.0])),
        ("behind", [0.0, 0.0, -5.0], [0.0, 0.0, -1.0], b0),
        ("negative dir zeros miss", [2.0, 2.0, 2.0], [NZ, NZ, NZ], b0),
    ]
    rng = random.Random(5)
    for i in range(300):
        o = [r32(rng.uniform(-4, 4)) for _ in range(3)]
        d = [r32(rng.uniform(-1, 1)) for _ in range(3)]
        for k in range(3):
            if rng.random() < 0.15:
                d[k] = rng.choice([0.0, -0.0])
        c = [r32(rng.uniform(-2, 2)) for _ in range(3)]
        e = [r32(abs(rng.uniform(0, 2))) for _ in range(3)]
        cases.append(("random", o, d, ([r32(c[k] - e[k]) for k in range(3)], [r32(c[k] + e[k]) for k in range(3)])))
    lines = []
    for label, o, d, (bmin, bmax) in cases:
        lines.append("math rayaabb " + bits_of_list(o + d + bmin + bmax))
    outs = run_driver(lines)
    for out, (label, o, d, (bmin, bmax)), line in zip(outs, cases, lines):
        toks = out.split()
        cat = "B.ray.intersect_aabb" + ("" if label == "random" else ".edge")
        if len(toks) < 2 or toks[0] != "ok":
            record(cat, False, {"case": label, "input": line, "blood": out})
            continue
        exp = exact_ray_aabb(o, d, bmin, bmax)
        desc = {"case": label, "origin": o, "dir": d, "bmin": bmin, "bmax": bmax, "input": line, "blood": " ".join(toks[1:])}
        if exp[0] == "none":
            okk = toks[1] == "none"
            record(cat, okk, None if okk else {**desc, "oracle": "none"}, None if okk else None, "ulp")
            continue
        if toks[1] == "none":
            record(cat, False, {**desc, "oracle": f"hit t={float(exp[1])!r}"})
            continue
        got = int(toks[1], 16)
        t = exp[1]
        want = _round_fraction_bits(t, 24, -126, 127, 8)
        u = ulp32(got, want)
        # documented: positive t_min rounding to 0 returns smallest subnormal
        if t > 0 and want == 0 and got == 1:
            u = 0
        okk = u is not None and u <= 1
        record(cat, okk, None if okk else {**desc, "oracle": f"0x{want:08x} ({float(t)!r})", "ulp": u}, u, "ulp")

def dist2(p, q):
    return sum((Fq(p[i]) - Fq(q[i])) ** 2 for i in range(3))

def exact_seg_dist2(a0, a1, b0, b1):
    """Exact minimum squared distance between segments via candidate enumeration on rationals."""
    A0 = [Fq(x) for x in a0]; A1 = [Fq(x) for x in a1]
    B0 = [Fq(x) for x in b0]; B1 = [Fq(x) for x in b1]
    d1 = [A1[i] - A0[i] for i in range(3)]
    d2 = [B1[i] - B0[i] for i in range(3)]
    def dotf(x, y): return sum(x[i] * y[i] for i in range(3))
    def clamp(x): return max(Fraction(0), min(Fraction(1), x))
    def pt_seg(p, s0, d):
        dd = dotf(d, d)
        if dd == 0:
            return Fraction(0)
        return clamp(dotf([p[i] - s0[i] for i in range(3)], d) / dd)
    def evalp(s0, d, t): return [s0[i] + d[i] * t for i in range(3)]
    def dsq(p, q): return sum((p[i] - q[i]) ** 2 for i in range(3))
    cands = []
    a = dotf(d1, d1); e = dotf(d2, d2)
    r = [A0[i] - B0[i] for i in range(3)]
    if a != 0 and e != 0:
        b = dotf(d1, d2); c = dotf(d1, r); f = dotf(d2, r)
        den = a * e - b * b
        if den != 0:
            s = clamp((b * f - c * e) / den)
            t = (b * s + f) / e
            if t < 0:
                t = Fraction(0); s = clamp(-c / a)
            elif t > 1:
                t = Fraction(1); s = clamp((b - c) / a)
            cands.append((s, t))
    # endpoints
    for s in (Fraction(0), Fraction(1)):
        p = evalp(A0, d1, s)
        cands.append((s, pt_seg(p, B0, d2)))
    for t in (Fraction(0), Fraction(1)):
        q = evalp(B0, d2, t)
        cands.append((pt_seg(q, A0, d1), t))
    best = None
    for s, t in cands:
        dd = dsq(evalp(A0, d1, s), evalp(B0, d2, t))
        if best is None or dd < best:
            best = dd
    return best

def run_segs(rng):
    cases = [
        ("skew", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, -1.0, 1.0], [0.5, 1.0, 1.0]),
        ("intersect", [0.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0], [2.0, 0.0, 0.0]),
        ("parallel", [0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 1.0, 0.0]),
        ("parallel offset", [0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 1.0, 0.0], [5.0, 1.0, 0.0]),
        ("collinear overlap", [0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]),
        ("collinear disjoint", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]),
        ("collinear contained", [0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]),
        ("degenerate a point", [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]),
        ("degenerate b point", [0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.0]),
        ("both degenerate", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
        ("degenerate point beyond end", [3.0, 1.0, 0.0], [3.0, 1.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]),
        ("T touch", [0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]),
        ("endpoint to endpoint", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]),
    ]
    for i in range(300):
        pts = [[r32(rng.uniform(-3, 3)) for _ in range(3)] for _ in range(4)]
        cases.append(("random", *pts))
    for i in range(40):
        a0 = [r32(rng.uniform(-3, 3)) for _ in range(3)]
        d = [r32(rng.uniform(-1, 1)) for _ in range(3)]
        a1 = [r32(a0[k] + d[k]) for k in range(3)]
        b0 = [r32(rng.uniform(-3, 3)) for _ in range(3)]
        b1 = [r32(b0[k] + d[k] * rng.uniform(0.5, 1.5)) for k in range(3)]
        cases.append(("near_parallel", a0, a1, b0, b1))
    lines = ["math segseg " + bits_of_list([x for p in c[1:] for x in p]) for c in cases]
    outs = run_driver(lines)
    for out, c, line in zip(outs, cases, lines):
        label, a0, a1, b0, b1 = c
        cat = "B.closest_seg_seg" + ("" if label in ("random", "near_parallel") else ".edge")
        if label == "near_parallel":
            cat = "B.closest_seg_seg.near_parallel"
        toks = out.split()
        if len(toks) != 9 or toks[0] != "ok":
            record(cat, False, {"case": label, "input": line, "blood": out})
            continue
        vals = [f32(int(t, 16)) for t in toks[1:]]
        pa, pb, s, t = vals[0:3], vals[3:6], vals[6], vals[7]
        best = exact_seg_dist2(a0, a1, b0, b1)
        info = {"case": label, "a0": a0, "a1": a1, "b0": b0, "b1": b1, "input": line,
                "blood_point_a": pa, "blood_point_b": pb, "blood_s": s, "blood_t": t,
                "oracle_min_distance": float(mpmath.sqrt(mpf(best.numerator) / mpf(best.denominator)))}
        if not all(math.isfinite(v) for v in vals):
            record(cat, False, {**info, "why": "non-finite output"})
            continue
        problems = []
        if not (-1e-6 <= s <= 1 + 1e-6 and -1e-6 <= t <= 1 + 1e-6):
            problems.append("s or t outside [0,1]")
        # points consistent with parameters
        for (p0, p1, u, p) in ((a0, a1, s, pa), (b0, b1, t, pb)):
            for k in range(3):
                ex = Fq(p0[k]) + (Fq(p1[k]) - Fq(p0[k])) * Fq(u)
                tol = Fraction(4, 2 ** 23) * (abs(Fq(p0[k])) + abs(Fq(p1[k])) + abs(ex)) + Fraction(1, 2 ** 140)
                if abs(Fq(p[k]) - ex) > tol:
                    problems.append(f"point inconsistent with parameter on axis {k}")
                    break
        got2 = dist2(pa, pb)
        scale = sum(abs(Fq(x)) for x in a0 + a1 + b0 + b1) + 1
        slack = Fraction(16, 2 ** 23) * scale
        gap = mpmath.sqrt(mpf(got2.numerator) / mpf(got2.denominator)) - mpmath.sqrt(mpf(best.numerator) / mpf(best.denominator))
        if mpf(got2.numerator) / mpf(got2.denominator) > (mpmath.sqrt(mpf(best.numerator) / mpf(best.denominator)) + mpf(slack.numerator) / mpf(slack.denominator)) ** 2:
            problems.append("distance exceeds exact minimum beyond f32 tolerance")
        rel = float(gap / mpf(scale.numerator) * 2 ** 23)
        if problems:
            record(cat, False, {**info, "why": "; ".join(problems), "blood_distance": math.sqrt(float(got2))}, float(gap), "distance excess")
        else:
            record(cat, True, None, float(gap), "distance excess")
