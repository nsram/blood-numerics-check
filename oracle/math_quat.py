"""Quat, Ray/Aabb and closest_seg_seg checks."""
from math_common import *
from math_mats import norm3, cross, dot, mat_from_cols_bits

def qbits(line_out):
    toks, raw = parse_bits(line_out)
    return toks

def qmul_mp(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return [aw*bx + ax*bw + ay*bz - az*by,
            aw*by - ax*bz + ay*bw + az*bx,
            aw*bz + ax*by - ay*bx + az*bw,
            aw*bw - ax*bx - ay*by - az*bz]

def axis_q(axis, ang):
    h = ang / 2
    s = mpmath.sin(h)
    v = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}[axis]
    return [v[0]*s, v[1]*s, v[2]*s, mpmath.cos(h)]

def qrot(q, v):
    x, y, z, w = q
    n = mpmath.sqrt(x*x + y*y + z*z + w*w)
    x, y, z, w = x/n, y/n, z/n, w/n
    # v' = v + 2w (u x v) + 2 u x (u x v)
    u = [x, y, z]
    t = [2 * c for c in cross(u, v)]
    t2 = cross(u, t)
    return [v[i] + w * t[i] + t2[i] for i in range(3)]

def qnorm(q):
    return mpmath.sqrt(sum(c*c for c in q))

def quat_angle_err(g, e):
    """Angle between rotations represented by unit quaternions g and e (radians), sign independent."""
    gn = qnorm(g); en = qnorm(e)
    if gn == 0 or en == 0:
        return mpmath.inf
    d = abs(sum(a*b for a, b in zip(g, e))) / (gn * en)
    d = min(mpf(1), d)
    return 2 * mpmath.acos(d)

def parse_q(toks):
    return [mpv(f32(int(t, 16))) for t in toks[:4]]

def rand_unit_q(rng):
    q = [rng.gauss(0, 1) for _ in range(4)]
    n = math.sqrt(sum(c*c for c in q))
    return [r32(c / n) for c in q]

def run_quats(rng):
    lines, meta = [], []
    def add(cat, line, kind, payload):
        lines.append(line); meta.append((cat, kind, payload, line))
    orders = ["Zyx", "Zxy", "Yxz", "Yzx", "Xyz", "Xzy"]
    for oi, order in enumerate(orders):
        for i in range(12):
            a, b, c = (r32(rng.uniform(-3.0, 3.0)) for _ in range(3))
            add(f"B.quat.from_euler.{order}", f"math qeuler {oi:x} {hb(a)} {hb(b)} {hb(c)}", "euler", (order, a, b, c))
    for i in range(30):
        ax = [rand_f32(rng, -2, 2) for _ in range(3)]
        if ax == [0.0, 0.0, 0.0]:
            ax[0] = 1.0
        ang = r32(rng.uniform(-6, 6))
        add("B.quat.from_axis_angle", "math qaxis " + bits_of_list(ax) + " " + hb(ang), "axis", (ax, ang))
    # rotation arc
    arcs = []
    for i in range(20):
        arcs.append(("normal", [rand_f32(rng) for _ in range(3)], [rand_f32(rng) for _ in range(3)]))
    for v in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.3, -0.5, 0.8], [-2.0, 1.0, 0.5]):
        arcs.append(("0deg", v, list(v)))
        arcs.append(("180deg", v, [-x for x in v]))
    for v in ([1.0, 0.0, 0.0], [0.2, 0.9, -0.3]):
        for eps in (1e-3, 1e-5, 1e-7):
            w = [-v[0] + eps * 0.7, -v[1] - eps * 0.3, -v[2] + eps * 0.1]
            arcs.append((f"near180 eps={eps}", v, [r32(x) for x in w]))
    arcs.append(("zero from", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]))
    for label, a, b in arcs:
        add("B.quat.from_rotation_arc", "math qarc " + bits_of_list(a + b), "arc", (label, a, b))
    # slerp / nlerp
    pairs = []
    for i in range(15):
        pairs.append(("standard", rand_unit_q(rng), rand_unit_q(rng)))
    for i in range(8):
        a = rand_unit_q(rng)
        pairs.append(("antipodal", a, [r32(-x) for x in a] if i % 2 == 0 else [-x for x in rand_unit_q(rng)]))
    for i in range(8):
        a = rand_unit_q(rng)
        b = [r32(x + rng.uniform(-1e-3, 1e-3)) for x in a]
        pairs.append(("near_parallel", a, b))
        b2 = [r32(-(x + rng.uniform(-1e-3, 1e-3))) for x in a]
        pairs.append(("near_parallel_antipodal", a, b2))
    for label, a, b in pairs:
        for t in (0.0, 0.25, 0.5, 0.9, 1.0):
            add("B.quat.slerp", "math qslerp " + bits_of_list(a + b) + " " + hb(t), "slerp", (label, a, b, t))
            add("B.quat.nlerp", "math qnlerp " + bits_of_list(a + b) + " " + hb(t), "nlerp", (label, a, b, t))
    for i in range(30):
        q = rand_unit_q(rng)
        if i % 5 == 0:
            q = [r32(x * 3.7) for x in q]  # non-unit
        v = [rand_f32(rng, -2, 2) for _ in range(3)]
        add("B.quat.mul_vec3", "math qmulv " + bits_of_list(q + v), "mulv", (q, v))
        add("B.quat.to_mat3", "math qmat3 " + bits_of_list(q), "mat3", q)
        add("B.quat.to_mat4", "math qmat4 " + bits_of_list(q), "mat4", q)
    outs = run_driver(lines)
    for out, (cat, kind, payload, line) in zip(outs, meta):
        check_quat(cat, kind, payload, line, out)

ANG_TOL = 8 * 2 ** -23  # about 8 f32 eps in radians

def check_quat(cat, kind, payload, line, out):
    toks, raw = parse_bits(out)
    if toks is None:
        return record(cat, False, {"input": line, "blood": out, "why": "no ok"})
    if kind in ("euler", "axis", "slerp", "nlerp"):
        g = parse_q(toks)
        if kind == "euler":
            order, a, b, c = payload
            qs = [axis_q(order[i].lower(), mpv(x)) for i, x in enumerate((a, b, c))]
            e = qmul_mp(qmul_mp(qs[0], qs[1]), qs[2])
        elif kind == "axis":
            ax, ang = payload
            v = [mpv(x) for x in ax]
            n = norm3(v)
            h = mpv(ang) / 2
            e = [v[i] / n * mpmath.sin(h) for i in range(3)] + [mpmath.cos(h)]
        else:
            label, a, b, t = payload
            qa = [mpv(x) for x in a]; qb = [mpv(x) for x in b]
            qa = [x / qnorm(qa) for x in qa]; qb = [x / qnorm(qb) for x in qb]
            d = sum(x*y for x, y in zip(qa, qb))
            if d < 0:
                qb = [-x for x in qb]; d = -d
            tt = mpv(t)
            if kind == "nlerp" or d > 0.9995:
                e = [qa[i] + (qb[i] - qa[i]) * tt for i in range(4)]
            else:
                th = mpmath.acos(min(mpf(1), d))
                wa = mpmath.sin((1 - tt) * th) / mpmath.sin(th)
                wb = mpmath.sin(tt * th) / mpmath.sin(th)
                e = [qa[i] * wa + qb[i] * wb for i in range(4)]
        err = quat_angle_err(g, e)
        un = abs(qnorm(g) - 1)
        # component ulp
        worst = 0
        gs = g
        en = qnorm(e)
        ee = [x / en for x in e]
        if sum(x*y for x, y in zip(gs, ee)) < 0:
            ee = [-x for x in ee]
        for i in range(4):
            u, _ = ulp_of(int(toks[i], 16), ee[i])
            if u is None:
                worst = None; break
            worst = max(worst, u)
        okk = err <= ANG_TOL and un <= 4 * 2 ** -23
        return record(cat, okk, None if okk else {"input": line, "case": payload[0] if kind in ("slerp", "nlerp") else kind, "payload": str(payload), "blood": [float(x) for x in g], "oracle": [mpmath.nstr(x, 10) for x in ee], "angle_err_rad": mpmath.nstr(err, 5), "unit_err": mpmath.nstr(un, 4)}, float(err), "rotation angle error (rad)")
    if kind == "arc":
        label, a, b = payload
        g = parse_q(toks)
        va = [mpv(x) for x in a]; vb = [mpv(x) for x in b]
        if norm3(va) == 0 or norm3(vb) == 0:
            okk = all(abs(x - y) < 1e-7 for x, y in zip(g, [0, 0, 0, 1]))
            return record(cat, okk, None if okk else {"input": line, "case": label, "blood": [float(x) for x in g], "oracle": "identity"})
        ua = [x / norm3(va) for x in va]; ub = [x / norm3(vb) for x in vb]
        r = qrot(g, ua)
        # direction error
        rn = norm3(r)
        derr = norm3([r[i] / rn - ub[i] for i in range(3)])
        # shortest: rotation angle should equal angle between ua and ub
        d = max(mpf(-1), min(mpf(1), dot(ua, ub)))
        want = mpmath.acos(d)
        gn = qnorm(g)
        got_ang = 2 * mpmath.acos(min(mpf(1), abs(g[3]) / gn))
        aerr = abs(got_ang - want)
        un = abs(gn - 1)
        okk = derr <= 4 * ANG_TOL and aerr <= 4 * ANG_TOL and un <= 4 * 2 ** -23
        return record(cat, okk, None if okk else {"input": line, "case": label, "from": a, "to": b, "blood_quat": [float(x) for x in g], "mapped_dir_err": mpmath.nstr(derr, 5), "angle_err_rad": mpmath.nstr(aerr, 5), "unit_err": mpmath.nstr(un, 4)}, float(max(derr, aerr)), "max direction/angle error")
    if kind == "mulv":
        q, v = payload
        g = [mpv(to_f(t)) for t in toks[:3]]
        e = qrot([mpv(x) for x in q], [mpv(x) for x in v])
        scale = max(norm3(e), mpf(2) ** -100)
        err = norm3([g[i] - e[i] for i in range(3)]) / scale
        worst = 0
        for i in range(3):
            u, _ = ulp_of(int(toks[i], 16), e[i])
            if u is not None:
                worst = max(worst, u)
        okk = err <= 16 * 2 ** -24
        return record(cat, okk, None if okk else {"input": line, "q": q, "v": v, "blood": [float(x) for x in g], "oracle": [mpmath.nstr(x, 10) for x in e], "rel_err": mpmath.nstr(err, 5)}, worst, "ulp")
    if kind in ("mat3", "mat4"):
        q = payload
        n = 3 if kind == "mat3" else 4
        G = mat_from_cols_bits(toks, n)
        qq = [mpv(x) for x in q]
        ex = [[mpf(0)] * n for _ in range(n)]
        for c in range(3):
            basis = [mpf(1) if i == c else mpf(0) for i in range(3)]
            col = qrot(qq, basis)
            for r in range(3):
                ex[r][c] = col[r]
        if n == 4:
            ex[3][3] = mpf(1)
        worst = 0
        worst_abs = mpf(0)
        for r in range(n):
            for c in range(n):
                u, _ = ulp_of(b32(G[r][c]), ex[r][c])
                if u is not None:
                    worst = max(worst, u)
                worst_abs = max(worst_abs, abs(mpv(G[r][c]) - ex[r][c]))
        okk = worst_abs <= 8 * 2 ** -24
        return record(cat, okk, None if okk else {"input": line, "q": q, "blood": G, "oracle": [[mpmath.nstr(x, 9) for x in row] for row in ex], "max_abs_err": mpmath.nstr(worst_abs, 5)}, worst, "ulp")
