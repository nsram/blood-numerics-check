"""Mat3/Mat4 checks."""
from math_common import *

def rand_mat(rng, n, lo=-2, hi=2):
    return [[rand_f32(rng, lo, hi) for _ in range(n)] for _ in range(n)]

def line_mat(op, M):
    return f"math {op} " + bits_of_list(cols_of_mat(M))

def rotation_mp(rng):
    ax = [mpf(rng.uniform(-1, 1)) for _ in range(3)]
    nn = mpmath.sqrt(sum(a * a for a in ax))
    ax = [a / nn for a in ax]
    th = mpf(rng.uniform(-3, 3))
    x, y, z = ax
    c, s, C = mpmath.cos(th), mpmath.sin(th), 1 - mpmath.cos(th)
    return [[c + x*x*C, x*y*C - z*s, x*z*C + y*s],
            [y*x*C + z*s, c + y*y*C, y*z*C - x*s],
            [z*x*C - y*s, z*y*C + x*s, c + z*z*C]]

def run_mats(rng):
    lines, meta = [], []
    def add(cat, line, kind, payload):
        lines.append(line); meta.append((cat, kind, payload, line))
    for n in (3, 4):
        tag = f"m{n}"
        mats = []
        for i in range(40):
            mats.append(("well", rand_mat(rng, n)))
        for i in range(15):
            # ill-conditioned: rows nearly dependent
            M = rand_mat(rng, n)
            eps = 2.0 ** -(rng.randint(8, 20))
            M[n - 1] = [r32(M[0][j] + eps * M[1][j]) for j in range(n)]
            mats.append(("ill", M))
        for i in range(8):
            M = rand_mat(rng, n)
            M[n - 1] = list(M[0])  # exactly singular (duplicate rows)
            mats.append(("singular_dup", M))
        for i in range(4):
            M = rand_mat(rng, n)
            M[1] = [0.0] * n
            mats.append(("singular_zero_row", M))
        # scaled extremes
        for sc in (2.0 ** -40, 2.0 ** 40, 2.0 ** -60, 2.0 ** 60):
            M = [[r32(v * sc) for v in row] for row in rand_mat(rng, n)]
            mats.append((f"scaled_2^{int(math.log2(sc))}", M))
        for label, M in mats:
            add(f"B.mat{n}.determinant", line_mat(f"{tag}det", M), "det", (label, M))
            add(f"B.mat{n}.inverse", line_mat(f"{tag}inv", M), "inv", (label, M))
            add(f"B.mat{n}.transpose", line_mat(f"{tag}transpose", M), "transpose", (label, M))
        for i in range(40):
            A = rand_mat(rng, n); B = rand_mat(rng, n)
            add(f"B.mat{n}.mul", f"math {tag}mul " + bits_of_list(cols_of_mat(A)) + " " + bits_of_list(cols_of_mat(B)), "mul", (A, B))
    # view and projection matrices
    views = []
    for i in range(20):
        eye = [rand_f32(rng, 0, 3) for _ in range(3)]
        center = [rand_f32(rng, 0, 3) for _ in range(3)]
        if eye == center:
            center[0] = r32(center[0] + 1)
        up = rng.choice([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [rand_f32(rng) , rand_f32(rng), rand_f32(rng)]])
        views.append((eye, center, up))
    for eye, center, up in views:
        add("B.mat4.look_at_rh", "math look_at " + bits_of_list(eye + center + up), "look", (eye, center, up))
    projs = []
    for i in range(15):
        fovy = rng.uniform(0.3, 2.2); aspect = rng.uniform(0.5, 2.5)
        zn = rng.uniform(0.05, 2.0); zf = zn * rng.uniform(2, 1000)
        projs.append(tuple(r32(v) for v in (fovy, aspect, zn, zf)))
    for p in projs:
        add("B.mat4.perspective_rh_zo", "math persp_zo " + bits_of_list(p), "pzo", p)
        add("B.mat4.perspective_rh_no", "math persp_no " + bits_of_list(p), "pno", p)
        add("B.mat4.perspective_infinite_reverse_rh", "math persp_inf " + bits_of_list(p[:3]), "pinf", p[:3])
    orthos = []
    for i in range(15):
        l = rng.uniform(-10, 0); r = rng.uniform(0.1, 10); b = rng.uniform(-10, 0); t = rng.uniform(0.1, 10)
        zn = rng.uniform(-5, 5); zf = zn + rng.uniform(0.5, 100)
        orthos.append(tuple(r32(v) for v in (l, r, b, t, zn, zf)))
    for p in orthos:
        add("B.mat4.orthographic_rh_zo", "math ortho_zo " + bits_of_list(p), "ozo", p)
        add("B.mat4.orthographic_rh_no", "math ortho_no " + bits_of_list(p), "ono", p)
    outs = run_driver(lines)
    for out, (cat, kind, payload, line) in zip(outs, meta):
        check_mat(cat, kind, payload, line, out)

def max_ulp_matrix(toks, exact_rows):
    worst = 0
    n = len(exact_rows)
    got = mat_from_cols_bits(toks, n)
    bad = None
    for r in range(n):
        for c in range(n):
            u, want = ulp_of(b32(got[r][c]), exact_rows[r][c])
            if u is None:
                return None, got
            if u > worst:
                worst = u; bad = (r, c)
    return worst, got

def check_mat(cat, kind, payload, line, out):
    toks, raw = parse_bits(out)
    if toks is None:
        return record(cat, False, {"input": line, "blood": out, "why": "no ok"})
    n = 3 if ".mat3" in cat else 4
    if kind == "det":
        label, M = payload
        got = to_f(toks[0])
        d = det_mp(M)
        u, want = ulp_of(int(toks[0], 16), d)
        # determinant of f32 matrices can be ill-conditioned; also accept small relative error scaled by sum of |products|
        scale = det_scale(M)
        err = abs(mpv(got) - d) if math.isfinite(got) else mpmath.inf
        rel = err / scale if scale > 0 else err
        tol = mpf(16) * mpf(2) ** -24 * (6 if n == 3 else 24)
        DETSTATS.append((cat, label, u, float(rel / (mpf(2) ** -24))))
        if u == 0 or rel <= tol:
            return record(cat, True, None, u, "ulp")
        return record(cat, False, {"input": line, "case": label, "matrix_rows": M, "blood": repr(got), "blood_bits": toks[0], "oracle": mpmath.nstr(d, 12), "ulp": u, "err_over_terms_in_f32_eps": mpmath.nstr(rel / mpf(2) ** -24, 5)})
    if kind == "inv":
        label, M = payload
        d = det_mp(M)
        exact_sing = exact_singular(M)
        if toks[0] == "none":
            if exact_sing:
                return record(cat, True)
            # inverse may overflow f32
            I = inv_mp(M)
            if I is not None and max(abs(I[i, j]) for i in range(n) for j in range(n)) > mpf(2) ** 127:
                return record(cat, True)
            return record(cat, False, {"input": line, "case": label, "matrix_rows": M, "blood": "none", "oracle": "invertible, inverse fits f32", "det": mpmath.nstr(d, 10)})
        G = mat_from_cols_bits(toks, n)
        if exact_sing:
            return record(cat, False, {"input": line, "case": label, "matrix_rows": M, "blood": G, "oracle": "none (exactly singular)"})
        Gm = mpmath.matrix([[mpv(x) for x in row] for row in G])
        Mm = mpmath.matrix([[mpv(x) for x in row] for row in M])
        R = Mm * Gm - mpmath.eye(n)
        res = max(abs(R[i, j]) for i in range(n) for j in range(n))
        I = inv_mp(M)
        # forward error relative to inverse magnitude
        ferr = max(abs(Gm[i, j] - I[i, j]) for i in range(n) for j in range(n)) / max(max(abs(I[i, j]) for i in range(n) for j in range(n)), mpf(2) ** -100)
        cond = mpmath.norm(Mm) * mpmath.norm(I)
        tol = mpf(64 * n) * mpf(2) ** -24 * cond
        record_metric = float(ferr)
        if ferr <= tol or res <= mpf(64 * n) * mpf(2) ** -24 * cond:
            return record(cat, True, None, float(res), "||M*inv-I||max")
        return record(cat, False, {"input": line, "case": label, "matrix_rows": M, "blood_inverse": G, "residual_max": mpmath.nstr(res, 6), "rel_forward_err": mpmath.nstr(ferr, 6), "cond": mpmath.nstr(cond, 6), "tol": mpmath.nstr(tol, 6)})
    if kind == "transpose":
        label, M = payload
        G = mat_from_cols_bits(toks, n)
        good = all(b32(G[r][c]) == b32(M[c][r]) for r in range(n) for c in range(n))
        return record(cat, good, None if good else {"input": line, "blood": G, "oracle": "exact transpose"})
    if kind == "mul":
        A, B = payload
        ex = [[sum((mpv(A[r][k]) * mpv(B[k][c]) for k in range(n)), mpf(0)) for c in range(n)] for r in range(n)]
        u, G = max_ulp_matrix(toks, ex)
        # allow a few ulp due to accumulation; compare also relative to sum of abs products
        if u is not None and u <= 2:
            return record(cat, True, None, u, "ulp")
        worst_rel = mpf(0)
        for r in range(n):
            for c in range(n):
                sab = sum((abs(mpv(A[r][k]) * mpv(B[k][c])) for k in range(n)), mpf(0))
                e = abs(mpv(G[r][c]) - ex[r][c])
                if sab > 0:
                    worst_rel = max(worst_rel, e / sab)
        if worst_rel <= mpf(n + 1) * mpf(2) ** -24:
            return record(cat, True, None, u, "ulp")
        return record(cat, False, {"input": line, "A": A, "B": B, "blood": G, "oracle": [[mpmath.nstr(x, 10) for x in row] for row in ex], "ulp": u})
    if kind == "look":
        eye, center, up = payload
        ex = look_at_exact(eye, center, up)
        return compare_matrix_ulp(cat, toks, ex, 4, line, {"eye": eye, "center": center, "up": up}, 8)
    if kind in ("pzo", "pno", "pinf", "ozo", "ono"):
        ex = proj_exact(kind, payload)
        r = compare_matrix_ulp(cat, toks, ex, 8, line, {"params": payload}, 4)
        G = mat_from_cols_bits(toks, 4)
        frustum_check(cat, kind, payload, G, line)
        return r

DETSTATS = []

def det_scale(M):
    n = len(M)
    import itertools
    tot = mpf(0)
    for perm in itertools.permutations(range(n)):
        p = mpf(1)
        for i in range(n):
            p *= abs(mpv(M[i][perm[i]]))
        tot += p
    return tot

def exact_singular(M):
    n = len(M)
    import itertools
    # exact rational determinant
    def det_frac(A):
        A = [[Fraction(x) for x in row] for row in A]
        d = Fraction(1)
        for i in range(n):
            piv = None
            for r in range(i, n):
                if A[r][i] != 0:
                    piv = r; break
            if piv is None:
                return Fraction(0)
            if piv != i:
                A[i], A[piv] = A[piv], A[i]
                d = -d
            d *= A[i][i]
            for r in range(i + 1, n):
                f = A[r][i] / A[i][i]
                for c in range(i, n):
                    A[r][c] -= f * A[i][c]
        return d
    return det_frac(M) == 0

def compare_matrix_ulp(cat, toks, ex, limit, line, info, n=4):
    u, G = max_ulp_matrix(toks, ex)
    if cat.endswith("look_at_rh"):
        # ULP counts blow up on near-zero entries, so judge look_at by absolute error per entry.
        worst_abs = max(abs(mpv(G[r][c]) - ex[r][c]) for r in range(4) for c in range(4))
        scale = max(mpf(1), max(abs(ex[r][c]) for r in range(4) for c in range(4)))
        okk = worst_abs <= 32 * mpf(2) ** -24 * scale
        return record(cat, okk, None if okk else {"input": line, **info, "blood": G, "oracle": [[mpmath.nstr(x, 10) for x in row] for row in ex], "max_abs_err": mpmath.nstr(worst_abs, 5), "max_ulp": u}, float(worst_abs), "max abs entry error")
    if u is not None and u <= limit:
        return record(cat, True, None, u, "ulp")
    return record(cat, False, {"input": line, **info, "blood": G, "oracle": [[mpmath.nstr(x, 10) for x in row] for row in ex], "max_ulp": u})

def norm3(v):
    return mpmath.sqrt(sum(x * x for x in v))

def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def look_at_exact(eye, center, up):
    e = [mpv(x) for x in eye]
    f = [mpv(c) - mpv(x) for c, x in zip(center, eye)]
    fn = norm3(f)
    f = [x / fn for x in f]
    u0 = [mpv(x) for x in up]
    un = norm3(u0)
    u0 = [x / un for x in u0] if un > 0 else u0
    s = cross(f, u0)
    if norm3(s) ** 2 < mpf("1e-12"):
        ref = [mpf(1), mpf(0), mpf(0)] if abs(f[0]) < mpf("0.9") else [mpf(0), mpf(0), mpf(1)]
        d = dot(ref, f)
        s = [ref[i] - f[i] * d for i in range(3)]
    sn = norm3(s)
    s = [x / sn for x in s]
    u = cross(s, f)
    M = [[mpf(0)] * 4 for _ in range(4)]
    for c in range(3):
        M[0][c] = s[c]; M[1][c] = u[c]; M[2][c] = -f[c]
    M[0][3] = -dot(s, e); M[1][3] = -dot(u, e); M[2][3] = dot(f, e)
    M[3][3] = mpf(1)
    return M

def proj_exact(kind, p):
    M = [[mpf(0)] * 4 for _ in range(4)]
    if kind in ("pzo", "pno", "pinf"):
        fovy, aspect, zn = (mpv(x) for x in p[:3])
        f = 1 / mpmath.tan(fovy / 2)
        M[0][0] = f / aspect
        M[1][1] = f
        M[3][2] = mpf(-1)
        if kind == "pinf":
            M[2][3] = zn
            return M
        zf = mpv(p[3])
        if kind == "pzo":
            M[2][2] = zf / (zn - zf)
            M[2][3] = zf * zn / (zn - zf)
        else:
            M[2][2] = (zf + zn) / (zn - zf)
            M[2][3] = 2 * zf * zn / (zn - zf)
        return M
    l, r, b, t, zn, zf = (mpv(x) for x in p)
    M[0][0] = 2 / (r - l); M[1][1] = 2 / (t - b)
    M[0][3] = -(r + l) / (r - l); M[1][3] = -(t + b) / (t - b)
    M[3][3] = mpf(1)
    if kind == "ozo":
        M[2][2] = 1 / (zn - zf); M[2][3] = zn / (zn - zf)
    else:
        M[2][2] = 2 / (zn - zf); M[2][3] = (zn + zf) / (zn - zf)
    return M

def apply(G, v):
    return [sum((mpv(G[r][c]) * v[c] for c in range(4)), mpf(0)) for r in range(4)]

def frustum_check(cat, kind, p, G, line):
    c2 = cat + ".frustum_planes"
    pts = []
    if kind in ("pzo", "pno", "pinf"):
        fovy, aspect, zn = (mpv(x) for x in p[:3])
        ty = mpmath.tan(fovy / 2)
        near_z = -1 if kind == "pno" else (1 if kind == "pinf" else 0)
        for sx in (-1, 1):
            for sy in (-1, 1):
                pts.append(([sx * zn * ty * aspect, sy * zn * ty, -zn, 1], [sx, sy, near_z]))
                if kind != "pinf":
                    zf = mpv(p[3])
                    pts.append(([sx * zf * ty * aspect, sy * zf * ty, -zf, 1], [sx, sy, 1]))
        if kind == "pinf":
            pts.append(([mpf(0), mpf(0), mpf(-1e12), 1], [0, 0, float(zn) / 1e12]))
    else:
        l, r, b, t, zn, zf = (mpv(x) for x in p)
        near_z = 0 if kind == "ozo" else -1
        for x, ex in ((l, -1), (r, 1)):
            for y, ey in ((b, -1), (t, 1)):
                pts.append(([x, y, -zn, 1], [ex, ey, near_z]))
                pts.append(([x, y, -zf, 1], [ex, ey, 1]))
    worst = mpf(0)
    bad = None
    for v, exp in pts:
        o = apply(G, [mpv(x) for x in v])
        if o[3] == 0:
            bad = (v, "w=0"); break
        ndc = [o[i] / o[3] for i in range(3)]
        for i in range(3):
            e = abs(ndc[i] - exp[i])
            if e > worst:
                worst = e
    tol = mpf(2) ** -18  # ~64 f32 ulps at magnitude 1, loose enough for f32 rounding through division
    if kind == "pinf":
        tol = mpf(1e-6)
    info = None
    okk = bad is None and worst <= tol
    if not okk:
        info = {"input": line, "params": p, "blood_matrix": G, "max_ndc_error": mpmath.nstr(worst, 6), "tol": mpmath.nstr(tol, 3), "bad": str(bad)}
    record(c2, okk, info, float(worst), "max |ndc error|")
