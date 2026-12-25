

# ---------------- Level 3 ----------------
def gemm_shapes(kind):
    out = []
    for m in SIZES:
        for n in SIZES:
            for k in SIZES:
                if m * n * max(k, 1) > 2500 or (m + n + k) > 40:
                    continue
                if (m in (0, 1, 7, 17) and n in (0, 13, 33) ) or (k in (0, 7) and m in (13,) and n in (7,)) or (m == n == k and m in (1, 7, 13)):
                    out.append((m, n, k))
    return sorted(set(out))

def gemm_expected(kind, ta, tb, m, n, k, al, A, B, be, C0):
    """A stored rows: NoTrans -> m x k, Trans -> k x m. Returns list (i, j, cls, (kbound, sab))."""
    res = []
    alpha0 = fr(kind, al) == 0
    beta0 = fr(kind, be) == 0
    for i in range(m):
        for j in range(n):
            terms = []
            sab = Fraction(0)
            if beta0:
                terms.append(("fin", Fraction(0)))
            else:
                terms.append(prod_class(kind, be, C0[i][j]))
                sab += abs((fr(kind, be) or 0) * (fr(kind, C0[i][j]) or 0))
            kk = 0
            if not alpha0 and k > 0:
                for p in range(k):
                    a = A[i][p] if ta == 0 else A[p][i]
                    b = B[p][j] if tb == 0 else B[j][p]
                    terms.append(scaled_prod(kind, al, a, b))
                    sab += abs((fr(kind, al) or 0) * (fr(kind, a) or 0) * (fr(kind, b) or 0))
                kk = k
            res.append((i, j, sum_class(kind, terms), (kk + 3, sab)))
    return res

def stored_dims(trans, r, c):
    return (r, c) if trans == 0 else (c, r)

def build_level3(S, rng):
    for kind in "sd":
        for (m, n, k) in gemm_shapes(kind):
            for ta in (0, 1):
                for tb in (0, 1):
                    for alpha, beta in ((1.0, 0.0), (-0.5, 1.0), (0.0, -1.0), (2.0, 0.25)):
                        ar, ac = stored_dims(ta, m, k)
                        br, bc = stored_dims(tb, k, n)
                        lda = max(1, ac) + rng.choice([0, 1, 3])
                        ldb = max(1, bc) + rng.choice([0, 2])
                        ldc = max(1, n) + rng.choice([0, 2])
                        A = [[randval(kind, rng) for _ in range(ac)] for _ in range(ar)]
                        B = [[randval(kind, rng) for _ in range(bc)] for _ in range(br)]
                        C0 = [[randval(kind, rng) for _ in range(n)] for _ in range(m)]
                        a = mat_storage(kind, ar, ac, lda, lambda i, j: A[i][j])
                        b = mat_storage(kind, br, bc, ldb, lambda i, j: B[i][j])
                        c = mat_storage(kind, m, n, ldc, lambda i, j: C0[i][j])
                        al, be = fb(kind, alpha), fb(kind, beta)
                        line = line_gemm(kind + "gemm", kind, ta, tb, m, n, k, al, lda, a, ldb, b, be, ldc, c)
                        exp = gemm_expected(kind, ta, tb, m, n, k, al, A, B, be, C0)
                        pos = [i * ldc + j for (i, j, _, _) in exp]
                        cls = [e[2] for e in exp]
                        bnd = [e[3] for e in exp]
                        untouched = {idx: c[idx] for idx in range(len(c)) if idx not in set(pos)}
                        S.add("xblat3.gemm", line, check_vector(kind, pos, cls, bnd, untouched),
                              f"{kind}gemm ta={ta} tb={tb} m={m} n={n} k={k} alpha={alpha} beta={beta} lda={lda} ldb={ldb} ldc={ldc}")

# ---------------- testBLAS corner cases ----------------
def build_corners(S, rng):
    specials = lambda kind: [("nan", NAN[kind]), ("+inf", INF[kind]), ("-inf", NINF[kind])]
    for kind in "sd":
        one = fb(kind, 1.0)
        zero = PZ[kind]
        # axpy alpha = +-0 with NaN/Inf in x
        for al in (PZ[kind], NZ[kind]):
            for nm, sv in specials(kind):
                xv = [sv, fb(kind, 2.0), sv]
                yv = [fb(kind, 1.0), sv, fb(kind, -3.0)]
                xs = vec_storage(kind, xv, 1)
                ys = vec_storage(kind, yv, 1)
                line = line_l1_bin(kind + "axpy", kind, 3, al, 1, 1, xs, ys)
                exp = [("nan",) if isnan_b(kind, v) else (("inf", sign_b(kind, v)) if isinf_b(kind, v) else ("fin", fr(kind, v))) for v in yv]
                S.add("corner.axpy_alpha0", line, check_vector(kind, [0, 1, 2], exp, [(1, Fraction(0))] * 3, {}),
                      f"{kind}axpy alpha={'-0' if al else '+0'} x has {nm}")
        # scal alpha = 0 with NaN/Inf x: 0 * NaN = NaN, 0 * Inf = NaN
        for nm, sv in specials(kind):
            xv = [sv, fb(kind, 2.0)]
            xs = vec_storage(kind, xv, 1)
            line = line_l1_un(kind + "scal", kind, 2, zero, 1, xs)
            exp = [("nan",), ("fin", Fraction(0))]
            S.add("corner.scal_alpha0", line, check_vector(kind, [0, 1], exp, [(1, Fraction(0))] * 2, {}), f"{kind}scal alpha=0 x has {nm}")
        # gemv
        m, n = 3, 2
        for alpha, beta in ((0.0, 1.0), (1.0, 0.0), (0.0, 0.0), (-0.0, -0.0)):
            for nm, sv in specials(kind):
                A = [[sv, fb(kind, 1.0)], [fb(kind, 2.0), sv], [fb(kind, 0.5), fb(kind, -1.0)]]
                xv = [sv, fb(kind, 1.0)]
                yv = [fb(kind, 3.0), sv, fb(kind, -2.0)]
                a = mat_storage(kind, m, n, n, lambda i, j: A[i][j])
                al = NZ[kind] if alpha == -0.0 else fb(kind, alpha)
                be = NZ[kind] if beta == -0.0 else fb(kind, beta)
                line = line_gemv(kind + "gemv", kind, 0, m, n, al, n, a, 1, xv, be, 1, yv)
                pos, exp, bnd = [], [], []
                for i in range(m):
                    terms = [("fin", Fraction(0))] if fr(kind, be) == 0 else [prod_class(kind, be, yv[i])]
                    sab = Fraction(0) if fr(kind, be) == 0 else abs(fr(kind, be) * fr(kind, yv[i])) if finite_b(kind, yv[i]) else Fraction(0)
                    if fr(kind, al) != 0:
                        for p in range(n):
                            terms.append(scaled_prod(kind, al, A[i][p], xv[p]))
                    pos.append(i)
                    exp.append(sum_class(kind, terms))
                    bnd.append((n + 3, sab + sum((abs((fr(kind, al) or 0) * (fr(kind, A[i][p]) or 0) * (fr(kind, xv[p]) or 0)) for p in range(n) if fr(kind, al) != 0), Fraction(0))))
                S.add("corner.gemv_zero_alpha_beta", line, check_vector(kind, pos, exp, bnd, {}),
                      f"{kind}gemv alpha={alpha} beta={beta} with {nm} in A, x, y")
        # gemm
        m, n, k = 2, 3, 2
        for alpha, beta in ((0.0, 1.0), (1.0, 0.0), (0.0, 0.0)):
            for nm, sv in specials(kind):
                A = [[sv, fb(kind, 1.0)], [fb(kind, 2.0), fb(kind, -1.0)]]
                B = [[fb(kind, 1.0), sv, fb(kind, 0.5)], [fb(kind, -2.0), fb(kind, 1.0), sv]]
                C0 = [[sv, fb(kind, 1.0), fb(kind, 2.0)], [fb(kind, 3.0), sv, fb(kind, -4.0)]]
                a = mat_storage(kind, m, k, k, lambda i, j: A[i][j])
                b = mat_storage(kind, k, n, n, lambda i, j: B[i][j])
                c = mat_storage(kind, m, n, n, lambda i, j: C0[i][j])
                al, be = fb(kind, alpha), fb(kind, beta)
                line = line_gemm(kind + "gemm", kind, 0, 0, m, n, k, al, k, a, n, b, be, n, c)
                exp = gemm_expected(kind, 0, 0, m, n, k, al, A, B, be, C0)
                S.add("corner.gemm_zero_alpha_beta", line, check_vector(kind, [i * n + j for (i, j, _, _) in exp], [e[2] for e in exp], [e[3] for e in exp], {}),
                      f"{kind}gemm alpha={alpha} beta={beta} with {nm} in A, B, C")
        # zero dimensions with NaN contents must not touch outputs
        for (m, n) in ((0, 3), (3, 0), (0, 0)):
            ylen = m if True else n
            yv = [NAN[kind]] * 3
            line = line_gemv(kind + "gemv", kind, 0, m, n, one, max(1, n), [NAN[kind]] * (m * max(n, 1)), 1, [NAN[kind]] * max(n, m), fb(kind, 2.0), 1, yv)
            S.add("corner.zero_dim", line, check_vector(kind, [], [], [], {i: NAN[kind] for i in range(3)}), f"{kind}gemv m={m} n={n} zero dimension leaves y (NaN) untouched")
        for (m, n, k) in ((0, 2, 2), (2, 0, 2), (0, 0, 0)):
            c = [NAN[kind]] * 4
            line = line_gemm(kind + "gemm", kind, 0, 0, m, n, k, one, max(1, k), [NAN[kind]] * 4, max(1, n), [NAN[kind]] * 4, fb(kind, 3.0), max(1, n), c)
            S.add("corner.zero_dim", line, check_vector(kind, [], [], [], {i: NAN[kind] for i in range(4)}), f"{kind}gemm m={m} n={n} k={k} leaves C (NaN) untouched")
        # gemm k == 0: C := beta * C, beta = 0 zeroes NaN
        for beta in (0.0, 2.0):
            C0 = [[NAN[kind], fb(kind, 2.0)], [INF[kind], fb(kind, -1.0)]]
            c = mat_storage(kind, 2, 2, 2, lambda i, j: C0[i][j])
            line = line_gemm(kind + "gemm", kind, 0, 0, 2, 2, 0, one, 1, [], 2, [], fb(kind, beta), 2, c)
            exp = gemm_expected(kind, 0, 0, 2, 2, 0, one, [], [], fb(kind, beta), C0)
            S.add("corner.zero_dim", line, check_vector(kind, [i * 2 + j for (i, j, _, _) in exp], [e[2] for e in exp], [e[3] for e in exp], {}),
                  f"{kind}gemm k=0 beta={beta} with NaN/Inf in C")
        # level 1 n = 0
        line = line_l1_bin(kind + "dot", kind, 0, None, 1, 1, [], [])
        S.add("corner.zero_dim", line, check_scalar(kind, Fraction(0), 1, ("fin", Fraction(0))), f"{kind}dot n=0")
        line = line_l1_bin(kind + "axpy", kind, 0, one, 1, 1, [], [NAN[kind]])
        S.add("corner.zero_dim", line, check_vector(kind, [], [], [], {0: NAN[kind]}), f"{kind}axpy n=0 leaves y")
