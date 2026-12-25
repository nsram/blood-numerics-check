

# ---------------- grading-the-BLAS style extreme-scale GEMM ----------------
def backward_error_check(kind, ta, tb, m, n, k, al, A, B, be, C0, ldc):
    def chk(provider, cat, out, desc, line):
        st, vals = parse(out)
        if st != "ok":
            return fail(provider, cat, desc, line, out, "expected ok")
        worst = 0.0
        worst_info = None
        u = U[kind]
        for i in range(m):
            for j in range(n):
                terms = []
                absA = []
                absB = []
                for p in range(k):
                    a = A[i][p] if ta == 0 else A[p][i]
                    b = B[p][j] if tb == 0 else B[j][p]
                    terms.append((fr(kind, a) or 0) * (fr(kind, b) or 0))
                    absA.append(abs(fr(kind, a) or 0))
                    absB.append(abs(fr(kind, b) or 0))
                dot = sum(terms, Fraction(0))
                beta0 = fr(kind, be) == 0
                exact = (fr(kind, al) or 0) * dot + (Fraction(0) if beta0 else (fr(kind, be) or 0) * (fr(kind, C0[i][j]) or 0))
                denom = abs(fr(kind, al) or 0) * sum((x * y for x, y in zip(absA, absB)), Fraction(0)) + (Fraction(0) if beta0 else abs((fr(kind, be) or 0) * (fr(kind, C0[i][j]) or 0)))
                got = vals[i * ldc + j]
                if not finite_b(kind, got):
                    # overflow is legitimate only if exact exceeds the finite range
                    mx = Fraction(fv(kind, 0x7F7FFFFF if kind == "s" else 0x7FEFFFFFFFFFFFFF))
                    if isinf_b(kind, got) and abs(exact) > mx / 2:
                        continue
                    return fail(provider, cat, desc, line, out, f"non-finite output at ({i},{j}) while exact is {float(exact)!r}", {"blood_value": showv(kind, got)})
                err = abs(Fraction(fv(kind, got)) - exact)
                # Higham bound: (k+2) u /(1-(k+2)u) * (|alpha| |A||B| + |beta| |C|) plus underflow allowance
                bound = gamma(kind, k + 2) * denom + (k + 3) * TINY[kind] * (1 + abs(fr(kind, be) or 0))
                ratio = float(err / bound) if bound > 0 else (0.0 if err == 0 else float("inf"))
                if ratio > worst:
                    worst = ratio
                    worst_info = (i, j, fv(kind, got), float(exact), float(err), float(bound))
                if err > bound:
                    i_, j_, g_, e_, er_, b_ = worst_info
                    return fail(provider, cat, desc, line, out, f"backward error exceeds Higham bound at ({i_},{j_})",
                                {"blood_value": repr(g_), "oracle_exact": repr(e_), "abs_err": er_, "bound": b_, "ratio": ratio})
        note_ratio(cat_name(provider, cat), worst)
        return ok(provider, cat, worst, "backward_err/bound")
    return chk

def build_extreme_gemm(S, rng):
    for kind in "sd":
        exps = [-20, -10, 0, 10, 20] if kind == "s" else [-150, -60, 0, 60, 150]
        for (m, n, k) in ((7, 7, 7), (13, 7, 17), (17, 13, 7), (33, 1, 13)):
            for ta in (0, 1):
                for tb in (0, 1):
                    for ea in exps:
                        eb = -ea
                        ar, ac = stored_dims(ta, m, k)
                        br, bc = stored_dims(tb, k, n)
                        lda, ldb, ldc = max(1, ac) + 1, max(1, bc), max(1, n) + 2
                        A = [[fb(kind, rng.uniform(-1, 1) * 2.0 ** ea) for _ in range(ac)] for _ in range(ar)]
                        B = [[fb(kind, rng.uniform(-1, 1) * 2.0 ** eb) for _ in range(bc)] for _ in range(br)]
                        C0 = [[fb(kind, rng.uniform(-1, 1)) for _ in range(n)] for _ in range(m)]
                        for alpha, beta in ((1.0, 1.0), (2.0 ** ea if abs(ea) < 120 else 1.0, 0.0)):
                            a = mat_storage(kind, ar, ac, lda, lambda i, j: A[i][j])
                            b = mat_storage(kind, br, bc, ldb, lambda i, j: B[i][j])
                            c = mat_storage(kind, m, n, ldc, lambda i, j: C0[i][j])
                            al, be = fb(kind, alpha), fb(kind, beta)
                            line = line_gemm(kind + "gemm", kind, ta, tb, m, n, k, al, lda, a, ldb, b, be, ldc, c)
                            S.add("grading.extreme_gemm", line, backward_error_check(kind, ta, tb, m, n, k, al, A, B, be, C0, ldc),
                                  f"{kind}gemm ta={ta} tb={tb} m={m} n={n} k={k} A~2^{ea} B~2^{eb} alpha={alpha} beta={beta}")
        # ill-conditioned cancellation: A*B products cancel, C large
        for scale in ([1e10, 1e15] if kind == "s" else [1e30, 1e100, 1e150]):
            m = n = k = 7
            A = [[fb(kind, scale * (1 if (i + p) % 2 == 0 else -1)) for p in range(k)] for i in range(m)]
            B = [[fb(kind, scale * (1.0 + 1e-6 * rng.random())) for p in range(k)] for j in range(n)]
            B = [[B[p][j] for j in range(n)] for p in range(k)]
            C0 = [[fb(kind, 1.0) for _ in range(n)] for _ in range(m)]
            a = mat_storage(kind, m, k, k, lambda i, j: A[i][j])
            b = mat_storage(kind, k, n, n, lambda i, j: B[i][j])
            c = mat_storage(kind, m, n, n, lambda i, j: C0[i][j])
            line = line_gemm(kind + "gemm", kind, 0, 0, m, n, k, fb(kind, 1.0), k, a, n, b, fb(kind, 1.0), n, c)
            S.add("grading.extreme_gemm", line, backward_error_check(kind, 0, 0, m, n, k, fb(kind, 1.0), A, B, fb(kind, 1.0), C0, n),
                  f"{kind}gemm cancellation scale={scale:g}")

# ---------------- validation ----------------
def build_validation(S):
    for kind in "sd":
        one = fb(kind, 1.0)
        v3 = [one] * 3
        # InvalidStride
        S.add("validation", line_l1_bin(kind + "dot", kind, 3, None, 0, 1, v3, v3), check_error("InvalidStride 0"), f"{kind}dot incx=0")
        S.add("validation", line_l1_bin(kind + "dot", kind, 0, None, 1, 0, [], []), check_error("InvalidStride 0"), f"{kind}dot n=0 incy=0")
        S.add("validation", line_l1_bin(kind + "axpy", kind, 3, one, 1, 0, v3, v3), check_error("InvalidStride 0"), f"{kind}axpy incy=0")
        S.add("validation", line_l1_un(kind + "scal", kind, 3, one, 0, v3), check_error("InvalidStride 0"), f"{kind}scal incx=0")
        S.add("validation", line_l1_un(kind + "nrm2", kind, 3, None, 0, v3), check_error("InvalidStride 0"), f"{kind}nrm2 incx=0")
        S.add("validation", line_gemv(kind + "gemv", kind, 0, 2, 2, one, 2, [one] * 4, 0, v3, one, 1, v3), check_error("InvalidStride 0"), f"{kind}gemv incx=0")
        S.add("validation", line_gemv(kind + "gemv", kind, 1, 2, 2, one, 2, [one] * 4, 1, v3, one, 0, v3), check_error("InvalidStride 0"), f"{kind}gemv incy=0")
        # BufferTooSmall
        S.add("validation", line_l1_bin(kind + "dot", kind, 3, None, 1, 1, v3[:2], v3), check_error("BufferTooSmall 3 2"), f"{kind}dot x too short")
        S.add("validation", line_l1_bin(kind + "dot", kind, 3, None, 2, 1, v3, v3), check_error("BufferTooSmall 5 3"), f"{kind}dot incx=2 x too short")
        S.add("validation", line_l1_bin(kind + "axpy", kind, 3, one, 1, 2, v3, [one] * 4), check_error("BufferTooSmall 5 4"), f"{kind}axpy incy=2 y too short")
        S.add("validation", line_l1_un(kind + "scal", kind, 4, one, 1, v3), check_error("BufferTooSmall 4 3"), f"{kind}scal x too short")
        S.add("validation", line_l1_un(kind + "nrm2", kind, 4, None, 1, v3), check_error("BufferTooSmall 4 3"), f"{kind}nrm2 x too short")
        S.add("validation", line_gemv(kind + "gemv", kind, 0, 3, 2, one, 2, [one] * 5, 1, v3, one, 1, v3), check_error("BufferTooSmall 6 5"), f"{kind}gemv A too short")
        S.add("validation", line_gemv(kind + "gemv", kind, 1, 3, 2, one, 2, [one] * 6, 1, v3[:2], one, 1, v3), check_error("BufferTooSmall 3 2"), f"{kind}gemv Trans x too short")
        S.add("validation", line_gemv(kind + "gemv", kind, 0, 3, 2, one, 2, [one] * 6, 1, v3, one, 1, v3[:2]), check_error("BufferTooSmall 3 2"), f"{kind}gemv y too short")
        S.add("validation", line_gemm(kind + "gemm", kind, 0, 0, 2, 2, 3, one, 3, [one] * 5, 2, [one] * 6, one, 2, [one] * 4), check_error("BufferTooSmall 6 5"), f"{kind}gemm A too short")
        S.add("validation", line_gemm(kind + "gemm", kind, 0, 1, 2, 2, 3, one, 3, [one] * 6, 3, [one] * 5, one, 2, [one] * 4), check_error("BufferTooSmall 6 5"), f"{kind}gemm TransB B too short")
        S.add("validation", line_gemm(kind + "gemm", kind, 1, 0, 2, 2, 3, one, 2, [one] * 6, 2, [one] * 6, one, 2, [one] * 3), check_error("BufferTooSmall 4 3"), f"{kind}gemm C too short")
        # InvalidLeadingDim
        S.add("validation", line_gemv(kind + "gemv", kind, 0, 2, 3, one, 2, [one] * 6, 1, v3, one, 1, v3), check_error("InvalidLeadingDim 3 2"), f"{kind}gemv lda=2 < n=3")
        S.add("validation", line_gemv(kind + "gemv", kind, 0, 0, 0, one, 0, [], 1, [], one, 1, []), check_error("InvalidLeadingDim 1 0"), f"{kind}gemv lda=0 with m=n=0")
        S.add("validation", line_gemm(kind + "gemm", kind, 0, 0, 2, 2, 3, one, 2, [one] * 6, 2, [one] * 6, one, 2, [one] * 4), check_error("InvalidLeadingDim 3 2"), f"{kind}gemm lda=2 < k=3")
        S.add("validation", line_gemm(kind + "gemm", kind, 1, 0, 2, 2, 3, one, 1, [one] * 6, 2, [one] * 6, one, 2, [one] * 4), check_error("InvalidLeadingDim 2 1"), f"{kind}gemm TransA lda=1 < m=2")
        S.add("validation", line_gemm(kind + "gemm", kind, 0, 0, 2, 2, 3, one, 3, [one] * 6, 1, [one] * 6, one, 2, [one] * 4), check_error("InvalidLeadingDim 2 1"), f"{kind}gemm ldb=1 < n=2")
        S.add("validation", line_gemm(kind + "gemm", kind, 0, 1, 2, 2, 3, one, 3, [one] * 6, 2, [one] * 6, one, 2, [one] * 4), check_error("InvalidLeadingDim 3 2"), f"{kind}gemm TransB ldb=2 < k=3")
        S.add("validation", line_gemm(kind + "gemm", kind, 0, 0, 2, 3, 1, one, 1, [one] * 2, 3, [one] * 3, one, 2, [one] * 6), check_error("InvalidLeadingDim 3 2"), f"{kind}gemm ldc=2 < n=3")
        S.add("validation", line_gemm(kind + "gemm", kind, 0, 0, 0, 0, 0, one, 1, [], 1, [], one, 0, []), check_error("InvalidLeadingDim 1 0"), f"{kind}gemm ldc=0 with zero dims")
        # DimensionOverflow
        big = (1 << 63)
        S.add("validation", line_l1_bin(kind + "dot", kind, big, None, 4, 1, [], []), check_error("DimensionOverflow"), f"{kind}dot n=2^63 incx=4 span overflow")
        S.add("validation", line_l1_un(kind + "nrm2", kind, (1 << 64) - 1, None, 3, []), check_error("DimensionOverflow"), f"{kind}nrm2 n=2^64-1 incx=3 span overflow")
        S.add("validation", line_l1_un(kind + "scal", kind, big + 1, one, 2, []), check_error("DimensionOverflow"), f"{kind}scal n=2^63+1 incx=2 span overflow")
        S.add("validation", line_gemv(kind + "gemv", kind, 0, big, 2, one, big, [], 1, [], one, 1, []), check_error("DimensionOverflow"), f"{kind}gemv m=2^63 lda=2^63 span overflow")
        S.add("validation", line_gemm(kind + "gemm", kind, 0, 0, 3, 2, 2, one, 2, [one] * 6, 2, [one] * 4, one, big, []), check_error("DimensionOverflow"), f"{kind}gemm m=3 ldc=2^63 span overflow")
        if S.provider == "cblas":
            over = (1 << 31)
            S.add("validation", line_l1_bin(kind + "dot", kind, 1, None, over, 1, [one], [one]), check_error("DimensionOverflow"), f"{kind}dot incx=2^31 exceeds LP64 int")
            S.add("validation", line_gemm(kind + "gemm", kind, 0, 0, 1, 1, 1, one, over, [one], 1, [one], one, 1, [one]), check_error("DimensionOverflow"), f"{kind}gemm lda=2^31 exceeds LP64 int")
