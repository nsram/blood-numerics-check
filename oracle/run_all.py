#!/usr/bin/env python3
"""Run the external oracle suite and write the reports.

Outputs in --out-dir (default: results/ at the repo root):
  summary.json     metadata, totals, per-suite counts, hard bugs vs accuracy tracking
  failures.json    every failed check, each tagged with its tier
  report.md        per-OS markdown report, suitable for $GITHUB_STEP_SUMMARY
  issue-report.md  paste-ready GitHub issue draft for the hard bugs
"""
import argparse, datetime, json, os, platform, random, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import elem, math_mats, math_quat, math_geom
from common import RESULTS, FAILURES, HERE

REPO = "blood-numerics-check"
BT = chr(96)


def blas_module():
    here = os.path.dirname(os.path.abspath(__file__))
    src = "".join(open(os.path.join(here, f), encoding="utf-8").read()
                  for f in ("blas_cases.py", "blas_cases2.py", "blas_cases3.py"))
    g = {}
    exec(compile(src, "blas_all", "exec"), g)
    return g


def default_driver():
    return os.path.join(HERE, "bin", "driver.exe" if os.name == "nt" else "driver")


def detect_blood_version():
    for exe in ("blood", os.path.expanduser("~/.blood/bin/blood")):
        try:
            r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            continue
        parts = (r.stdout or r.stderr).split()
        if len(parts) >= 2 and parts[0] == "blood":
            return parts[1]
    return "unknown"


def detect_platform():
    sysname = platform.system().lower()
    mach = platform.machine().lower()
    if mach in ("amd64", "x86_64"):
        mach = "x86_64"
    elif mach in ("arm64", "aarch64"):
        mach = "arm64"
    osname = {"darwin": "macos", "windows": "windows"}.get(sysname, sysname)
    return f"{osname}-{mach}"


def is_zero_hex(s):
    try:
        return int(str(s).split()[0], 16) == 0
    except (ValueError, IndexError):
        return False


def hex_of(s):
    """Leading hex token of strings like '0x5bc20b3a (1.09e17)' or 'ok 00000000'."""
    if s is None:
        return None
    t = str(s).split()
    if not t:
        return None
    tok = t[1] if t[0] == "ok" and len(t) > 1 else t[0]
    tok = tok[2:] if tok.lower().startswith("0x") else tok
    try:
        int(tok, 16)
        return tok.lower()
    except ValueError:
        return None


def classify(f):
    """Return (tier, bug_id). tier is 'hard' or 'accuracy'."""
    cat = f["category"]
    ulp = f.get("ulp")
    small = isinstance(ulp, (int, float)) and ulp <= 1
    if cat == "C.f32.exp":
        if small:
            return "accuracy", "std.f32.exp 1 ULP"
        if is_zero_hex(f.get("blood")):
            return "hard", "std.f32.exp flushes subnormal results to zero"
        return "hard", "std.f32.exp error above 1 ULP"
    if cat in ("B.mat3.determinant", "B.mat4.determinant"):
        n = "Mat3" if "mat3" in cat else "Mat4"
        if str(f.get("blood")).lower() == "nan":
            return "hard", f"pkg/math {n} determinant returns NaN instead of +/-Inf on f32 overflow"
        return "hard", f"pkg/math {n} determinant"
    if cat.startswith("A."):
        return "hard", f"pkg/blas {cat}"
    if cat.startswith("B."):
        return "hard", f"pkg/math {cat}"
    if small:
        return "accuracy", f"{cat} 1 ULP"
    return "hard", f"{cat} error above 1 ULP"


def fmt_metric(mx):
    if mx is None:
        return ""
    if isinstance(mx, float):
        return f"{mx:.6g}"
    return str(mx)


def suite_group(cat):
    if cat.startswith("A.ref."):
        return "pkg/blas (blas.Ref)"
    if cat.startswith("A.cblas."):
        return "pkg/blas (blas.cblas.Live)"
    if cat.startswith("B."):
        return "pkg/math"
    if cat.startswith("C.f32."):
        return "std.f32"
    if cat.startswith("C.f64."):
        return "std.f64"
    return "other"


def ulp_key(f):
    u = f.get("ulp")
    return u if isinstance(u, (int, float)) else 0


def group_findings(failures):
    groups = {}
    for f in failures:
        g = groups.setdefault((f["tier"], f["bug"]), {"tier": f["tier"], "bug": f["bug"], "count": 0,
                                                      "categories": {}, "max_ulp": None, "examples": []})
        g["count"] += 1
        g["categories"][f["category"]] = g["categories"].get(f["category"], 0) + 1
        u = f.get("ulp")
        if isinstance(u, (int, float)) and (g["max_ulp"] is None or u > g["max_ulp"]):
            g["max_ulp"] = u
        g["examples"].append(f)
    out = []
    for g in groups.values():
        ex = g["examples"]
        if g["tier"] == "hard":
            ex = sorted(ex, key=ulp_key, reverse=True)
        g["examples"] = ex[:5]
        out.append(g)
    out.sort(key=lambda g: (g["tier"] != "hard", g["bug"]))
    return out


def code(s):
    return BT + str(s) + BT


def example_rows(examples):
    rows = ["| driver input | Blood output | oracle | ULP |", "|---|---|---|---|"]
    for f in examples:
        u = f.get("ulp")
        blood = f.get("blood", "")
        if f.get("blood_bits") and not hex_of(blood):
            blood = f"{blood} (0x{f['blood_bits']})"
        rows.append(f"| {code(f.get('input', ''))} | {blood} | {f.get('oracle', '')} | {'' if u is None else u} |")
    return rows


def repro_block(inputs, plat):
    fence = BT * 3
    if plat.startswith("windows"):
        body = [f"echo {l}" for l in inputs] + []
        lines = ["("] + [f"  echo {l}" for l in inputs] + [") | .\\bin\\driver.exe"]
        return "\n".join([fence] + lines + [fence])
    body = "\\n".join(inputs)
    return f"{fence}\nprintf '{body}\\n' | ./bin/driver\n{fence}"


def observed_block(examples):
    fence = BT * 3
    outs = []
    for f in examples:
        h = f.get("blood_bits") or hex_of(f.get("blood"))
        outs.append(f"ok {h}" if h else str(f.get("blood")))
    return "\n".join([fence, *outs, fence])


def write_report(path, meta, suites, groups):
    t = meta["totals"]
    L = [f"# {REPO} results: {meta['platform']}", "",
         f"Blood {meta['blood_version']}, {meta['os']} {meta['arch']}, cblas tested: {'yes' if meta['cblas_tested'] else 'no'}, {meta['timestamp_utc']}", "",
         f"Total checks: {t['checks']}, pass: {t['pass']}, fail: {t['fail']}, hard bug failures: {t['hard_failures']}, accuracy tracking failures: {t['accuracy_failures']}", "",
         "## Suites", "", "| suite | checks | pass | fail |", "|---|---|---|---|"]
    agg = {}
    for c, d in suites.items():
        a = agg.setdefault(suite_group(c), [0, 0, 0])
        a[0] += d["pass"] + d["fail"]
        a[1] += d["pass"]
        a[2] += d["fail"]
    for k in sorted(agg):
        a = agg[k]
        L.append(f"| {k} | {a[0]} | {a[1]} | {a[2]} |")
    hard = [g for g in groups if g["tier"] == "hard"]
    acc = [g for g in groups if g["tier"] == "accuracy"]
    L += ["", "## Hard bugs", ""]
    if not hard:
        L.append("None found.")
    for g in hard:
        L += [f"### {g['bug']} ({g['count']} {'failure' if g['count'] == 1 else 'failures'})", ""]
        L += example_rows(g["examples"])
        L.append("")
    L += ["", "## Accuracy tracking", ""]
    if not acc:
        L.append("None found.")
    else:
        L += ["| finding | failures | max ULP |", "|---|---|---|"]
        for g in acc:
            L.append(f"| {g['bug']} | {g['count']} | {'' if g['max_ulp'] is None else g['max_ulp']} |")
    L += ["", "## Per category", "", "| category | pass | fail | max metric | metric |", "|---|---|---|---|---|"]
    for c in sorted(suites):
        d = suites[c]
        L.append(f"| {c} | {d['pass']} | {d['fail']} | {fmt_metric(d['max'])} | {d['metric'] or ''} |")
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")


def build_steps(plat):
    if plat.startswith("linux"):
        return ["sudo apt-get install -y clang libopenblas-dev python3-mpmath",
                "mkdir -p /tmp/blaslink",
                "ln -sfn \"$(ls /usr/lib/*/libopenblas.so.0 | head -1)\" /tmp/blaslink/libopenblas.so",
                "blood pkg fetch",
                "LIBRARY_PATH=/tmp/blaslink blood build math_blas_oracle.main -o bin/driver",
                "python3 oracle/run_all.py"]
    if plat.startswith("macos"):
        return ["python3 -m pip install mpmath",
                "blood pkg fetch",
                "blood build math_blas_oracle.main -o bin/driver",
                "python3 oracle/run_all.py"]
    return ["python -m pip install mpmath",
            "python oracle/windows_ref_only.py",
            "blood pkg fetch",
            "blood build math_blas_oracle.main -o bin/driver.exe",
            "python oracle/run_all.py --skip-cblas"]


def write_issue(path, meta, groups, plats=None):
    hard = [g for g in groups if g["tier"] == "hard"]
    acc = [g for g in groups if g["tier"] == "accuracy"]
    fence = BT * 3
    L = []
    if hard:
        L += ["Title: Numerics: " + "; ".join(g["bug"] for g in hard) + f" (Blood {meta['blood_version']}, {meta['platform']})", ""]
    else:
        L += [f"Title: Numerics check: no hard bugs on Blood {meta['blood_version']} ({meta['platform']})", ""]
    L += [f"Blood {meta['blood_version']} on {meta['platform']} ({meta['os']} {meta['arch']}). "
          f"Checked with the external oracle in {REPO}: mpmath at 60 decimal digits, exact Fraction geometry, "
          f"and exact IEEE round to nearest even.", ""]
    if not hard:
        L += ["No hard bugs found.", ""]
    for i, g in enumerate(hard, 1):
        cats = ", ".join(f"{k}: {v}" for k, v in sorted(g["categories"].items()))
        L += [f"## {i}. {g['bug']}", "", f"Failures: {g['count']} ({cats})", ""]
        L += example_rows(g["examples"])
        L.append("")
        inputs = [f["input"] for f in g["examples"][:3] if f.get("input")]
        if inputs:
            L += ["Reproduce:", "", repro_block(inputs, meta["platform"]), ""]
            L += ["Observed output:", "", observed_block(g["examples"][:3]), ""]
    if acc:
        L += ["## Accuracy tracking (1 ULP, informational)", "", "| finding | failures | max ULP |", "|---|---|---|"]
        for g in acc:
            L.append(f"| {g['bug']} | {g['count']} | {'' if g['max_ulp'] is None else g['max_ulp']} |")
        L.append("")
    L += ["## Steps", "", fence, "git clone https://github.com/nsram/" + REPO + ".git", "cd " + REPO]
    L += build_steps(meta["platform"])
    L += [fence, ""]
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--driver", default=None, help="driver binary (default bin/driver, bin/driver.exe on Windows)")
    ap.add_argument("--skip-cblas", action="store_true", help="skip blas.cblas.Live (Windows)")
    ap.add_argument("--blood-version", default=None, help="default: detected with blood --version")
    ap.add_argument("--platform", default=None, help="default: auto-detected, e.g. linux-x86_64")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--fail-on-hard-bugs", action="store_true", help="exit 1 when a hard bug is found")
    a = ap.parse_args()

    driver = os.path.abspath(a.driver or default_driver())
    if not os.path.exists(driver):
        sys.exit(f"driver not found: {driver} (build it first)")
    common.DRIVER = driver
    plat = a.platform or detect_platform()
    ver = a.blood_version or detect_blood_version()

    elem.run()
    g = blas_module()
    for prov in (("ref",) if a.skip_cblas else ("ref", "cblas")):
        S = g["Suite"](prov)
        rng = random.Random(20261225)
        for fn in ("build_level1", "build_nrm2_scaling", "build_level23", "build_level3", "build_corners", "build_extreme_gemm"):
            g[fn](S, rng)
        g["build_validation"](S)
        S.run()
    math_mats.run_mats(random.Random(7))
    math_quat.run_quats(random.Random(11))
    math_geom.run_rays()
    math_geom.run_segs(random.Random(3))

    for f in FAILURES:
        f["tier"], f["bug"] = classify(f)
    groups = group_findings(FAILURES)
    tp = sum(d["pass"] for d in RESULTS.values())
    tf = sum(d["fail"] for d in RESULTS.values())
    hard_n = sum(1 for f in FAILURES if f["tier"] == "hard")
    acc_n = sum(1 for f in FAILURES if f["tier"] == "accuracy")
    suites = {c: {"pass": d["pass"], "fail": d["fail"], "max": d["max"], "metric": d["metric"],
                  "max_ulp": d["max"] if d["metric"] == "ulp" else None}
              for c, d in sorted(RESULTS.items())}
    meta = {
        "repo": REPO,
        "blood_version": ver,
        "platform": plat,
        "os": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "cblas_tested": not a.skip_cblas,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "totals": {"checks": tp + tf, "pass": tp, "fail": tf, "hard_failures": hard_n, "accuracy_failures": acc_n},
        "suites": suites,
        "findings": {
            "hard_bugs": [dict(x) for x in groups if x["tier"] == "hard"],
            "accuracy_tracking": [dict(x, examples=x["examples"][:2]) for x in groups if x["tier"] == "accuracy"],
        },
    }
    out = os.path.abspath(a.out_dir)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(meta, fh, indent=1, default=str)
    with open(os.path.join(out, "failures.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(FAILURES, fh, indent=1, default=str)
    write_report(os.path.join(out, "report.md"), meta, suites, groups)
    write_issue(os.path.join(out, "issue-report.md"), meta, groups)

    t = meta["totals"]
    print(f"Blood {ver} on {plat}: checks {t['checks']}, pass {t['pass']}, fail {t['fail']}, hard {hard_n}, accuracy {acc_n}")
    for gg in groups:
        print(f"  [{gg['tier']}] {gg['bug']}: {gg['count']}")
    print(f"wrote {out}")
    return 1 if (a.fail_on_hard_bugs and hard_n) else 0


if __name__ == "__main__":
    sys.exit(main())
