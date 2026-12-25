#!/usr/bin/env python3
"""Combine per-OS oracle results into one report and one issue draft.

usage: python3 oracle/combine_reports.py [PATH ...] [--out-dir DIR]

Each PATH is a summary.json, a directory holding summary.json, or a directory tree
that holds several (for example the folder where oracle-results-* artifacts were
downloaded). With no PATH, the current directory is searched.

Writes combined-report.md and combined-issue.md to --out-dir (default: current directory).
"""
import argparse, json, os, sys

REPO = "blood-numerics-check"
BT = chr(96)
ORDER = ["linux", "macos", "windows"]


def find_summaries(paths):
    found = []
    for p in paths:
        if os.path.isfile(p):
            found.append(p)
        elif os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                dirs.sort()
                if "summary.json" in files:
                    found.append(os.path.join(root, "summary.json"))
    return sorted(set(os.path.abspath(f) for f in found))


def os_key(meta, path):
    plat = str(meta.get("platform", "")).lower()
    for k in ORDER:
        if plat.startswith(k):
            return k
    low = path.lower()
    for k in ORDER:
        if k in low:
            return k
    return plat or "unknown"


def load_runs(paths):
    runs = {}
    for sp in find_summaries(paths):
        meta = json.load(open(sp, encoding="utf-8"))
        if "totals" not in meta or "suites" not in meta:
            print(f"skip {sp}: not a {REPO} summary.json", file=sys.stderr)
            continue
        fp = os.path.join(os.path.dirname(sp), "failures.json")
        fails = json.load(open(fp, encoding="utf-8")) if os.path.exists(fp) else []
        key = os_key(meta, sp)
        if key in runs:
            print(f"warning: more than one result for {key}; keeping {runs[key]['path']}", file=sys.stderr)
            continue
        runs[key] = {"meta": meta, "failures": fails, "path": sp}
    return runs


def ordered(runs):
    return [k for k in ORDER if k in runs] + sorted(k for k in runs if k not in ORDER)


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


def hard_index(failures):
    """bug -> input -> failure, for hard failures."""
    idx = {}
    for f in failures:
        if f.get("tier") != "hard":
            continue
        idx.setdefault(f.get("bug", f["category"]), {})[f.get("input", "")] = f
    return idx


def accuracy_index(failures):
    idx = {}
    for f in failures:
        if f.get("tier") == "accuracy":
            idx[f.get("bug", f["category"])] = idx.get(f.get("bug", f["category"]), 0) + 1
    return idx


def code(s):
    return BT + str(s) + BT


def label(k, runs):
    return f"{k} ({runs[k]['meta'].get('platform', k)})"


def versions(runs, keys):
    return sorted(set(str(runs[k]["meta"].get("blood_version", "unknown")) for k in keys))


def repro_status(bug, keys, hards):
    present = [k for k in keys if bug in hards[k]]
    if len(present) == len(keys):
        return "yes, on " + ", ".join(present)
    missing = [k for k in keys if k not in present]
    return "only on " + ", ".join(present) + "; not on " + ", ".join(missing)


def write_combined(path, runs):
    keys = ordered(runs)
    vers = versions(runs, keys)
    L = [f"# {REPO} combined report", "",
         f"Blood {', '.join(vers)}. Platforms: {', '.join(label(k, runs) for k in keys)}.", ""]
    if len(vers) > 1:
        L += ["Note: the platforms ran different Blood versions.", ""]
    L += ["## Totals", "", "| item | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    rows = [
        ("Blood version", lambda m: m.get("blood_version", "")),
        ("cblas tested", lambda m: "yes" if m.get("cblas_tested") else "no"),
        ("checks", lambda m: m["totals"]["checks"]),
        ("pass", lambda m: m["totals"]["pass"]),
        ("fail", lambda m: m["totals"]["fail"]),
        ("hard bug failures", lambda m: m["totals"].get("hard_failures", "")),
        ("accuracy tracking failures", lambda m: m["totals"].get("accuracy_failures", "")),
        ("run time (UTC)", lambda m: m.get("timestamp_utc", "")),
    ]
    for name, fn in rows:
        L.append(f"| {name} | " + " | ".join(str(fn(runs[k]["meta"])) for k in keys) + " |")

    L += ["", "## Suites", "", "| suite | " + " | ".join(f"{k} pass/fail" for k in keys) + " |", "|---|" + "---|" * len(keys)]
    groups = []
    agg = {k: {} for k in keys}
    for k in keys:
        for c, d in runs[k]["meta"]["suites"].items():
            gname = suite_group(c)
            if gname not in groups:
                groups.append(gname)
            a = agg[k].setdefault(gname, [0, 0])
            a[0] += d["pass"]
            a[1] += d["fail"]
    for gname in sorted(groups):
        cells = []
        for k in keys:
            a = agg[k].get(gname)
            cells.append("not run" if a is None else f"{a[0]}/{a[1]}")
        L.append(f"| {gname} | " + " | ".join(cells) + " |")

    hards = {k: hard_index(runs[k]["failures"]) for k in keys}
    bugs = sorted(set(b for k in keys for b in hards[k]))
    L += ["", "## Hard bugs", ""]
    if not bugs:
        L += ["None found.", ""]
    else:
        L += ["| bug | " + " | ".join(f"{k} failures" for k in keys) + " | reproduced |", "|---|" + "---|" * (len(keys) + 1)]
        for b in bugs:
            cells = [str(len(hards[k].get(b, {}))) if b in hards[k] else "0" for k in keys]
            L.append(f"| {b} | " + " | ".join(cells) + f" | {repro_status(b, keys, hards)} |")
        L.append("")
        for b in bugs:
            inputs = sorted(set(i for k in keys for i in hards[k].get(b, {})))
            L += [f"### {b}", "",
                  "| driver input | oracle | " + " | ".join(f"{k} output" for k in keys) + " | same on all |",
                  "|---|---|" + "---|" * (len(keys) + 1)]
            for inp in inputs[:8]:
                oracle = ""
                outs = []
                for k in keys:
                    f = hards[k].get(b, {}).get(inp)
                    if f is None:
                        outs.append("not failing")
                    else:
                        bld = str(f.get("blood", ""))
                        if f.get("blood_bits") and not hex_of(bld):
                            bld = f"{bld} (0x{f['blood_bits']})"
                        outs.append(bld)
                        oracle = oracle or str(f.get("oracle", ""))
                real = [o for o in outs if o != "not failing"]
                same = "yes" if len(real) == len(keys) and len(set(real)) == 1 else "no"
                L.append(f"| {code(inp)} | {oracle} | " + " | ".join(outs) + f" | {same} |")
            if len(inputs) > 8:
                L.append(f"\n{len(inputs) - 8} more inputs in the per-OS failures.json files.")
            L.append("")

    accs = {k: accuracy_index(runs[k]["failures"]) for k in keys}
    abugs = sorted(set(b for k in keys for b in accs[k]))
    L += ["## Accuracy tracking (1 ULP, informational)", ""]
    if not abugs:
        L += ["None found.", ""]
    else:
        L += ["| finding | " + " | ".join(f"{k} failures" for k in keys) + " |", "|---|" + "---|" * len(keys)]
        for b in abugs:
            L.append(f"| {b} | " + " | ".join(str(accs[k].get(b, 0)) for k in keys) + " |")
        L.append("")
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")


def repro_block(inputs, keys):
    fence = BT * 3
    lines = []
    body = "\\n".join(inputs)
    if any(not k.startswith("windows") for k in keys):
        lines.append(f"printf '{body}\\n' | ./bin/driver")
    if any(k.startswith("windows") for k in keys):
        if lines:
            lines.append("")
        lines.append("# Windows (cmd)")
        lines += ["("] + [f"  echo {l}" for l in inputs] + [") | .\\bin\\driver.exe"]
    return "\n".join([fence, *lines, fence])


def hex_of(s):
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


def write_issue(path, runs):
    keys = ordered(runs)
    vers = versions(runs, keys)
    hards = {k: hard_index(runs[k]["failures"]) for k in keys}
    bugs = sorted(set(b for k in keys for b in hards[k]))
    fence = BT * 3
    plat_txt = ", ".join(label(k, runs) for k in keys)
    L = []
    if bugs:
        L += ["Title: Numerics: " + "; ".join(bugs) + f" (Blood {', '.join(vers)})", ""]
    else:
        L += [f"Title: Numerics check: no hard bugs on Blood {', '.join(vers)}", ""]
    L += [f"Blood {', '.join(vers)}, tested on {plat_txt} with the external oracle in {REPO} "
          "(mpmath at 60 decimal digits, exact Fraction geometry, exact IEEE round to nearest even).", ""]
    if not bugs:
        L += ["No hard bugs found.", ""]
    for i, b in enumerate(bugs, 1):
        L += [f"## {i}. {b}", "", f"Reproduced: {repro_status(b, keys, hards)}.", ""]
        counts = ", ".join(f"{k}: {len(hards[k].get(b, {}))}" for k in keys)
        L += [f"Failing checks per platform: {counts}", ""]
        inputs = sorted(set(inp for k in keys for inp in hards[k].get(b, {})),
                        key=lambda inp: -max((f.get("ulp") or 0) if isinstance(hards[k].get(b, {}).get(inp, {}).get("ulp"), (int, float)) else 0
                                             for k in keys for f in [hards[k].get(b, {}).get(inp, {})]))
        L += ["| driver input | oracle | " + " | ".join(f"{k} output" for k in keys) + " | ULP |",
              "|---|---|" + "---|" * (len(keys) + 1)]
        for inp in inputs[:6]:
            oracle, ulp = "", ""
            outs = []
            for k in keys:
                f = hards[k].get(b, {}).get(inp)
                if f is None:
                    outs.append("not failing")
                else:
                    bld = str(f.get("blood", ""))
                    if f.get("blood_bits") and not hex_of(bld):
                        bld = f"{bld} (0x{f['blood_bits']})"
                    outs.append(bld)
                    oracle = oracle or str(f.get("oracle", ""))
                    if ulp == "" and f.get("ulp") is not None:
                        ulp = str(f.get("ulp"))
            L.append(f"| {code(inp)} | {oracle} | " + " | ".join(outs) + f" | {ulp} |")
        L.append("")
        pick = inputs[:3]
        if pick:
            L += ["Reproduce:", "", repro_block(pick, keys), ""]
            outs = []
            for inp in pick:
                for k in keys:
                    f = hards[k].get(b, {}).get(inp)
                    if f is not None:
                        h = f.get("blood_bits") or hex_of(f.get("blood"))
                        outs.append(f"ok {h}" if h else str(f.get("blood")))
                        break
            L += ["Observed output:", "", fence, *outs, fence, ""]

    accs = {k: accuracy_index(runs[k]["failures"]) for k in keys}
    abugs = sorted(set(b for k in keys for b in accs[k]))
    if abugs:
        L += ["## Accuracy tracking (1 ULP, informational)", "",
              "| finding | " + " | ".join(f"{k} failures" for k in keys) + " |", "|---|" + "---|" * len(keys)]
        for b in abugs:
            L.append(f"| {b} | " + " | ".join(str(accs[k].get(b, 0)) for k in keys) + " |")
        L.append("")
    run_url = ""
    if os.environ.get("GITHUB_SERVER_URL") and os.environ.get("GITHUB_REPOSITORY") and os.environ.get("GITHUB_RUN_ID"):
        run_url = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    footer = f"Full tables are in the combined report artifact of this workflow run: {run_url}" if run_url else f"Full tables are in the combined report artifact of the {REPO} workflow run."
    L += ["## Steps", "", fence, f"git clone https://github.com/nsram/{REPO}.git", f"cd {REPO}",
          "python3 -m pip install mpmath",
          "blood pkg fetch",
          "blood build math_blas_oracle.main -o bin/driver    # Linux: see README for the OpenBLAS link path",
          "python3 oracle/run_all.py", fence, "", footer, ""]
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=["."])
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()
    runs = load_runs(a.paths or ["."])
    if not runs:
        sys.exit("no summary.json found")
    os.makedirs(a.out_dir, exist_ok=True)
    write_combined(os.path.join(a.out_dir, "combined-report.md"), runs)
    write_issue(os.path.join(a.out_dir, "combined-issue.md"), runs)
    print("combined: " + ", ".join(f"{k}={runs[k]['path']}" for k in ordered(runs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
