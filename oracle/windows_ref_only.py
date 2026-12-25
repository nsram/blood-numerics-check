#!/usr/bin/env python3
"""Prepare the driver for Windows.

blas.cblas links OpenBLAS on Linux and Accelerate on macOS, and declares no Windows
libraries, so a Windows link of the full driver fails on the cblas_* symbols.
This removes the cblas branch from main.blood and the blas.cblas dependency from
package.blood and package.lock. Run it only on Windows, before blood check.
"""
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def edit(name, fn):
    path = os.path.join(ROOT, name)
    src = open(path, encoding="utf-8").read()
    out = fn(src)
    if out == src:
        sys.exit(f"{name}: expected cblas text not found")
    open(path, "w", encoding="utf-8", newline="\n").write(out)


def drop_branch(src):
    pat = re.compile(r'[ \t]*if args\.len\(\) > 0u64 && args\[0\] == "cblas" \{\n[ \t]*provide \{ blas\.cblas\.Sys, blas\.cblas\.Live \} \{ return run_all\(\) \}\n[ \t]*\}\n')
    src = pat.sub("", src, count=1)
    return src.replace("    let args = std.os.args()\n    provide { blas.Ref }", "    provide { blas.Ref }", 1).replace(
        "pub fn main() -> u8 needs { std.sys.Stdio, std.sys.Env }", "pub fn main() -> u8 needs { std.sys.Stdio }", 1)


def drop_dep(src):
    return src.replace(', Dep { name: "blas.cblas", source: .Blood, allow_ffi: true }', "", 1)


def drop_locked(src):
    pat = re.compile(r'\n[ \t]*LockedDep \{\n[ \t]*name: "blas\.cblas".*?\n[ \t]*\}', re.S)
    return pat.sub("", src, count=1)


def main():
    edit("main.blood", drop_branch)
    edit("package.blood", drop_dep)
    edit("package.lock", drop_locked)
    print("removed blas.cblas for the Windows build")


if __name__ == "__main__":
    main()
