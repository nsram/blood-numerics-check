# blood-numerics-check

External oracle checks for Blood `pkg/blas`, `pkg/math`, and the `std.f32` / `std.f64` elementary functions. A small Blood driver (`main.blood`) runs each operation and prints hex bit patterns. Python computes the reference answer outside Blood and compares.

Reference answers come from:

* mpmath at 60 decimal digits for transcendental and algebraic values,
* `fractions.Fraction` for exact rational geometry (ray/AABB slabs, segment distances),
* exact integer arithmetic on IEEE bit patterns for fma and correctly rounded references.

## What it tests

| suite | coverage |
|---|---|
| `pkg/blas` with `blas.Ref` | Level 1, 2, 3 sweeps in the Netlib xblat style, nrm2 scaling, zero alpha/beta and zero dimension corners, extreme scale GEMM, argument validation errors |
| `pkg/blas` with `blas.cblas.Live` | the same cases through OpenBLAS (Linux) or Accelerate (macOS) |
| `pkg/math` | Mat3/Mat4 multiply, transpose, determinant, inverse, look_at, orthographic and perspective projections, quaternions (Euler, axis angle, rotation arc, slerp, nlerp, mul_vec3, to_mat3, to_mat4), ray/AABB intersection, closest points on two segments |
| `std.f32`, `std.f64` | exp, atan, asin, acos, atan2, hypot, fma, rem_euclid, with special values and random inputs across the exponent range |

Findings are split into two tiers:

* **Hard bugs**: wrong special values, errors above 1 ULP, any `pkg/blas` or `pkg/math` failure. On Blood 0.0.23 these are `std.f32.exp` flushing subnormal results to zero, and `Mat3`/`Mat4` determinant returning NaN instead of +/-Inf on f32 overflow.
* **Accuracy tracking**: 1 ULP differences against the correctly rounded result, counted per function. Informational.

## rem_euclid reference

Blood 0.0.26 documents `std.f32.rem_euclid` and `std.f64.rem_euclid` as `x % rhs`, shifted by `rhs.abs()` when negative, and wrapped to `0.0` if that shift rounds up to a finite `rhs.abs()`. The wrap keeps the result inside `0 <= result < |rhs|` for finite `rhs`, because adding `|rhs|` to a small negative remainder can round up to exactly `|rhs|` in floating point. The oracle follows this contract: when the remainder is negative and `rem + |rhs|` rounds to finite `|rhs|`, the expected result is `+0.0`. Blood 0.0.24 and earlier returned `|rhs|` in that case, so those versions show hard bug failures in the `rem_euclid` categories.

## Why these oracles

Blood's internal CI already runs strong external suites for other areas: Wycheproof, Limbo, binsec and ctgrind for crypto, and bsqlite-trust for SQLite. Numerical code has no equivalent external oracle in that CI, so this repo adds one from outside the Blood source tree.

Each oracle follows a published testing practice:

* **Netlib xblat** (the BLAS test programs distributed with the Netlib BLAS, https://www.netlib.org/blas/) sets the pattern for Level 1, 2, 3 sweeps over sizes, strides, leading dimensions, transposes and alpha/beta values, with error bounds scaled by the condition of the computation.
* **tlapack testBLAS** (https://github.com/tlapack/tlapack) adds corner cases such as zero dimensions and zero alpha or beta, which catch scaling shortcuts that skip reading inputs.
* **Reference LAPACK, grading the BLAS** checks backward error, which stays meaningful when inputs are near overflow or underflow. The extreme scale GEMM cases use this measure.
* **BLIS** (https://github.com/flame/blis) tests each kernel against a reference implementation. Here `blas.Ref` and `blas.cblas.Live` run the same generated cases, so a difference between them points at one provider.
* **CORE-MATH** (https://core-math.gitlabpages.inria.fr/) and **MPFR** (https://www.mpfr.org/) check elementary functions against correctly rounded results from high precision arithmetic. The `std.f32` / `std.f64` checks use mpmath the same way and report ULP distance.
* **TestFloat** (https://www.jhauser.us/arithmetic/TestFloat.html) compares floating point results bit for bit, including NaN, infinity, signed zero and subnormals. The driver exchanges hex bit patterns so special values and signed zeros compare exactly.
* **GLM quaternion conventions** (https://github.com/g-truc/glm) store Hamilton quaternions as `(x, y, z, w)`, the layout `pkg/math` uses. The quaternion checks compare rotation angles against mpmath so the sign of `q` and `-q` does not matter.

An external oracle adds value because it computes the expected answer independently of Blood's own implementation and its own test vectors, and because the same inputs run on Linux, macOS and Windows, which shows whether a finding depends on the platform.

## Layout

```
main.blood              driver: reads one operation per stdin line, prints hex results
package.blood           deps: blas, blas.cblas, math (pinned in package.lock)
oracle/common.py        bit helpers, exact rounding, driver process, result recording
oracle/elem.py          std.f32 / std.f64 elementary functions
oracle/blas_*.py        pkg/blas case generators and checkers
oracle/math_*.py        pkg/math matrices, projections, quaternions, geometry
oracle/run_all.py       runs every suite and writes results/
oracle/combine_reports.py  merges per-OS results into one report and one issue draft
.github/workflows/oracle.yml  Linux, macOS, Windows matrix plus combined report
```

The modules under `oracle/` are separate per area and share only `common.py` (driver process, bit conversion, exact rounding, recording). A new area gets its own module with a `run` function that sends driver lines and calls `record`, one new match arm group in `main.blood`, and one call in `run_all.py`. That keeps later additions such as `std.f16`, `std.simd`, `pkg/decimal`, `pkg/rational` and `pkg/kmeans` local to their own files.

## Local run

Needs Blood (Clang 16+), Python 3.9+ and mpmath (`python3 -m pip install mpmath`).

Linux x86-64 (OpenBLAS for `blas.cblas.Live`):

```
sudo apt-get install -y clang libopenblas-dev
mkdir -p /tmp/blaslink
ln -sfn "$(ls /usr/lib/*/libopenblas.so.0 | head -1)" /tmp/blaslink/libopenblas.so
blood pkg fetch
LIBRARY_PATH=/tmp/blaslink blood build math_blas_oracle.main -o bin/driver
blood check
blood lint
python3 oracle/run_all.py
```

macOS 15+ arm64 (Accelerate):

```
blood pkg fetch
blood build math_blas_oracle.main -o bin/driver
blood check
blood lint
python3 oracle/run_all.py
```

Windows x86-64 (experimental in Blood 0.x; needs Clang 16+, lld-link, MSVC Build Tools and the Windows SDK). `blas.cblas` declares link libraries for Linux and macOS only, so first remove that dependency from the working copy, then skip it in the oracle:

```
python oracle/windows_ref_only.py
blood pkg fetch
blood build math_blas_oracle.main -o bin/driver.exe
blood check
blood lint
python oracle/run_all.py --skip-cblas
```

`run_all.py` options:

| option | default |
|---|---|
| `--driver PATH` | `bin/driver`, or `bin/driver.exe` on Windows |
| `--skip-cblas` | off |
| `--blood-version VER` | detected with `blood --version` |
| `--platform NAME` | detected, for example `linux-x86_64` |
| `--out-dir DIR` | `results/` at the repo root |
| `--fail-on-hard-bugs` | off; when set, exit 1 if a hard bug is found |

Outputs in `results/`:

* `summary.json`: Blood version, platform, totals, per suite pass/fail/max metric, hard bugs and accuracy tracking.
* `failures.json`: every failed check with driver input, Blood output, oracle output, ULP and tier.
* `report.md`: per OS report.
* `issue-report.md`: issue draft for the hard bugs, with hex inputs, outputs, ULP errors and reproduction commands.

To combine several per OS result folders locally:

```
python3 oracle/combine_reports.py artifacts --out-dir combined
```

## GitHub Actions

The `Numerics Check` workflow (`.github/workflows/oracle.yml`) runs on pushes to `main`, every Monday at 13:00 UTC, and on manual dispatch. For a manual run, open Actions, choose `Numerics Check`, click Run workflow, and optionally set `blood_version` to `latest` or a version such as `0.0.23`.

* `ubuntu-latest` (Linux x86-64) and `macos-15` (macOS arm64) install Blood with the official `install.sh`, then run `blood pkg update`, `blood pkg fetch`, `blood check`, `blood lint`, `blood build` and the full oracle, including `blas.cblas.Live`.
* `windows-latest` (Windows x86-64) installs Blood with the official `install.ps1`, sets up MSVC and the Windows SDK, runs `python oracle/windows_ref_only.py` to remove the `blas.cblas` dependency (it declares no Windows link libraries), and runs the oracle with `--skip-cblas`. Windows is experimental in Blood 0.x, so this job is allowed to fail without failing the workflow.
* Each job adds its `report.md` to the run summary and uploads `results/` as `oracle-results-linux`, `oracle-results-macos` or `oracle-results-windows`.
* The `Combined Report` job downloads those artifacts and uploads `combined-report.md` and `combined-issue.md` as `oracle-combined-report`. It also adds `combined-report.md` to the run summary.

Hard bugs do not fail the workflow, so the reports are always produced and uploaded.

## Filing an issue

1. Open the workflow run and download the `oracle-combined-report` artifact.
2. Open `combined-issue.md`. It lists each hard bug, the platforms where it reproduces, hex inputs, Blood and oracle outputs, and reproduction commands.
3. Paste the body into a new issue on https://github.com/anomalyco/blood/issues and use the `Title:` line as the issue title.

For a single platform, use `issue-report.md` from that platform's `oracle-results-*` artifact.
