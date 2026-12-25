#!/usr/bin/env python3
"""External oracle for Blood 0.0.23 pkg/blas, pkg/math and std.f32/std.f64 elementary functions.

All ground truth is computed here, outside Blood:
  * mpmath at 60 decimal digits (about 200 bits) for transcendental and algebraic values,
  * fractions.Fraction for exact rational geometry (ray/AABB slabs, segment distances),
  * exact integer arithmetic on IEEE bit patterns for fma and correctly rounded references.
Blood is driven as a black box through bin/driver (see main.blood), exchanging hex bit patterns.
"""
import json, math, os, random, struct, subprocess, sys
from fractions import Fraction
import mpmath
from mpmath import mp, mpf

mp.dps = 60
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRIVER = os.path.join(HERE, "bin", "driver")
SEED = 20261225

# ---------------------------------------------------------------- bit helpers
def b32(x):  # python float -> f32 bits, round to nearest even; overflow -> inf
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return 0xFF800000 if x < 0 else 0x7F800000

def b64(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]

def f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]

def f64(bits):
    return struct.unpack("<d", struct.pack("<Q", bits & 0xFFFFFFFFFFFFFFFF))[0]

def r32(x):  # round python float to f32 value
    return f32(b32(x))

def hx32(x):
    return format(b32(x), "08x")

def hx64(x):
    return format(b32(x) if isinstance(x, float) and False else b64(x), "016x")

def key32(bits):
    return bits if bits < 0x80000000 else -(bits & 0x7FFFFFFF) - 0  # monotone order, -0 == +0

def key64(bits):
    return bits if bits < 0x8000000000000000 else -(bits & 0x7FFFFFFFFFFFFFFF)

def ulp32(a, b):
    """ULP distance between two f32 bit patterns; None if either is NaN."""
    if (a & 0x7FFFFFFF) > 0x7F800000 or (b & 0x7FFFFFFF) > 0x7F800000:
        return None
    ka = a - 0x100000000 if a & 0x80000000 else a
    kb = b - 0x100000000 if b & 0x80000000 else b
    # map to monotone ordering
    ma = ka if ka >= 0 else (-(a & 0x7FFFFFFF))
    mb = kb if kb >= 0 else (-(b & 0x7FFFFFFF))
    return abs(ma - mb)

def ulp64(a, b):
    if (a & 0x7FFFFFFFFFFFFFFF) > 0x7FF0000000000000 or (b & 0x7FFFFFFFFFFFFFFF) > 0x7FF0000000000000:
        return None
    ma = a if a < 0x8000000000000000 else -(a & 0x7FFFFFFFFFFFFFFF)
    mb = b if b < 0x8000000000000000 else -(b & 0x7FFFFFFFFFFFFFFF)
    return abs(ma - mb)

def isnan32(bits): return (bits & 0x7FFFFFFF) > 0x7F800000
def isnan64(bits): return (bits & 0x7FFFFFFFFFFFFFFF) > 0x7FF0000000000000

def mp_to_ieee_bits(x, p, emin, emax, bias):
    """Correctly round an mpmath real (or inf) to IEEE bits with p significand bits."""
    if mpmath.isinf(x):
        return ((1 << (p - 1 + (emax - emin + 1).bit_length() - 1)) ) and None
    raise NotImplementedError

def round_mp_f64_bits(x):
    if mpmath.isnan(x):
        return 0x7FF8000000000000
    if mpmath.isinf(x):
        return 0xFFF0000000000000 if x < 0 else 0x7FF0000000000000
    neg = x < 0 or (x == 0 and mpmath.sign(x) < 0)
    if x == 0:
        return 0x8000000000000000 if neg else 0
    fr = Fraction(mpmath.libmp.to_rational(x._mpf_)[0], mpmath.libmp.to_rational(x._mpf_)[1]) if False else None
    return _round_fraction_bits(mp_to_fraction(x), 53, -1022, 1023, 11)

def mp_to_fraction(x):
    sign, man, exp, bc = x._mpf_
    fr = Fraction(man) * (Fraction(2) ** exp)
    return -fr if sign else fr

def _round_fraction_bits(fr, p, emin, emax, ebits):
    """Round exact Fraction to IEEE (nearest even). Returns bits."""
    total = p + ebits
    sign = 0
    if fr < 0:
        sign = 1
        fr = -fr
    if fr == 0:
        return sign << (total - 1)
    lg = fr.numerator.bit_length() - fr.denominator.bit_length()
    if lg > emax + 3:
        return (sign << (total - 1)) | (((1 << ebits) - 1) << (p - 1))
    if lg < emin - p - 3:
        return sign << (total - 1)
    # find exponent
    e = fr.numerator.bit_length() - fr.denominator.bit_length()
    while Fraction(2) ** e > fr:
        e -= 1
    while Fraction(2) ** (e + 1) <= fr:
        e += 1
    if e > emax:
        return (sign << (total - 1)) | (((1 << ebits) - 1) << (p - 1))
    if e < emin:
        # subnormal: scale by 2^(emin + p - 1)
        scaled = fr * Fraction(2) ** (-(emin - p + 1))
        q = _rne(scaled)
        if q >= (1 << (p - 1)):
            return (sign << (total - 1)) | (1 << (p - 1))
        return (sign << (total - 1)) | q
    scaled = fr * Fraction(2) ** (p - 1 - e)
    q = _rne(scaled)
    if q >= (1 << p):
        q >>= 1
        e += 1
        if e > emax:
            return (sign << (total - 1)) | (((1 << ebits) - 1) << (p - 1))
    mant = q - (1 << (p - 1))
    return (sign << (total - 1)) | ((e + ((1 << (ebits - 1)) - 1)) << (p - 1)) | mant

def _rne(fr):
    n, d = fr.numerator, fr.denominator
    q, r = divmod(n, d)
    if 2 * r > d or (2 * r == d and q % 2 == 1):
        q += 1
    return q

def round_mpf_bits(x, p, emin, emax, ebits):
    """Correctly rounded IEEE bits of an mpmath real. Handles overflow/underflow before
    converting to Fraction so enormous exponents never materialize."""
    x = mpf(x)
    total = p + ebits
    signbit = 1 << (total - 1)
    if mpmath.isnan(x):
        return (signbit >> 1) | (1 << (p - 2)) | (signbit >> 2)
    neg = x < 0 or (x == 0 and mpmath.sign(x) < 0)
    if mpmath.isinf(x):
        return (signbit if neg else 0) | (((1 << ebits) - 1) << (p - 1))
    if x == 0:
        return signbit if neg else 0
    lg = int(mpmath.floor(mpmath.log(abs(x), 2)))
    if lg > emax + 2:
        return (signbit if neg else 0) | (((1 << ebits) - 1) << (p - 1))
    if lg < emin - p - 2:
        return signbit if neg else 0
    return _round_fraction_bits(mp_to_fraction(x), p, emin, emax, ebits)

def rnd64(x):
    return round_mpf_bits(x, 53, -1022, 1023, 11)

def rnd32(x):
    return round_mpf_bits(x, 24, -126, 127, 8)

def frac_of_f32(bits):
    v = f32(bits)
    if math.isnan(v) or math.isinf(v):
        return None
    return Fraction(v)

def frac_of_f64(bits):
    v = f64(bits)
    if math.isnan(v) or math.isinf(v):
        return None
    return Fraction(v)

# ---------------------------------------------------------------- driver
def run_driver(lines, provider="ref"):
    args = [DRIVER] + (["cblas"] if provider == "cblas" else [])
    inp = "\n".join(lines) + "\n"
    r = subprocess.run(args, input=inp, capture_output=True, text=True, encoding="utf-8", errors="replace")
    r.stdout = r.stdout.replace("\r\n", "\n")
    if r.returncode != 0:
        raise RuntimeError(f"driver exit {r.returncode}: {r.stderr}")
    out = r.stdout.split("\n")
    out = out[:len(lines)]
    if len(out) != len(lines):
        raise RuntimeError(f"driver returned {len(out)} lines for {len(lines)} inputs")
    return out

def parse_out(line):
    t = line.split()
    return t

RESULTS = {}
FAILURES = []

def record(cat, ok, info=None, metric=None, metric_name=None):
    d = RESULTS.setdefault(cat, {"pass": 0, "fail": 0, "max": None, "metric": metric_name})
    if ok:
        d["pass"] += 1
    else:
        d["fail"] += 1
        if info is not None:
            FAILURES.append({"category": cat, **info})
    if metric is not None and math.isfinite(metric):
        if d["max"] is None or metric > d["max"]:
            d["max"] = metric
