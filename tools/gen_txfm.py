"""Generates straight-line C++ for the AV1 1D transforms from the butterfly step
lists of the AV1 specification (section 7.13.2).

The inverse transforms follow the specification exactly. Each forward transform
is the transpose of its inverse (the step list run backwards with every step
transposed), so forward and inverse stay matched by construction.

Usage: python tools/gen_txfm.py <spec_dir> <out_header>
The generator checks the step lists against the closed-form DCT / ADST before
writing anything.
"""
import math
import re
import sys
from pathlib import Path


def brev(nbits, x):
    t = 0
    for i in range(nbits):
        t += ((x >> i) & 1) << (nbits - 1 - i)
    return t


# ---------------------------------------------------------------- step lists
# ('B', a, b, angle, flip)   butterfly rotation
# ('H', a, b, flip)          Hadamard rotation
# ('P', idx, sign)           T[i] = sign[i] * old[idx[i]]

def idct_ops(n):
    N = 1 << n
    ops = [('P', [brev(n, i) for i in range(N)], [1] * N)]
    B = lambda a, b, ang, f: ops.append(('B', a, b, ang, f))
    H = lambda a, b, f: ops.append(('H', a, b, f))
    if n == 6:
        for i in range(16):
            B(32 + i, 63 - i, 63 - 4 * brev(4, i), 0)
    if n >= 5:
        for i in range(8):
            B(16 + i, 31 - i, 6 + (brev(3, 7 - i) << 3), 0)
    if n == 6:
        for i in range(16):
            H(32 + i * 2, 33 + i * 2, i & 1)
    if n >= 4:
        for i in range(4):
            B(8 + i, 15 - i, 12 + (brev(2, 3 - i) << 4), 0)
    if n >= 5:
        for i in range(8):
            H(16 + 2 * i, 17 + 2 * i, i & 1)
    if n == 6:
        for i in range(4):
            for j in range(2):
                B(62 - i * 4 - j, 33 + i * 4 + j, 60 - 16 * brev(2, i) + 64 * j, 1)
    if n >= 3:
        for i in range(2):
            B(4 + i, 7 - i, 56 - 32 * i, 0)
    if n >= 4:
        for i in range(4):
            H(8 + 2 * i, 9 + 2 * i, i & 1)
    if n >= 5:
        for i in range(2):
            for j in range(2):
                B(30 - 4 * i - j, 17 + 4 * i + j, 24 + (j << 6) + ((1 - i) << 5), 1)
    if n == 6:
        for i in range(8):
            for j in range(2):
                H(32 + i * 4 + j, 35 + i * 4 - j, i & 1)
    for i in range(2):
        B(2 * i, 2 * i + 1, 32 + 16 * i, 1 - i)
    if n >= 3:
        for i in range(2):
            H(4 + 2 * i, 5 + 2 * i, i)
    if n >= 4:
        for i in range(2):
            B(14 - i, 9 + i, 48 + 64 * i, 1)
    if n >= 5:
        for i in range(4):
            for j in range(2):
                H(16 + 4 * i + j, 19 + 4 * i - j, i & 1)
    if n == 6:
        for i in range(2):
            for j in range(4):
                B(61 - i * 8 - j, 34 + i * 8 + j, 56 - i * 32 + (j >> 1) * 64, 1)
    for i in range(2):
        H(i, 3 - i, 0)
    if n >= 3:
        B(6, 5, 32, 1)
    if n >= 4:
        for i in range(2):
            for j in range(2):
                H(8 + 4 * i + j, 11 + 4 * i - j, i)
    if n >= 5:
        for i in range(4):
            B(29 - i, 18 + i, 48 + (i >> 1) * 64, 1)
    if n == 6:
        for i in range(4):
            for j in range(4):
                H(32 + 8 * i + j, 39 + 8 * i - j, i & 1)
    if n >= 3:
        for i in range(4):
            H(i, 7 - i, 0)
    if n >= 4:
        for i in range(2):
            B(13 - i, 10 + i, 32, 1)
    if n >= 5:
        for i in range(2):
            for j in range(4):
                H(16 + i * 8 + j, 23 + i * 8 - j, i)
    if n == 6:
        for i in range(8):
            B(59 - i, 36 + i, 48 if i < 4 else 112, 1)
    if n >= 4:
        for i in range(8):
            H(i, 15 - i, 0)
    if n >= 5:
        for i in range(4):
            B(27 - i, 20 + i, 32, 1)
    if n == 6:
        for i in range(8):
            H(32 + i, 47 - i, 0)
            H(48 + i, 63 - i, 1)
    if n >= 5:
        for i in range(16):
            H(i, 31 - i, 0)
    if n == 6:
        for i in range(8):
            B(55 - i, 40 + i, 32, 1)
    if n == 6:
        for i in range(32):
            H(i, 63 - i, 0)
    return ops


def adst_in_perm(n):
    n0 = 1 << n
    return ('P', [(i - 1) if (i & 1) else (n0 - i - 1) for i in range(n0)], [1] * n0)


def adst_out_perm(n):
    n0 = 1 << n
    idx, sign = [], []
    for i in range(n0):
        a = (i >> 3) & 1
        b = ((i >> 2) & 1) ^ ((i >> 3) & 1)
        c = ((i >> 1) & 1) ^ ((i >> 2) & 1)
        d = (i & 1) ^ ((i >> 1) & 1)
        idx.append(((d << 3) | (c << 2) | (b << 1) | a) >> (4 - n))
        sign.append(-1 if (i & 1) else 1)
    return ('P', idx, sign)


def iadst8_ops():
    ops = [adst_in_perm(3)]
    B = lambda a, b, ang, f: ops.append(('B', a, b, ang, f))
    H = lambda a, b, f: ops.append(('H', a, b, f))
    for i in range(4):
        B(2 * i, 2 * i + 1, 60 - 16 * i, 1)
    for i in range(4):
        H(i, 4 + i, 0)
    for i in range(2):
        B(4 + 3 * i, 5 + i, 48 - 32 * i, 1)
    for i in range(2):
        for j in range(2):
            H(4 * j + i, 2 + 4 * j + i, 0)
    for i in range(2):
        B(2 + 4 * i, 3 + 4 * i, 32, 1)
    ops.append(adst_out_perm(3))
    return ops


def iadst16_ops():
    ops = [adst_in_perm(4)]
    B = lambda a, b, ang, f: ops.append(('B', a, b, ang, f))
    H = lambda a, b, f: ops.append(('H', a, b, f))
    for i in range(8):
        B(2 * i, 2 * i + 1, 62 - 8 * i, 1)
    for i in range(8):
        H(i, 8 + i, 0)
    for i in range(2):
        B(8 + 2 * i, 9 + 2 * i, 56 - 32 * i, 1)
        B(13 + 2 * i, 12 + 2 * i, 8 + 32 * i, 1)
    for i in range(4):
        for j in range(2):
            H(8 * j + i, 4 + 8 * j + i, 0)
    for i in range(2):
        for j in range(2):
            B(4 + 8 * j + 3 * i, 5 + 8 * j + i, 48 - 32 * i, 1)
    for i in range(2):
        for j in range(4):
            H(4 * j + i, 2 + 4 * j + i, 0)
    for i in range(4):
        B(2 + 4 * i, 3 + 4 * i, 32, 1)
    ops.append(adst_out_perm(4))
    return ops


# ------------------------------------------------------------- trigonometry

def load_cos_table(spec_dir):
    text = (Path(spec_dir) / "08.decoding.process.md").read_text(encoding="utf-8")
    m = re.search(r"Cos128_Lookup\[ 65 \] = \{(.*?)\}", text, re.S)
    table = [int(v) for v in re.findall(r"\d+", m.group(1))]
    assert len(table) == 65
    for i, v in enumerate(table):
        assert v == round(4096 * math.cos(i * math.pi / 128)), (i, v)
    return table


def cos128(table, angle):
    a = angle & 255
    if a <= 64:
        return table[a]
    if a <= 128:
        return -table[128 - a]
    if a <= 192:
        return -table[a - 128]
    return table[256 - a]


def sin128(table, angle):
    return cos128(table, angle - 64)


# ------------------------------------------------------ floating point model

def run_float(ops, vec, forward):
    """Applies the step list (inverse) or its transpose (forward) in floats."""
    T = list(vec)
    seq = reversed(ops) if forward else ops
    for op in seq:
        if op[0] == 'P':
            _, idx, sign = op
            old = list(T)
            if not forward:
                T = [sign[i] * old[idx[i]] for i in range(len(T))]
            else:
                for i in range(len(T)):
                    T[idx[i]] = sign[i] * old[i]
        elif op[0] == 'B':
            _, a, b, ang, flip = op
            c = math.cos(ang * math.pi / 128)
            s = math.sin(ang * math.pi / 128)
            if not forward:
                x = T[a] * c - T[b] * s
                y = T[a] * s + T[b] * c
                T[a], T[b] = (y, x) if flip else (x, y)
            else:
                u, v = (T[b], T[a]) if flip else (T[a], T[b])
                T[a] = u * c + v * s
                T[b] = -u * s + v * c
        else:
            _, a, b, flip = op
            if flip:
                a, b = b, a
            x, y = T[a], T[b]
            T[a], T[b] = x + y, x - y
    return T


def matrix(ops, N, forward):
    cols = [run_float(ops, [1.0 if i == k else 0.0 for i in range(N)], forward)
            for k in range(N)]
    return [[cols[k][i] for k in range(N)] for i in range(N)]  # [out][in]


def selfcheck(name, ops, N, closed_form):
    inv = matrix(ops, N, False)
    fwd = matrix(ops, N, True)
    err = 0.0
    for i in range(N):
        for k in range(N):
            err = max(err, abs(inv[i][k] - closed_form(i, k, N)))
            err = max(err, abs(fwd[k][i] - inv[i][k]))
    if err > 1e-9:
        raise SystemExit(f"{name}: step list does not match closed form (err {err})")


def dct_closed(i, k, N):
    # inverse DCT (DCT-III) with gain sqrt(N/2): out[i] from coefficient k
    g = math.sqrt(0.5) if k == 0 else 1.0
    return g * math.cos((2 * i + 1) * k * math.pi / (2 * N))


def adst_closed(i, k, N):
    return math.sin((2 * i + 1) * (2 * k + 1) * math.pi / (4 * N))


# ------------------------------------------------------------ code emission

def emit_inverse(name, ops, N, table, out):
    out.append(f"AV1C_HD void {name}(int32_t* T, int r) {{")
    out.append("  const int32_t lo = -(1 << (r - 1)), hi = (1 << (r - 1)) - 1;")
    out.append("  int32_t x, y;")
    for op in ops:
        if op[0] == 'P':
            emit_perm(op, N, False, out)
        elif op[0] == 'B':
            _, a, b, ang, flip = op
            c, s = cos128(table, ang), sin128(table, ang)
            out.append(f"  x = T[{a}] * {c} - T[{b}] * {s}; y = T[{a}] * {s} + T[{b}] * {c};")
            ta, tb = (b, a) if flip else (a, b)
            out.append(f"  T[{ta}] = av1c_round2(x, 12); T[{tb}] = av1c_round2(y, 12);")
            out.append(f"  AV1C_TXFM_RANGE(T[{a}], lo, hi); AV1C_TXFM_RANGE(T[{b}], lo, hi);")
        else:
            _, a, b, flip = op
            if flip:
                a, b = b, a
            out.append(f"  x = T[{a}]; y = T[{b}]; T[{a}] = av1c_clamp(x + y, lo, hi);"
                       f" T[{b}] = av1c_clamp(x - y, lo, hi);")
    out.append("}")
    out.append("")


def emit_forward(name, ops, N, table, out):
    out.append(f"AV1C_HD void {name}(int32_t* T) {{")
    out.append("  int64_t u, v; int32_t x, y;")
    for op in reversed(ops):
        if op[0] == 'P':
            emit_perm(op, N, True, out)
        elif op[0] == 'B':
            _, a, b, ang, flip = op
            c, s = cos128(table, ang), sin128(table, ang)
            ua, va = (b, a) if flip else (a, b)
            out.append(f"  u = T[{ua}]; v = T[{va}];")
            out.append(f"  T[{a}] = (int32_t)av1c_round2_64(u * {c} + v * {s}, 12);"
                       f" T[{b}] = (int32_t)av1c_round2_64(v * {c} - u * {s}, 12);")
        else:
            _, a, b, flip = op
            if flip:
                a, b = b, a
            out.append(f"  x = T[{a}]; y = T[{b}]; T[{a}] = x + y; T[{b}] = x - y;")
    out.append("}")
    out.append("")


def emit_perm(op, N, forward, out):
    _, idx, sign = op
    if all(idx[i] == i and sign[i] == 1 for i in range(N)):
        return
    out.append("  {")
    out.append(f"    int32_t c[{N}];")
    out.append(f"    for (int i = 0; i < {N}; i++) c[i] = T[i];")
    for i in range(N):
        neg = "-" if sign[i] < 0 else ""
        if not forward:
            if idx[i] != i or sign[i] < 0:
                out.append(f"    T[{i}] = {neg}c[{idx[i]}];")
        else:
            if idx[i] != i or sign[i] < 0:
                out.append(f"    T[{idx[i]}] = {neg}c[{i}];")
    out.append("  }")


# ------------------------------------------------------------ AVX2 emission
#
# The same step lists on vectors of eight 32-bit lanes, one line of a 2D
# transform to a lane. The inverse is the scalar code lane by lane. The
# forward transform keeps its products in 32 bits where the scalar code uses
# 64: every value in the network is at most N times the largest input, which
# src/av1/txfm_avx2.h keeps small enough for the sums of two products to fit.

def emit_perm_v(op, N, forward, out):
    _, idx, sign = op
    if all(idx[i] == i and sign[i] == 1 for i in range(N)):
        return
    out.append("  {")
    out.append(f"    __m256i c[{N}];")
    out.append(f"    for (int i = 0; i < {N}; i++) c[i] = T[i];")
    for i in range(N):
        if idx[i] == i and sign[i] > 0:
            continue
        src, dst = (idx[i], i) if not forward else (i, idx[i])
        val = f"c[{src}]" if sign[i] > 0 else f"_mm256_sub_epi32(_mm256_setzero_si256(), c[{src}])"
        out.append(f"    T[{dst}] = {val};")
    out.append("  }")


def k(v):
    return f"_mm256_set1_epi32({v})"


def emit_inverse_v(name, ops, N, table, out):
    out.append(f"static inline void {name}(__m256i* T, int r) {{")
    out.append("  const __m256i lo = _mm256_set1_epi32(-(1 << (r - 1))), hi = _mm256_set1_epi32((1 << (r - 1)) - 1);")
    out.append("  const __m256i rnd = _mm256_set1_epi32(2048);")
    out.append("  __m256i x, y;")
    for op in ops:
        if op[0] == 'P':
            emit_perm_v(op, N, False, out)
        elif op[0] == 'B':
            _, a, b, ang, flip = op
            c, s = cos128(table, ang), sin128(table, ang)
            out.append(f"  x = _mm256_sub_epi32(_mm256_mullo_epi32(T[{a}], {k(c)}), _mm256_mullo_epi32(T[{b}], {k(s)}));"
                       f" y = _mm256_add_epi32(_mm256_mullo_epi32(T[{a}], {k(s)}), _mm256_mullo_epi32(T[{b}], {k(c)}));")
            ta, tb = (b, a) if flip else (a, b)
            out.append(f"  T[{ta}] = _mm256_srai_epi32(_mm256_add_epi32(x, rnd), 12);"
                       f" T[{tb}] = _mm256_srai_epi32(_mm256_add_epi32(y, rnd), 12);")
        else:
            _, a, b, flip = op
            if flip:
                a, b = b, a
            out.append(f"  x = T[{a}]; y = T[{b}];"
                       f" T[{a}] = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(x, y), lo), hi);"
                       f" T[{b}] = _mm256_min_epi32(_mm256_max_epi32(_mm256_sub_epi32(x, y), lo), hi);")
    out.append("}")
    out.append("")


def emit_forward_v(name, ops, N, table, out):
    out.append(f"static inline void {name}(__m256i* T) {{")
    out.append("  const __m256i rnd = _mm256_set1_epi32(2048);")
    out.append("  __m256i u, v, x, y;")
    for op in reversed(ops):
        if op[0] == 'P':
            emit_perm_v(op, N, True, out)
        elif op[0] == 'B':
            _, a, b, ang, flip = op
            c, s = cos128(table, ang), sin128(table, ang)
            ua, va = (b, a) if flip else (a, b)
            out.append(f"  u = T[{ua}]; v = T[{va}];")
            out.append(f"  T[{a}] = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(u, {k(c)}), _mm256_mullo_epi32(v, {k(s)})), rnd), 12);"
                       f" T[{b}] = _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(_mm256_mullo_epi32(v, {k(c)}), _mm256_mullo_epi32(u, {k(s)})), rnd), 12);")
        else:
            _, a, b, flip = op
            if flip:
                a, b = b, a
            out.append(f"  x = T[{a}]; y = T[{b}]; T[{a}] = _mm256_add_epi32(x, y); T[{b}] = _mm256_sub_epi32(x, y);")
    out.append("}")
    out.append("")


IDENTITY_RE = re.compile(
    r"##### Inverse identity transform (\d+) process.*?~~~~~ c\s*\n(.*?)\n~~~~~", re.S)


def load_identity(spec_dir):
    """The scaling of the inverse identity transforms (sections 7.13.2.11 to
    7.13.2.14): {N: (multiplier, shift)} with T[i] = Round2(T[i] * m, shift)."""
    text = (Path(spec_dir) / "08.decoding.process.md").read_text(encoding="utf-8")
    out = {}
    for m in IDENTITY_RE.finditer(text):
        n, line = int(m.group(1)), " ".join(m.group(2).split())
        r = re.fullmatch(r"T\[ i \] = Round2\( T\[ i \] \* (\d+), (\d+) \)", line)
        s = re.fullmatch(r"T\[ i \] = T\[ i \] \* (\d+)", line)
        if r:
            out[n] = (int(r.group(1)), int(r.group(2)))
        elif s:
            out[n] = (int(s.group(1)), 0)
        else:
            raise SystemExit(f"identity{n}: unexpected text {line!r}")
    if sorted(out) != [4, 8, 16, 32]:
        raise SystemExit(f"identity transforms found: {sorted(out)}")
    for n, (mul, shift) in out.items():
        # The gain of the identity is that of the DCT and the ADST: sqrt(N / 2).
        if abs(mul / (1 << shift) - math.sqrt(n / 2)) > 1e-3:
            raise SystemExit(f"identity{n}: gain {mul / (1 << shift)}")
    return out


def emit_identity(N, mul, shift, out):
    # The identity is its own transpose: the forward transform is the same.
    expr = f"av1c_round2(T[i] * {mul}, {shift})" if shift else f"T[i] * {mul}"
    for name in (f"av1c_iidentity{N}", f"av1c_fidentity{N}"):
        out.append(f"AV1C_HD void {name}(int32_t* T) {{")
        out.append(f"  for (int i = 0; i < {N}; i++) T[i] = {expr};")
        out.append("}")
        out.append("")


def main():
    spec_dir, out_path = sys.argv[1], Path(sys.argv[2])
    table = load_cos_table(spec_dir)
    out = [
        "// Generated by tools/gen_txfm.py from the butterfly step lists of the AV1",
        "// specification (section 7.13.2). Do not edit by hand.",
        "// Included by src/av1/txfm.h, which defines the helper macros.",
        "",
    ]
    for n in range(2, 7):
        N = 1 << n
        ops = idct_ops(n)
        selfcheck(f"dct{N}", ops, N, dct_closed)
        emit_inverse(f"av1c_idct{N}", ops, N, table, out)
        emit_forward(f"av1c_fdct{N}", ops, N, table, out)
    for N, ops in ((8, iadst8_ops()), (16, iadst16_ops())):
        selfcheck(f"adst{N}", ops, N, adst_closed)
        emit_inverse(f"av1c_iadst{N}", ops, N, table, out)
        emit_forward(f"av1c_fadst{N}", ops, N, table, out)
    for N, (mul, shift) in sorted(load_identity(spec_dir).items()):
        emit_identity(N, mul, shift, out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {out_path}")
    # The same kernels on AVX2 vectors, for the CPU paths (src/av1/txfm_avx2.h).
    vec = [
        "// Generated by tools/gen_txfm.py: the 1D transforms of av1c_txfm_gen.h on",
        "// vectors of eight lanes. Do not edit by hand.",
        "",
    ]
    for n in range(3, 7):
        N = 1 << n
        ops = idct_ops(n)
        emit_inverse_v(f"av1c_idct{N}_v", ops, N, table, vec)
        emit_forward_v(f"av1c_fdct{N}_v", ops, N, table, vec)
    for N, ops in ((8, iadst8_ops()), (16, iadst16_ops())):
        emit_inverse_v(f"av1c_iadst{N}_v", ops, N, table, vec)
        emit_forward_v(f"av1c_fadst{N}_v", ops, N, table, vec)
    vec_path = out_path.with_name("av1c_txfm_avx2_gen.h")
    vec_path.write_text("\n".join(vec), encoding="utf-8")
    print(f"wrote {vec_path}")


if __name__ == "__main__":
    main()
