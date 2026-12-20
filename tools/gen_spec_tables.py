"""Extracts the large numeric lookup tables from the AV1 specification sources
(third_party/av1-spec/*.md) and writes them as a C++ header.

Default CDF tables are converted to the inverse form used by the entropy coder
(32768 - cdf), keeping the trailing adaptation counter.

Usage: python tools/gen_spec_tables.py <spec_dir> <out_header>
"""
import re
import sys
from pathlib import Path

# Tables to emit. Anything else in the spec is either small enough to be
# written by hand or not used by the encoder.
WANTED = [
    r"Default_Scan_\d+x\d+", r"Mrow_Scan_\d+x\d+", r"Mcol_Scan_\d+x\d+",
    r"Default_\w+_Cdf",
    r"Dc_Qlookup", r"Ac_Qlookup",
    r"Sm_Weights_Tx_\d+x\d+", r"Dr_Intra_Derivative",
    r"Sig_Ref_Diff_Offset", r"Coeff_Base_Ctx_Offset",
    r"Mag_Ref_Offset_With_Tx_Class",
    r"Cdef_Uv_Dir", r"Cdef_Directions",
    r"Subpel_Filters", r"Cos128_Lookup",
    # CDEF
    r"Div_Table", r"Cdef_Pri_Taps", r"Cdef_Sec_Taps",
    # Intra blocks in inter frames.
    r"Size_Group", r"Max_Tx_Depth",
    # Compound blocks.
    r"Compound_Mode_Ctx_Map",
    # The motion field.
    r"Div_Mult",
    # Loop restoration.
    r"Sgr_Params", r"Wiener_Taps_(?:Min|Max|K|Mid)", r"Sgrproj_Xqd_(?:Min|Max|Mid)",
    # Transform types (written with the names of 03.symbols.md).
    r"Tx_Type_In_Set_Inter", r"Tx_Type_In_Set_Intra",
    r"Tx_Type_Inter_Inv_Set\d", r"Tx_Type_Intra_Inv_Set\d",
    r"Coeff_Base_Pos_Ctx_Offset",
    # Overlapped motion compensation.
    r"Obmc_Mask_\d+",
    # Masked compound prediction.
    r"Wedge_Master_\w+",
    # Recursive intra prediction (filter-intra).
    r"Intra_Filter_Taps",
]
# Tables emitted as constexpr: device code may only read a table of the host
# through a constexpr function that is evaluated at compile time.
CONSTEXPR_RE = re.compile(r"^(?:Cdef_\w+|Div_Table|Sgr_Params|Wiener_Taps_\w+|Sgrproj_Xqd_\w+)$")
WANTED_RE = re.compile(r"^(?:" + "|".join(WANTED) + r")$")

# Tables that code running in CUDA kernels reads too (intra prediction of the
# intra blocks in inter frames). A kernel cannot read a host variable, so
# each of these is also emitted as a function spec::hd::Name() that returns a
# table of its own; a table of several dimensions comes back as its first
# element, the rest following in row-major order.
DEVICE = [r"Sm_Weights_Tx_\d+x\d+", r"Dr_Intra_Derivative",
          # Inter prediction (interpolation filters).
          r"Subpel_Filters"]
DEVICE_RE = re.compile(r"^(?:" + "|".join(DEVICE) + r")$")

HEAD_RE = re.compile(r"^([A-Z][A-Za-z0-9_]*)\s*((?:\[[^\]]*\]\s*)+)=\s*(\{.*)?$")
TOKEN_RE = re.compile(r"\{|\}|-?\d+")


def find_tables(text):
    """Yields (name, body_text) for every `Name[..] = { ... }` block."""
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        m = HEAD_RE.match(lines[i].strip())
        if not m:
            i += 1
            continue
        name = m.group(1)
        depth = 0
        body = []
        started = False
        j = i
        first = m.group(3) or ""
        while j < len(lines):
            line = first if j == i else lines[j]
            line = line.split("//")[0]
            depth += line.count("{") - line.count("}")
            started = started or "{" in line
            body.append(line)
            if started and depth == 0:
                break
            j += 1
        yield name, "\n".join(body)
        i = j + 1


SYMBOL_RE = re.compile(r"^\|\s*`([A-Z][A-Z0-9_]*)`\s*\|\s*(-?\d+)\s*\|")
NAME_RE = re.compile(r"\b[A-Z][A-Z0-9_]*\b")


def load_symbols(spec_dir):
    """The named constants of the specification (03.symbols.md)."""
    symbols = {}
    for line in (spec_dir / "03.symbols.md").read_text(encoding="utf-8").split("\n"):
        m = SYMBOL_RE.match(line.strip())
        if m:
            symbols[m.group(1)] = int(m.group(2))
    return symbols


def parse(body, symbols=None):
    """Parses nested braces of integers into nested lists."""
    # Some tables write values with the names of constants, or as sums of them.
    if symbols:
        body = NAME_RE.sub(lambda m: str(symbols.get(m.group(0), m.group(0))), body)
        body = re.sub(r"(\d+)\s*\+\s*(\d+)",
                      lambda m: str(int(m.group(1)) + int(m.group(2))), body)
    # Some tables write values as products, e.g. "128 * 125".
    body = re.sub(r"(\d+)\s*\*\s*(\d+)",
                  lambda m: str(int(m.group(1)) * int(m.group(2))), body)
    leftover = re.sub(r"[\s,{}]|-?\d+", "", body)
    if leftover:
        raise ValueError(f"unparsed text in table: {leftover[:40]!r}")
    stack = [[]]
    for tok in TOKEN_RE.findall(body):
        if tok == "{":
            stack.append([])
        elif tok == "}":
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(int(tok))
    if len(stack) != 1 or len(stack[0]) != 1:
        raise ValueError("unbalanced braces")
    return stack[0][0]


def dims_of(node):
    dims = []
    while isinstance(node, list):
        dims.append(len(node))
        node = node[0]
    return dims


def check_rect(node, dims, name):
    if not dims:
        if isinstance(node, list):
            raise ValueError(f"{name}: ragged table")
        return
    if not isinstance(node, list) or len(node) != dims[0]:
        raise ValueError(f"{name}: ragged table")
    for child in node:
        check_rect(child, dims[1:], name)


def to_icdf(node):
    if isinstance(node[0], list):
        return [to_icdf(c) for c in node]
    # node = [c0, ..., c(N-2), 32768, counter]
    if node[-2] != 32768 or node[-1] != 0:
        raise ValueError(f"unexpected cdf row {node}")
    return [32768 - v for v in node[:-1]] + [0]


def flat(node):
    if isinstance(node, list):
        for c in node:
            yield from flat(c)
    else:
        yield node


def emit(node, indent, out):
    pad = "  " * indent
    if isinstance(node[0], list):
        out.append(pad + "{")
        for c in node:
            emit(c, indent + 1, out)
        out.append(pad + "},")
    else:
        row = ", ".join(str(v) for v in node)
        # wrap long rows
        words = row.split(" ")
        line = pad + "{"
        for w in words:
            if len(line) + len(w) + 1 > 100:
                out.append(line)
                line = pad + " "
            line += " " + w
        out.append(line + " },")


def main():
    spec_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    tables = {}
    symbols = load_symbols(spec_dir)
    for md in sorted(spec_dir.glob("*.md")):
        for name, body in find_tables(md.read_text(encoding="utf-8")):
            if WANTED_RE.match(name) and name not in tables:
                tables[name] = parse(body, symbols)

    out = [
        "// Generated by tools/gen_spec_tables.py from the AV1 Bitstream & Decoding",
        "// Process Specification (third_party/av1-spec). Do not edit by hand.",
        "// CDF tables are stored inverted (32768 - cdf) with the adaptation",
        "// counter as the last element of each row.",
        "#pragma once",
        "#include <cstdint>",
        "",
        "namespace av1c {",
        "namespace spec {",
        "",
    ]
    device = []
    for name in sorted(tables):
        node = tables[name]
        dims = dims_of(node)
        check_rect(node, dims, name)
        if name.endswith("_Cdf"):
            node = to_icdf(node)
        vals = list(flat(node))
        lo, hi = min(vals), max(vals)
        if lo < 0:
            ctype = "int8_t" if lo >= -128 and hi <= 127 else "int16_t"
        else:
            ctype = "uint8_t" if hi <= 255 else "uint16_t"
        decl = "".join(f"[{d}]" for d in dims)
        storage = "constexpr" if CONSTEXPR_RE.match(name) else "static const"
        out.append(f"{storage} {ctype} {name}{decl} =")
        body = []
        emit(node, 0, body)
        body[-1] = body[-1].rstrip(",") + ";"
        out.extend(body)
        out.append("")
        if DEVICE_RE.match(name):
            device += [f"AV1C_SPEC_HD const {ctype}* {name}() {{",
                       f"  static const {ctype} t{decl} ="]
            device += ["  " + line for line in body]
            device += ["  return t;" if len(dims) == 1 else "  return &t" + "[0]" * len(dims) + ";", "}", ""]
    out += [
        "// Tables that code running in CUDA kernels reads too: a kernel cannot read",
        "// a host variable, so each is a function that returns a table of its own.",
        "#ifdef __CUDACC__",
        "#define AV1C_SPEC_HD __host__ __device__ inline",
        "#else",
        "#define AV1C_SPEC_HD inline",
        "#endif",
        "namespace hd {",
        "",
    ] + device + ["}  // namespace hd", "#undef AV1C_SPEC_HD", ""]
    out += ["}  // namespace spec", "}  // namespace av1c", ""]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {len(tables)} tables to {out_path}")
    missing = [w for w in WANTED if not any(re.fullmatch(w, n) for n in tables)]
    if missing:
        print("patterns with no table:", missing)


if __name__ == "__main__":
    main()
