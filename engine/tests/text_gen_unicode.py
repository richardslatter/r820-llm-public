#!/usr/bin/env python3
"""Writes src/text_unicode.h: the general categories the pre-tokenizer asks for, Unicode 15.1.

The old engine's tables are 15.1; characters that 16.0 added stay "other" so that token ids do not change.
"""
import os, unicodedata
NEW16 = [(0x897, 0x897), (0x1b4e, 0x1b4f), (0x1b7f, 0x1b7f), (0x1c89, 0x1c8a), (0x2427, 0x2429), (0x31e4, 0x31e5), (0xa7cb, 0xa7cd),
         (0xa7da, 0xa7dc), (0x105c0, 0x105f3), (0x10d40, 0x10d65), (0x10d69, 0x10d85), (0x10d8e, 0x10d8f), (0x10ec2, 0x10ec4), (0x10efc, 0x10efc),
         (0x11380, 0x113e2), (0x116d0, 0x116e3), (0x11bc0, 0x11be1), (0x11bf0, 0x11bf9), (0x11f5a, 0x11f5a), (0x13460, 0x143fa), (0x16100, 0x16139),
         (0x16d40, 0x16d79), (0x18cff, 0x18cff), (0x1cc00, 0x1ccf9), (0x1cd00, 0x1ceb3), (0x1e5d0, 0x1e5fa), (0x1e5ff, 0x1e5ff), (0x1f8b2, 0x1f8bb),
         (0x1f8c0, 0x1f8c1), (0x1fa89, 0x1fa89), (0x1fa8f, 0x1fa8f), (0x1fabe, 0x1fabe), (0x1fac6, 0x1fac6), (0x1fadc, 0x1fadc), (0x1fadf, 0x1fadf),
         (0x1fae9, 0x1fae9), (0x1fbcb, 0x1fbef)]
WS = {9, 10, 11, 12, 13, 32, 0x85, 0xa0, 0x1680, *range(0x2000, 0x200b), 0x2028, 0x2029, 0x202f, 0x205f, 0x3000}
CLS = {"N": 2, "L": 3, "M": 4, "P": 5, "S": 6}
assert unicodedata.unidata_version == "16.0.0"

def cls(c):
    if c in WS: return 1
    if any(a <= c <= b for a, b in NEW16): return 0
    return CLS.get(unicodedata.category(chr(c))[0], 0)

runs, prev = [], None
for c in range(0x110000):
    k = cls(c)
    if k != prev: runs.append(c << 3 | k); prev = k
out = "#pragma once\n// Written by tests/text_gen_unicode.py: runs of code points of one class, first << 3 | class.\n// 0 other, 1 white space, 2 N, 3 L, 4 M, 5 P, 6 S (Unicode 15.1)\n#include <cstdint>\n\nnamespace rx {\ninline constexpr uint32_t unicode_runs[] = {\n"
line = "   "
for r in runs:
    s = " %d," % r
    if len(line) + len(s) > 150: out += line + "\n"; line = "   "
    line += s
out += line + "\n};\n} // namespace rx\n"
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../src/text_unicode.h"), "w").write(out)
print(len(runs), "runs")
