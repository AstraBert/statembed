#!/usr/bin/env python3
"""Exhaustive token id parity between implementations.

The benchmark corpus only holds a few hundred distinct characters. This check puts every
assigned Unicode character (and a sample of the unassigned and private-use ones) between
letters, adds random sequences of combining marks, and compares token ids only.
Build the implementations first (for example with `run.py`).
"""
import argparse
import random
import subprocess
import sys
import tempfile
import tomllib
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent


def corpus():
    rng = random.Random(1)
    lines = []
    for cp in range(0x110000):
        c = chr(cp)
        category = unicodedata.category(c)
        if cp == 10 or category == "Cs" or (category in ("Cn", "Co") and cp % 97):
            continue
        lines.append(f"a{c}b x{c} {c}y {c}")
    marks = [chr(c) for c in range(0x110000) if unicodedata.combining(chr(c))]
    bases = "aeiouAEIOUncİΣ한각ǅﬁ가é"
    for _ in range(20000):
        lines.append(" ".join(
            rng.choice(bases) + "".join(rng.choice(marks) for _ in range(rng.randint(1, 4))) + rng.choice(bases)
            for _ in range(5)))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--impl", default="blood")
    ap.add_argument("--reference", default="rust-hf")
    ap.add_argument("--model", default=str(HERE.parent / "crates/statembed/testfiles"))
    args = ap.parse_args()
    impls = tomllib.loads((HERE / "impls.toml").read_text())["impls"]

    lines = corpus()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "unicode.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="")
        ids = {}
        for name in (args.reference, args.impl):
            out = Path(tmp) / f"{name}.ids"
            subprocess.run([*impls[name]["cmd"], "--model", args.model, "--corpus", str(path), "--batch", "1024",
                            "--iters", "0", "--warmup", "0", "--out-ids", str(out)],
                           cwd=HERE, check=True, stdout=subprocess.DEVNULL)
            ids[name] = out.read_text().split("\n")[:-1]

    want, got = ids[args.reference], ids[args.impl]
    bad = [i for i in range(min(len(want), len(got))) if want[i] != got[i]]
    print(f"{len(lines)} lines, {len(bad)} differ" + ("" if len(want) == len(got) else f", {len(got)} lines of ids"))
    for i in bad[:8]:
        print(" ", [hex(ord(c)) for c in lines[i][:14]], "\n    want", want[i][:80], "\n    got ", got[i][:80])
    return 1 if bad or len(want) != len(got) else 0


if __name__ == "__main__":
    sys.exit(main())
