#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
import argparse
import json
import random
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

import tomllib

HERE = Path(__file__).resolve().parent


def corpus() -> list[str]:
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
        lines.append(
            " ".join(
                rng.choice(bases) + "".join(rng.choice(marks) for _ in range(rng.randint(1, 4))) + rng.choice(bases)
                for _ in range(5)
            )
        )
    # sequences that depend on where grapheme clusters end, which the SentencePiece
    # character map of the multilingual model looks up as a whole
    parts = [
        "a",
        "e",
        "1",
        ".",
        " ",
        "\r",
        "\n",
        "\t",
        "\u0301",
        "\u0327",
        "\u200d",
        "\u200c",
        "\ufe0f",
        "\u20e3",
        "\u1100",
        "\u1161",
        "\u11a8",
        "\uac00",
        "\uac01",
        "\ud7b0",
        "\ud7cb",
        "\u0915",
        "\u0937",
        "\u094d",
        "\u093c",
        "\u093e",
        "\u0903",
        "\u0600",
        "\u0d4e",
        "\U0001f1ee",
        "\U0001f1f9",
        "\U0001f468",
        "\U0001f3fd",
        "\U0001f600",
        "\u00a9",
        "\u2122",
        "\uff76",
        "\uff9e",
        "\ufb01",
        "\u00bd",
        "\u3000",
        "\u2581",
        "\u4e2d",
        "\u0e33",
        "\u0bcd",
    ]
    for _ in range(60000):
        lines.append("".join(rng.choice(parts) for _ in range(rng.randint(1, 24))).replace("\n", " "))
    return lines


def added_token_lines(model: str) -> list[str]:
    """Lines that join the model's added tokens with each other, cut short, and with other text."""
    spec = json.loads((Path(model) / "tokenizer.json").read_text(encoding="utf-8"))
    added = [t["content"] for t in spec.get("added_tokens", [])]
    lines = ["word \u4e2d " * 9000, "a" * 250 + " " + "\u00e9" * 101]
    for a, b, c in zip(added, added[1:], added[2:]):
        lines.append(f"{a}{b} {c}x{b[:-1]}")
        lines.append(f"Ab{b[:-1]}{a}\u0301{b}\u7684{c}")
    return lines


def token_ids(cmd: list[str], model: str, corpus_path: Path, out: Path) -> list[str]:
    subprocess.run(
        [
            *cmd,
            "--model",
            model,
            "--corpus",
            str(corpus_path),
            "--batch",
            "1024",
            "--iters",
            "0",
            "--warmup",
            "0",
            "--out-ids",
            str(out),
        ],
        cwd=HERE,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return out.read_text().split("\n")[:-1]


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare token ids on every assigned Unicode character. Build first.")
    ap.add_argument("--impl", default="blood")
    ap.add_argument("--reference", default="rust-hf")
    ap.add_argument("--model", default=str(HERE.parent / "crates/statembed/testfiles"))
    args = ap.parse_args()
    args.model = str(Path(args.model).resolve())
    impls = tomllib.loads((HERE / "impls.toml").read_text())["impls"]

    lines = corpus() + added_token_lines(args.model)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "unicode.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="")
        want, got = (
            token_ids(impls[name]["cmd"], args.model, path, Path(tmp) / f"{name}.ids")
            for name in (args.reference, args.impl)
        )

    bad = [i for i in range(min(len(want), len(got))) if want[i] != got[i]]
    print(f"{len(lines)} lines, {len(bad)} differ" + ("" if len(want) == len(got) else f", {len(got)} lines of ids"))
    for i in bad[:8]:
        print(" ", [hex(ord(c)) for c in lines[i][:14]], "\n    want", want[i][:80], "\n    got ", got[i][:80])
    return 1 if bad or len(want) != len(got) else 0


if __name__ == "__main__":
    sys.exit(main())
