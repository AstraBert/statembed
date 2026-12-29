#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
import json
import random
import sys
import unicodedata
from pathlib import Path
from typing import Literal

HERE = Path(__file__).resolve().parent
TOKENIZER = HERE.parent / "crates/statembed/testfiles/tokenizer.json"
OUT = HERE / "corpus/mixed.txt"
N_TEXTS = 1500
SEED = 20260101

rng = random.Random(SEED)
vocab = json.loads(TOKENIZER.read_text(encoding="utf-8"))["model"]["vocab"]
words = sorted(t for t in vocab if t.isalpha() and t.isascii() and len(t) > 1)
pieces = sorted(t[2:] for t in vocab if t.startswith("##") and t[2:].isalpha())
puncts = [",", ".", ";", ":", "!", "?", "-", "(", ")", '"', "'", "/"]
accented = {"a": "á à â ä ã å", "e": "é è ê ë", "i": "í ì î ï", "o": "ó ò ô ö õ", "u": "ú ù û ü", "n": "ñ", "c": "ç"}
cjk = "我们的世界很美丽今天天气很好机器学习向量搜索日本語のテキスト한국어문장"
emoji = ["😀", "🚀", "🦀", "👍🏽", "🇮🇹", "❤️", "✨"]


def word() -> str:
    r = rng.random()
    if r < 0.80:
        return rng.choice(words)
    if r < 0.93:  # rare word: stem + pieces, splits into several WordPieces
        return rng.choice(words) + "".join(rng.choice(pieces) for _ in range(rng.randint(1, 3)))
    if r < 0.98:  # gibberish
        return "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(3, 14)))
    return str(rng.randint(0, 10 ** rng.randint(1, 9)))


def accentify(w: str) -> str:
    out = []
    for ch in w:
        if ch in accented and rng.random() < 0.5:
            ch = rng.choice(accented[ch].split())
        out.append(ch)
    s = "".join(out)
    forms: tuple[Literal["NFC", "NFD"], ...] = ("NFC", "NFD")
    return unicodedata.normalize(rng.choice(forms), s)


def case(w: str) -> str:
    r = rng.random()
    return w.upper() if r < 0.08 else w.capitalize() if r < 0.30 else w


def sentence(n: int) -> str:
    toks = []
    for _ in range(n):
        w = case(word())
        if rng.random() < 0.12:
            w += rng.choice(puncts)
        toks.append(w)
    return " ".join(toks)


def text_of_kind(kind: str) -> str:
    if kind == "short":
        return sentence(rng.randint(1, 6))
    if kind == "medium":
        return sentence(rng.randint(8, 40)) + "."
    if kind == "long":
        return sentence(rng.randint(100, 300)) + "."
    if kind == "overlong":
        return sentence(rng.randint(700, 1200))
    if kind == "accents":
        return " ".join(accentify(w) for w in sentence(rng.randint(3, 30)).split())
    if kind == "weird":
        return rng.choice(
            [
                lambda: (
                    sentence(5) + " " + "".join(rng.choice(cjk) for _ in range(rng.randint(2, 12))) + " " + sentence(3)
                ),
                lambda: sentence(4) + " " + " ".join(rng.choice(emoji) for _ in range(rng.randint(1, 4))),
                lambda: "  " + sentence(6).replace(" ", rng.choice(["\t", "   ", " \t "])) + "  ",
                lambda: sentence(4) + "\x00\x07\u200b\ufeff " + sentence(4),
                lambda: (
                    sentence(3) + " https://example.com/" + word() + "?q=" + word() + "&x=" + str(rng.randint(1, 999))
                ),
                lambda: "x" * rng.randint(101, 160) + " " + sentence(4),  # > 100 chars: [UNK]
                lambda: sentence(6).replace(" ", "-"),
                lambda: sentence(3) + "\r " + sentence(3),
                lambda: "İstanbul ÇAĞRI Ünïcödé ǅ ß ﬁnal Ⅻ ① " + sentence(3),
                lambda: "".join(rng.choice(puncts) for _ in range(rng.randint(3, 20))),
            ]
        )()
    raise ValueError(kind)


kinds = ["short"] * 30 + ["medium"] * 38 + ["long"] * 14 + ["overlong"] * 3 + ["accents"] * 6 + ["weird"] * 9
lines = [text_of_kind(rng.choice(kinds)) for _ in range(N_TEXTS)]
lines[0:3] = ["", " ", "\t"]  # empty and whitespace-only inputs
assert not any("\n" in t for t in lines)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="")
print(f"wrote {len(lines)} texts, {OUT.stat().st_size / 1e6:.2f} MB -> {OUT}", file=sys.stderr)
