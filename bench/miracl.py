#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = ["datasets>=5.1,<6", "huggingface-hub>=1,<2", "statembed-py"]
#
# [tool.uv.sources]
# statembed-py = { path = "../crates/statembed-py" }
# ///

import argparse
import ctypes
import itertools
import json
import os
import statistics
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from statembed_py import StaticEmbedding

HERE = Path(__file__).resolve().parent
BLOOD = HERE.parent / "blood"
LIBRARY = BLOOD / "target" / ("libstatembed.dylib" if sys.platform == "darwin" else "libstatembed.so")
CORPUS = "hf://datasets/miracl/miracl-corpus/miracl-corpus-v1.0-en/*.jsonl.gz"
MODELS = ["minishlab/potion-base-8M", "minishlab/potion-retrieval-32M", "minishlab/potion-multilingual-128M"]

Embedding = list[float]


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[Embedding]: ...


class Rust:
    def __init__(self, model_dir: Path) -> None:
        self.model = StaticEmbedding(str(model_dir), normalize=True)
        self.model.embed_text("warm up")

    def embed(self, texts: list[str]) -> list[Embedding]:
        return self.model.embed_texts(texts, batch_size=len(texts))


class Blood:
    """The Blood library. It serves batches from its own thread, over two pipes."""

    def __init__(self, model_dir: Path) -> None:
        library = ctypes.CDLL(str(LIBRARY))
        serve = library.statembed_serve
        buffer = [ctypes.c_char_p, ctypes.c_size_t]
        serve.argtypes = [*buffer, *buffer, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint8]
        serve.restype = ctypes.c_int32
        model = (model_dir / "model.safetensors").read_bytes()
        tokenizer = (model_dir / "tokenizer.json").read_bytes()
        requests, self.requests = os.pipe()
        self.responses, responses = os.pipe()

        def run() -> None:
            try:
                serve(model, len(model), tokenizer, len(tokenizer), requests, responses, 1)
            finally:
                os.close(responses)  # a failure then shows as end of file

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        self.dim: int = struct.unpack("<I", self._read(4))[0]

    def _read(self, size: int) -> bytearray:
        data = bytearray(size)
        view = memoryview(data)
        done = 0
        while done < size:
            count = os.readv(self.responses, [view[done:]])
            if count == 0:
                raise RuntimeError("the Blood library stopped")
            done += count
        return data

    def _write(self, data: bytes) -> None:
        view = memoryview(data)
        while view:
            view = view[os.write(self.requests, view) :]

    def embed(self, texts: list[str]) -> list[Embedding]:
        encoded = [text.encode() for text in texts]
        parts = [struct.pack("<I", len(encoded))]
        for text in encoded:
            parts += [struct.pack("<I", len(text)), text]
        self._write(b"".join(parts))
        size = len(texts) * self.dim
        floats = (ctypes.c_float * size).from_buffer(self._read(size * 4))
        return [floats[i : i + self.dim] for i in range(0, size, self.dim)]

    def close(self) -> None:
        self._write(struct.pack("<I", 0))
        self.thread.join()


@dataclass
class Timings:
    seconds: list[float] = field(default_factory=list)

    def summary(self, texts: int) -> dict[str, float]:
        cuts = statistics.quantiles(self.seconds, n=100, method="inclusive")
        total = sum(self.seconds)
        return {
            "batches": len(self.seconds),
            "texts": texts,
            "total": total,
            "texts_per_s": texts / total,
            "min": min(self.seconds),
            "p50": cuts[49],
            "p95": cuts[94],
            "p99": cuts[98],
            "max": max(self.seconds),
        }


def stream_texts(offset: int, limit: int) -> Iterator[str]:
    """Stream the English passages. A limit of 0 means all of them."""
    rows = load_dataset("json", data_files=CORPUS, split="train", streaming=True).skip(offset)
    texts = (row["text"] for row in rows)
    return itertools.islice(texts, limit) if limit else texts


def download_model(name: str) -> Path:
    files = [hf_hub_download(name, file) for file in ("model.safetensors", "tokenizer.json")]
    return Path(files[0]).parent


def build_library() -> None:
    blood = Path.home() / ".blood/bin/blood"
    subprocess.run([blood, "build", ".", "--emit", "cdylib", "-o", LIBRARY], cwd=BLOOD, check=True)


def largest_difference(a: list[Embedding], b: list[Embedding]) -> float:
    return max(abs(x - y) for u, v in zip(a, b, strict=True) for x, y in zip(u, v, strict=True))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Embed MIRACL English with statembed in Rust and in Blood.")
    ap.add_argument("--model", choices=MODELS, default=MODELS[0])
    ap.add_argument("--model-dir", type=Path, help="use local files instead of downloading")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="number of passages; 0 means all (about 33 million)")
    ap.add_argument("--check-every", type=int, default=100, help="compare the vectors of every Nth batch")
    ap.add_argument("--output", type=Path, default=HERE.parent / "bench-runs/miracl.json")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    model_dir: Path = args.model_dir or download_model(args.model)
    build_library()
    blood = Blood(model_dir)
    embedders: dict[str, Embedder] = {"rust": Rust(model_dir), "blood": blood}
    timings = {name: Timings() for name in embedders}
    order = list(embedders)
    texts, worst = 0, 0.0
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        results = {name: t.summary(texts) for name, t in timings.items() if len(t.seconds) > 1}
        report = {"model": str(args.model_dir or args.model), "batch": args.batch, "max_abs_diff": worst}
        args.output.write_text(json.dumps({**report, "results": results}, indent=2))

    for number, batch in enumerate(itertools.batched(stream_texts(args.offset, args.limit), args.batch)):
        vectors: dict[str, list[Embedding]] = {}
        order.reverse()  # take turns, so neither always runs first
        for name in order:
            start = time.perf_counter()
            vectors[name] = embedders[name].embed(list(batch))
            timings[name].seconds.append(time.perf_counter() - start)
        texts += len(batch)
        if number % args.check_every == 0:
            worst = max(worst, largest_difference(vectors["rust"], vectors["blood"]))
        if number % 100 == 0:
            save()
            print(f"{texts} passages, max difference {worst:.1e}", file=sys.stderr)

    blood.close()
    save()
    print(args.output.read_text())


if __name__ == "__main__":
    main()
