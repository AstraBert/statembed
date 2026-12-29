#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub>=1,<2", "pyarrow==26.0.1"]
# ///

from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

OUT = Path(__file__).resolve().parent / "corpus"
LIMIT = 1000
REVISIONS = {
    "fiqa": "979c07a7cb5ccc6ca009792241fa1250b98055dd",
    "scidocs": "acebceec772628c6679d76d6cff30ad517d17f4e",
    "trec-covid": "7e16fde3016c639c7f856e803f4bab92645562c4",
}


def load_texts(dataset: str) -> list[str]:
    """Return title and text of the first documents, each on one line."""
    path = hf_hub_download(
        f"BeIR/{dataset}",
        "corpus/corpus-00000-of-00001.parquet",
        repo_type="dataset",
        revision=REVISIONS[dataset],
    )
    rows: list[dict[str, str | None]] = pq.read_table(path, columns=["title", "text"]).slice(0, LIMIT).to_pylist()
    return [f"{row['title'] or ''} {row['text'] or ''}".strip().replace("\n", " ") for row in rows]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for dataset in REVISIONS:
        texts = load_texts(dataset)
        path = OUT / f"{dataset}.txt"
        path.write_text("".join(f"{text}\n" for text in texts), encoding="utf-8", newline="")
        print(f"wrote {len(texts)} texts, {path.stat().st_size / 1e6:.2f} MB -> {path}")


if __name__ == "__main__":
    main()
