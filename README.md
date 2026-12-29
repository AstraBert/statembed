# statembed

Fast, lightweight static text embeddings.

`statembed` loads the static embedding models of [MinishLab](https://huggingface.co/minishlab) and produces fixed-length text embeddings via mean-pooling over token-level vectors, with optional L2 normalization. There's no neural network forward pass at inference time (just a lookup-and-average over an embedding matrix) which makes it extremely fast compared to transformer-based embedding models, at some cost to embedding quality.

This repository is a Cargo workspace with two crates:

| Crate | Language | Description |
|-------|----------|--------------|
| [`statembed`](crates/statembed) | Rust | Core library: model loading, tokenization, pooling, normalization. |
| [`statembed-py`](crates/statembed-py) | Python (via [PyO3](https://pyo3.rs)) | Python bindings: embed texts, or pre-tokenized token IDs. |

## New in 2.0

- **MinishLab models only**, with `f32` weights in the [Safetensors](https://github.com/huggingface/safetensors) format. Other models are refused when they are loaded.
- **Own tokenizers** (WordPiece and Unigram), which give the same token ids as Hugging Face `tokenizers`.
- **Parallel batches by default**, with the `rayon` feature.

## How it works

1. **Lazy loading** — the model file is memory-mapped and the tokenizer is loaded on the first embedding call (or on `init()`), then kept in memory.
2. **Mean pooling** — each token ID maps to a row in the embedding matrix; the rows for all tokens in the input are averaged into a single fixed-length vector.
3. **Optional normalization** — when enabled, the resulting vector is L2-normalized.
4. **Decoded table** — the embedding matrix is decoded to a flat `f32` table, either entirely at load time (small models) or row by row the first time a token is seen (large models).

## Rust: `statembed`

```toml
[dependencies]
statembed = "2"
```

```rust
use statembed::StaticEmbedding;

let mut model = StaticEmbedding::from_dir("./my-model", Some(true), None, None)?;
let embedding = model.embed_text("hello world")?;
```

The model directory must contain `model.safetensors` and `tokenizer.json`. Models can also be downloaded directly from the Hugging Face Hub with the `hf-hub` feature. See [`crates/statembed/README.md`](crates/statembed/README.md) for the full feature list (`simd` and `rayon`, on by default, and `hf-hub`) and API details.

## Python: `statembed-py`

```bash
uv add statembed-py
```

```python
from statembed_py import StaticEmbedding

model = StaticEmbedding(model_dir="./my-model")  # must contain model.safetensors and tokenizer.json
embedding = model.embed_text("hello world")
embeddings = model.embed_texts(["hello world", "goodbye world"])
```

If you already tokenize your texts, you can pass token IDs with `embed_tokens` or `embed_tokens_batch`, using the tokenizer library you prefer.

See [`crates/statembed-py/README.md`](crates/statembed-py/README.md) for installation options, building from source, and the full API.

## Development

This is a Cargo workspace (`resolver = "3"`); run standard Cargo commands from the repo root:

```bash
cargo build
cargo test
cargo bench -p statembed   # Criterion benchmarks
```

[`blood/`](blood) is an experimental port of the core to the [Blood](https://blood-lang.org) language (see [`pages/blood.html`](pages/blood.html)). [`bench/`](bench/README.md) compares it with the Rust implementation.

## Benchmarks

`statembed` is compared against [`model2vec-rs`](https://github.com/MinishLab/model2vec-rs) (Rust) and [`model2vec`](https://github.com/MinishLab/model2vec) (Python) on `minishlab/potion-base-8M`, on single texts and on batches, with and without normalization. In our latest runs (MacBook Pro M4) `model2vec` is faster: about twice as fast in Rust, and in Python slightly faster on single short texts and up to 5 times faster on batches. See [`pages/index.html`](pages/index.html) for the full comparison.

```bash
# Rust (Criterion)
cargo bench -p statembed --bench m2vec_benchmark   # model2vec-rs
cargo bench -p statembed --bench embed_benchmark   # statembed

# Python (single uv script, builds statembed-py from this repo)
uv run crates/statembed-py/benches/bench_vs_model2vec.py
```

Results depend on the machine, so run the benchmarks on your own hardware before drawing conclusions. The Rust benchmarks are described in [`crates/statembed/README.md`](crates/statembed/README.md#benchmarks).

## License

MIT
