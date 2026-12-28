# statembed

Fast, lightweight static text embeddings for Rust.

`statembed` loads the static embedding models of [MinishLab](https://huggingface.co/minishlab) and embeds texts with them. Embeddings are produced via mean-pooling over token-level vectors and can optionally be L2-normalized.

## Supported models

The weights must be `f32`, in the [Safetensors](https://github.com/huggingface/safetensors) format. `statembed` has its own implementation of two tokenizers, which gives the same token ids as Hugging Face [`tokenizers`](https://github.com/huggingface/tokenizers):

| Tokenizer | Models |
|-----------|--------|
| `BertNormalizer`, `BertPreTokenizer`, `WordPiece` | `potion-base-8M`, `potion-base-32M`, `potion-retrieval-32M`, `blink-8M` |
| The same with added tokens and `FixedLength` | `blink-multilingual-64M` |
| SentencePiece character map, `Metaspace`, `Unigram` | `potion-multilingual-128M` |

A model with another weight type or tokenizer is refused when it is loaded.

## Features

| Feature | Default | Description |
|---------|---------|--------------|
| `simd` | ✅ | Uses SIMD instructions (via `wide`) to accumulate and divide token vectors. |
| `hf-hub` | ❌ | Enables downloading models directly from the Hugging Face Hub. |
| `rayon` | ✅ | Tokenizes and pools the sequences of each batch in parallel. Without it, they are processed one after the other. |



## Quick Start

Add `statembed` to your `Cargo.toml`:

```toml
[dependencies]
statembed = "0.1"
```

### Load from a local directory

```rust
use statembed::StaticEmbedding;

let mut model = StaticEmbedding::from_dir("./my-model", Some(true), None, None)?;
let embedding = model.embed_text("hello world")?;
```

The arguments after the path are `normalize`, `fallback_truncation_length` (used when the tokenizer sets no truncation, defaults to 512) and `eager_loading_threshold` (see [How It Works](#how-it-works)).

The directory must contain:

- `model.safetensors` — the embedding tensor
- `tokenizer.json` — the tokenizer

### Embed a batch of texts

```rust
let embeddings = model.embed_texts(&["hello world", "goodbye world"], None)?;
```

The second argument is the batch size (defaults to 16). Embeddings are returned in the same order as the texts.

### Download from Hugging Face Hub

Enable the `hf-hub` feature:

```toml
[dependencies]
statembed = { version = "0.1", features = ["hf-hub"] }
```

```rust
use statembed::StaticEmbedding;

let mut model = StaticEmbedding::from_hf_hub("minishlab/potion-base-8M", Some(true), false, None, None).await?;
let embedding = model.embed_text("hello world")?;
```

Models are cached under `~/.statembed/`.

### Embed pre-tokenized IDs

If you already have token IDs, skip the tokenizer entirely:

```rust
let tokens = vec![6598, 2088]; // "hello world"
let embedding = model.embed_tokens(tokens)?;
```

The IDs are used as given. The unknown token is only removed from texts that `statembed` tokenizes itself.

To get the IDs that `embed_texts` would pool, call `tokenize`:

```rust
let ids = model.tokenize(&["hello world"])?;
```

### Load the model in advance

The model and the tokenizer are loaded on the first embedding call. To load them earlier, call `init()`. It loads the tensor and the tokenizer at the same time, on two threads:

```rust
model.init()?;
```



## How It Works

1. **Lazy loading** — The tensor and tokenizer are loaded on the first embedding call (or on `init()`), then kept in memory for subsequent calls. `init()` loads both at the same time, on two threads.
2. **Mean pooling** — Each token ID maps to a row in the embedding matrix. The rows for all tokens in the input are averaged to produce a single fixed-length vector.
3. **Optional normalization** — When `normalize` is `true`, the resulting vector is L2-normalized (divided by its Euclidean norm).
4. **Decoded table** — The embedding matrix is decoded to a flat `f32` table. If the table (vocabulary × dimensions × 4 bytes) is smaller than the eager loading threshold (256 MB by default), the whole matrix is decoded once at load time. Otherwise, rows are decoded the first time their token is seen.
5. **Batching** — Texts are tokenized and pooled in batches, without padding. With the `rayon` feature, the sequences of a batch are tokenized and pooled in parallel.
6. **Memory mapping** — `model.safetensors` is memory-mapped, so its bytes are not copied: the operating system reads them from disk when they are first used. The file must not be modified while the model is loaded.
7. **Unknown tokens** — The unknown token of a WordPiece tokenizer (`unk_token`) is removed from each text before pooling, as in `model2vec-rs`. A Unigram tokenizer has none, so it is kept, also as in `model2vec-rs`.



## Benchmarks

Benchmarks use Criterion and live in `benches/`:

| Benchmark | What it measures |
|-----------|------------------|
| `embed_benchmark` | `statembed` on single texts and on batches of 16, 64 and 256 texts. |
| `m2vec_benchmark` | `model2vec-rs` on the same inputs. |
| `init_benchmark` | Eager and lazy loading: `init()`, `init()` plus the first batch, and a warm batch. |
| `components_benchmark` | Each loading step on its own: file read, tensor load, table decode, tokenizer load. |

```bash
cargo bench -p statembed --bench embed_benchmark
cargo bench -p statembed --no-default-features --features simd --bench embed_benchmark   # one thread
```

`init_benchmark` and `components_benchmark` also use the 32M and 128M models in `testfiles/init_benches/32M` and `testfiles/init_benches/128M`. Those files are too large for the repository and are ignored by git. A model that is not on disk is skipped.

## License

MIT
