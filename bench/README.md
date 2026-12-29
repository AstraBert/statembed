# Benchmark harness

A language-agnostic harness for comparing statembed implementations on the same model and corpus.
It treats every implementation as a command line program, so a Rust, Blood or any other program can plug in.

```bash
bench/run.py                                  # build and run every implementation in impls.toml
bench/run.py --impl rust --impl blood         # pick some
bench/run.py --save before                    # save to bench-runs/before.json
bench/run.py --compare before                 # print the speed-up against a saved run
bench/run.py --impl blood --score             # print one number: texts/s, or 0 if the output is wrong
bench/run_all.sh                                  # every model and corpus, 100 rounds, output in bench-runs/all.txt
```

The scripts run with [`uv`](https://docs.astral.sh/uv/) and use only the standard library.

## How it measures

- The runner starts each implementation in a separate process and runs them in turns (round 1: A, B; round 2: A, B; ...), so slow drift of the machine hits all of them equally.
- Wall time comes from the implementation. Peak memory (RSS) is measured by the runner from outside.
- The score is the median `texts/s` over all timed passes. An implementation whose output does not match the reference scores 0.
- `p50 ms`, `p95 ms` and `p99 ms` are percentiles of the time for one pass over the whole corpus, not for one batch or one text.
- The default is 1000 rounds, which takes a long time. Use `--rounds 5` for a quick check.
- Before the timed runs, each implementation runs once more and dumps its output. The runner compares it with the reference (`--reference`, default `rust-hf`): token ids must be identical, and embeddings must differ by at most `--tol` (default `1e-5`) per value.

## The contract

An implementation is a command that accepts these arguments:

| Argument | Meaning |
|---|---|
| `--model DIR` | Directory with `model.safetensors` and `tokenizer.json` |
| `--corpus FILE` | UTF-8 text, one text per line. Split on `\n` only, and the last `\n` ends the last text. An empty line is an empty text. |
| `--batch N` | Number of texts tokenized and pooled together |
| `--normalize 0\|1` | L2-normalize the output vectors |
| `--iters K` / `--warmup W` | Timed and untimed passes over the whole corpus |
| `--out-emb PATH` | Optional. Write the embeddings of the last pass as raw little-endian `f32`, shape `[texts, dim]`. |
| `--out-ids PATH` | Optional. Write the token ids that were pooled, one line per text, separated by spaces. These are the ids after truncation and after removal of the unknown token. |

Writing the dumps must not be part of the timed work. The implementation prints one JSON line on stdout:

```json
{"impl":"rust","texts":1500,"dim":256,"load_s":0.053,
 "iters":[{"total_s":0.061,"tokenize_s":0.027}, ...]}
```

- `load_s`: time from process start of the work to a model that is ready to embed (model, tokenizer, any decoding).
- `total_s`: one full pass, text to embedding. `tokenize_s` (optional): the tokenize-only share of a pass, measured separately.
- Output goes only to stdout as JSON, and diagnostics go to stderr. A non-zero exit code is a failure.

## Adding an implementation

Add an entry to `impls.toml` with an optional `build` command and a `cmd` argv prefix. Paths are relative to `bench/`.

## Unicode parity

`bench/unicode_parity.py` compares the token ids of the Blood implementation and the Hugging Face tokenizer on every assigned Unicode character and on random sequences of combining marks. Run it after any change to a tokenizer. The benchmark corpus alone does not cover enough characters to catch a wrong character table.

## Files

- `corpus/mixed.txt`: 1500 texts made by `make_corpus.py` (fixed seed). It has short, medium and long texts, texts cut at 512 tokens, accents in NFC and NFD, CJK, emoji, control characters, odd whitespace, words over 100 characters, and empty texts.
- `corpus/{fiqa,scidocs,trec-covid}.txt`: the first 1000 documents of three BEIR datasets. They are not in git: run `bench/make_beir_corpus.py` to make them, then pass one with `--corpus`.
- `miracl.py`: streams the MIRACL English passages (set `HF_TOKEN`) and embeds them with the Python bindings and with the Blood shared library (`../blood/ffi.blood`), without uploading. Try `--limit 10000` first.
- `impls/rust/`: runs the `statembed` crate. With `--tokenizer hf` it tokenizes with the Hugging Face `tokenizers` crate instead. It has its own `Cargo.lock`.
- `impls.toml`: `rust-hf` (the reference), `rust`, `rust-serial` (`statembed` without `rayon`), `blood` (the port in `../blood`) and `blood-serial` (the same on one thread). `RAYON_NUM_THREADS` and `BLOOD_THREADS` set the number of threads.

## Batch size changes the picture

At `--batch 16`, the Hugging Face tokenizer pays a fixed cost on every call. A much larger `--batch` removes most of it. Compare implementations at both before drawing a conclusion.
