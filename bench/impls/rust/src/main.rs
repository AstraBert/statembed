//! The bench contract (see bench/README.md) on the `statembed` crate. With
//! `--tokenizer hf`, the Hugging Face `tokenizers` crate tokenizes instead: this is the
//! reference that the other implementations are checked against.

use statembed::StaticEmbedding;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;
use tokenizers::pipeline::{EncodeOptions, Override, PipelineTokenizer};
use tokenizers::{TruncationParams, canonicalize_str, from_json};

struct Args {
    model: String,
    corpus: String,
    batch: usize,
    normalize: bool,
    hf: bool,
    iters: usize,
    warmup: usize,
    out_emb: Option<String>,
    out_ids: Option<String>,
}

fn parse_args() -> Args {
    let mut a = Args {
        model: String::new(),
        corpus: String::new(),
        batch: 16,
        normalize: true,
        hf: false,
        iters: 5,
        warmup: 1,
        out_emb: None,
        out_ids: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| panic!("{k} needs a value"));
        match k.as_str() {
            "--model" => a.model = v(),
            "--corpus" => a.corpus = v(),
            "--batch" => a.batch = v().parse().unwrap(),
            "--normalize" => a.normalize = v() != "0",
            "--tokenizer" => a.hf = v() == "hf",
            "--iters" => a.iters = v().parse().unwrap(),
            "--warmup" => a.warmup = v().parse().unwrap(),
            "--out-emb" => a.out_emb = Some(v()),
            "--out-ids" => a.out_ids = Some(v()),
            other => panic!("unknown argument {other}"),
        }
    }
    assert!(
        !a.model.is_empty() && !a.corpus.is_empty(),
        "--model and --corpus are required"
    );
    a
}

/// Loads the Hugging Face tokenizer, its truncation and the unknown token to remove.
fn load_tokenizer(dir: &Path) -> (PipelineTokenizer, TruncationParams, Option<u32>) {
    let content = std::fs::read_to_string(dir.join("tokenizer.json")).unwrap();
    let tk = match from_json(&content) {
        Ok(t) => t,
        Err(_) => from_json(&canonicalize_str(&content).unwrap()).unwrap(),
    };
    let trunc = tk.get_truncation().cloned().unwrap_or(TruncationParams {
        max_length: 512,
        ..Default::default()
    });
    let spec: serde_json::Value = serde_json::from_str(&content).unwrap();
    let unk = spec["model"]["unk_token"]
        .as_str()
        .and_then(|t| tk.get_added_vocabulary().token_to_id(t));
    (tk, trunc, unk)
}

fn tokenize(
    tk: &PipelineTokenizer,
    trunc: &TruncationParams,
    unk: Option<u32>,
    texts: &[&str],
) -> Vec<Vec<u32>> {
    let h = tk.encode(
        texts,
        &EncodeOptions {
            add_special_tokens: false,
            encode_special_tokens: true,
            padding: Override::Off,
            truncation: Override::With(trunc.clone()),
        },
    );
    h.wait()
        .unwrap()
        .iter()
        .map(|e| {
            e.ids()
                .iter()
                .map(|t| t.id())
                .filter(|i| Some(*i) != unk)
                .collect()
        })
        .collect()
}

fn main() {
    let a = parse_args();
    let corpus = std::fs::read_to_string(&a.corpus).unwrap();
    let mut texts: Vec<&str> = corpus.split('\n').collect();
    texts.pop(); // the final newline terminates the last text
    let dir = Path::new(&a.model);

    let t = Instant::now();
    let mut model = StaticEmbedding::from_dir(dir, Some(a.normalize), None, None).unwrap();
    let hf = if a.hf {
        Some(std::thread::scope(|s| {
            let tokenizer = s.spawn(|| load_tokenizer(dir));
            model.load_tensor().unwrap();
            model.eager_load_tokens().unwrap();
            tokenizer.join().unwrap()
        }))
    } else {
        model.init().unwrap();
        None
    };
    let load_s = t.elapsed().as_secs_f64();
    let ids_of = |model: &mut StaticEmbedding, texts: &[&str]| match &hf {
        Some((tk, trunc, unk)) => tokenize(tk, trunc, *unk, texts),
        None => model.tokenize(texts).unwrap(),
    };

    let mut emb = Vec::new();
    let mut iters = String::new();
    for i in 0..a.warmup + a.iters {
        let t = Instant::now();
        for chunk in texts.chunks(a.batch) {
            std::hint::black_box(ids_of(&mut model, chunk));
        }
        let tokenize_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        emb = if a.hf {
            let mut out = Vec::with_capacity(texts.len());
            for chunk in texts.chunks(a.batch) {
                let ids = ids_of(&mut model, chunk);
                out.extend(model.embed_token_batch(&ids).unwrap());
            }
            out
        } else {
            model.embed_texts(&texts, Some(a.batch)).unwrap()
        };
        let total_s = t.elapsed().as_secs_f64();
        if i >= a.warmup {
            if !iters.is_empty() {
                iters.push(',');
            }
            write!(
                iters,
                "{{\"total_s\":{total_s:.9},\"tokenize_s\":{tokenize_s:.9}}}"
            )
            .unwrap();
        }
    }

    if let Some(p) = &a.out_emb {
        let bytes: Vec<u8> = emb.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
        std::fs::write(p, bytes).unwrap();
    }
    if let Some(p) = &a.out_ids {
        let mut s = String::new();
        for chunk in texts.chunks(a.batch) {
            for ids in ids_of(&mut model, chunk) {
                let line: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
                s.push_str(&line.join(" "));
                s.push('\n');
            }
        }
        std::fs::write(p, s).unwrap();
    }
    let dim = emb.first().map_or(0, |v| v.len());
    println!(
        "{{\"impl\":\"rust\",\"texts\":{},\"dim\":{dim},\"load_s\":{load_s:.9},\"iters\":[{iters}]}}",
        texts.len()
    );
}
