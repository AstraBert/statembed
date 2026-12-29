//! Compares the token ids with those of the Hugging Face `tokenizers` crate, for every
//! model that is available on this machine. Models that are not there are skipped.
//!
//! The test over every Unicode scalar is slow, so run it in release mode:
//! `cargo test --release --test tokenizer_parity -- --ignored --nocapture`

use std::path::{Path, PathBuf};

use statembed::StaticEmbedding;
use tokenizers::pipeline::{EncodeOptions, Override, PipelineTokenizer};
use tokenizers::{TruncationParams, canonicalize_str, from_json};

struct Reference {
    tokenizer: PipelineTokenizer,
    unknown_token: Option<u32>,
}

impl Reference {
    fn new(dir: &Path) -> Self {
        let content = std::fs::read_to_string(dir.join("tokenizer.json")).unwrap();
        let tokenizer = from_json(&content)
            .unwrap_or_else(|_| from_json(&canonicalize_str(&content).unwrap()).unwrap());
        let spec: serde_json::Value = serde_json::from_str(&content).unwrap();
        let unknown_token = spec["model"]["unk_token"]
            .as_str()
            .and_then(|t| tokenizer.get_added_vocabulary().token_to_id(t));
        Self {
            tokenizer,
            unknown_token,
        }
    }

    fn encode(&self, texts: &[&str]) -> Vec<Vec<u32>> {
        let options = EncodeOptions {
            add_special_tokens: false,
            encode_special_tokens: true,
            padding: Override::Off,
            truncation: Override::With(self.tokenizer.get_truncation().cloned().unwrap_or(
                TruncationParams {
                    max_length: 512,
                    ..Default::default()
                },
            )),
        };
        self.tokenizer
            .encode(texts, &options)
            .wait()
            .unwrap()
            .iter()
            .map(|encoding| {
                encoding
                    .ids()
                    .iter()
                    .map(|t| t.id())
                    .filter(|id| Some(*id) != self.unknown_token)
                    .collect()
            })
            .collect()
    }
}

/// The model directories that exist: the test files and the Hugging Face cache.
fn model_dirs() -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut dirs = vec![
        root.join("testfiles"),
        root.join("testfiles/init_benches/32M"),
        root.join("testfiles/init_benches/128M"),
        root.join("testfiles/init_benches/blink-64M"),
    ];
    let hub = std::env::var_os("HOME").map(|home| Path::new(&home).join(".cache/huggingface/hub"));
    for repo in hub
        .iter()
        .flat_map(|hub| std::fs::read_dir(hub).into_iter().flatten().flatten())
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with("models--minishlab--blink")
        })
    {
        let snapshots = std::fs::read_dir(repo.path().join("snapshots"));
        dirs.extend(snapshots.into_iter().flatten().flatten().map(|e| e.path()));
    }
    dirs.retain(|d| d.join("tokenizer.json").exists() && d.join("model.safetensors").exists());
    dirs
}

/// Fails with the first differences if any text gets different ids.
fn assert_parity(texts: impl Iterator<Item = String>) {
    let texts: Vec<String> = texts.collect();
    for dir in model_dirs() {
        let mut texts = texts.clone();
        texts.extend(added_token_texts(&dir));
        let reference = Reference::new(&dir);
        let mut model = StaticEmbedding::from_dir(&dir, None, None, None).unwrap();
        let mut differences = Vec::new();
        let mut count = 0;
        for chunk in texts.chunks(4096) {
            let chunk: Vec<&str> = chunk.iter().map(String::as_str).collect();
            let (got, want) = (model.tokenize(&chunk).unwrap(), reference.encode(&chunk));
            for ((text, got), want) in chunk.iter().zip(got).zip(want) {
                if got != want {
                    count += 1;
                    if differences.len() < 5 {
                        differences.push(format!("{text:?}\n  got  {got:?}\n  want {want:?}"));
                    }
                }
            }
        }
        println!("{}: {} texts, {count} differ", dir.display(), texts.len());
        assert!(
            count == 0,
            "{}: {count} texts differ\n{}",
            dir.display(),
            differences.join("\n")
        );
    }
}

/// Texts that join the model's added tokens with each other and with other text, and one
/// that is longer than any truncation length.
fn added_token_texts(dir: &Path) -> Vec<String> {
    let content = std::fs::read_to_string(dir.join("tokenizer.json")).unwrap();
    let spec: serde_json::Value = serde_json::from_str(&content).unwrap();
    let added: Vec<&str> = spec["added_tokens"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|t| t["content"].as_str())
        .collect();
    let mut texts = vec!["word 中 ".repeat(9000)];
    for (i, window) in added.windows(3).enumerate() {
        let [a, b, c] = [window[0], window[1], window[2]];
        // a token cut short must not match
        let cut: String = b.chars().take(b.chars().count() - 1).collect();
        texts.push(format!("{a}{b} {c}x{cut}"));
        texts.push(format!("Ab{cut}{a}\u{301}{b}的{c}"));
        if i % 100 == 0 {
            texts.push(format!("{a} ").repeat(9000));
        }
    }
    texts
}

/// Deterministic random texts made of fragments that exercise the normalizers.
fn random_texts(count: usize) -> impl Iterator<Item = String> {
    const FRAGMENTS: &[&str] = &[
        "the",
        "Hello",
        "WORLD",
        "running",
        "ing",
        "42",
        "3.14",
        " ",
        " ",
        " ",
        "  ",
        "\t",
        "\n",
        "\r",
        "\u{b}",
        "\u{c}",
        "\0",
        "\u{7f}",
        "\u{a0}",
        "\u{3000}",
        "\u{200b}",
        "\u{200d}",
        "\u{2028}",
        "\u{feff}",
        "\u{fffd}",
        ".",
        ",",
        "!",
        "?",
        "'",
        "\"",
        "-",
        "_",
        "$",
        "%",
        "[",
        "]",
        "<",
        ">",
        "\\",
        "|",
        "~",
        "`",
        "^",
        "#",
        "##",
        "[CLS]",
        "[UNK]",
        "[PAD]",
        "<s>",
        "é",
        "É",
        "e\u{301}",
        "\u{301}",
        "\u{327}",
        "Å",
        "İ",
        "ß",
        "ẞ",
        "Σ",
        "ﬁ",
        "½",
        "①",
        "Ａｂｃ",
        "！",
        "…",
        "—",
        "“",
        "”",
        "▁",
        "▁▁",
        "中",
        "文",
        "の",
        "カ",
        "ﾊﾟ",
        "한",
        "글",
        "\u{1100}\u{1161}",
        "مَرْحَبًا",
        "שָׁלוֹם",
        "नमस्ते",
        "ไทย",
        "Привет",
        "ё",
        "🦀",
        "👨‍👩‍👧",
        "🇮🇹",
        "\u{e000}",
        "\u{10ffff}",
    ];
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % below as u64) as usize
    };
    (0..count).map(move |i| {
        // a few texts are long enough to be truncated
        let length = if i % 500 == 0 { 2000 } else { next(40) };
        let mut text = String::new();
        for _ in 0..length {
            match next(10) {
                0 => text.extend(char::from_u32(next(0x3_0000) as u32)),
                // words longer than the 100 character limit of WordPiece
                1 if next(20) == 0 => text.push_str(&"ab".repeat(45 + next(15))),
                _ => text.push_str(FRAGMENTS[next(FRAGMENTS.len())]),
            }
        }
        text
    })
}

#[test]
fn matches_hugging_face_on_the_bench_corpus() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/corpus/mixed.txt");
    let corpus = std::fs::read_to_string(path).unwrap();
    assert_parity(corpus.lines().map(String::from));
}

#[test]
fn matches_hugging_face_on_random_texts() {
    assert_parity(random_texts(5_000));
}

#[test]
#[ignore = "slow"]
fn matches_hugging_face_on_every_character() {
    let chars = (0..=0x10FFFF).filter_map(char::from_u32);
    assert_parity(chars.map(|c| format!("a{c}b {c}{c} X{c}. {c}")));
}

#[test]
#[ignore = "slow"]
fn matches_hugging_face_on_many_random_texts() {
    assert_parity(random_texts(300_000));
}
