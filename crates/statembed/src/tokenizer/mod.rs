//! Tokenizers of the MinishLab static models, read from a `tokenizer.json`.
//!
//! Two pipelines are supported, and anything else is refused at load time:
//!
//! - `BertNormalizer`, `BertPreTokenizer` and `WordPiece` (`potion-base-*`, `blink-*`).
//! - A SentencePiece style normalizer (`Precompiled` character map, `Replace`, `Strip`,
//!   `Metaspace`) and `Unigram` (`potion-multilingual-128M`).
//!
//! Token ids are the same as those of the Hugging Face `tokenizers` crate, which the
//! parity tests use as their reference.

mod unigram;
mod wordpiece;

use std::{fs, path::Path};

use serde::Deserialize;
use serde_json::{Value, value::RawValue};

use crate::errors::TokenizationError;
use unigram::Unigram;
use wordpiece::WordPiece;

const DEFAULT_MAX_LENGTH: usize = 512;

#[derive(Deserialize)]
struct Spec<'a> {
    #[serde(default)]
    truncation: Option<TruncationSpec>,
    #[serde(default)]
    added_tokens: Vec<AddedTokenSpec>,
    #[serde(default)]
    normalizer: Value,
    #[serde(default)]
    pre_tokenizer: Value,
    #[serde(borrow)]
    model: &'a RawValue,
}

#[derive(Deserialize)]
struct TruncationSpec {
    max_length: usize,
    direction: Option<String>,
}

#[derive(Deserialize)]
struct AddedTokenSpec {
    content: String,
    special: bool,
}

/// The fields that tell which model a `model` object describes. Older files have no `type`.
#[derive(Deserialize)]
struct ModelKind {
    #[serde(rename = "type")]
    name: Option<String>,
    merges: Option<serde::de::IgnoredAny>,
    continuing_subword_prefix: Option<serde::de::IgnoredAny>,
    unk_id: Option<serde::de::IgnoredAny>,
}

impl ModelKind {
    fn name(&self) -> &str {
        match &self.name {
            Some(name) => name,
            None if self.merges.is_some() => "BPE",
            None if self.continuing_subword_prefix.is_some() => "WordPiece",
            None if self.unk_id.is_some() => "Unigram",
            None => "WordLevel",
        }
    }
}

#[derive(Debug)]
enum Pipeline {
    WordPiece(WordPiece),
    Unigram(Box<Unigram>),
}

/// A loaded tokenizer.
#[derive(Debug)]
pub struct Tokenizer {
    pipeline: Pipeline,
    max_length: usize,
    /// ID of the unknown token, which is removed from the tokenized texts.
    unknown_token: Option<u32>,
}

fn unsupported(what: impl std::fmt::Display) -> TokenizationError {
    TokenizationError {
        cause: format!("Unsupported tokenizer: {what}"),
    }
}

/// The `type` tag of a tokenizer component.
fn kind(value: &Value) -> Option<&str> {
    value.get("type").and_then(Value::as_str)
}

impl Tokenizer {
    /// Loads a tokenizer from a `tokenizer.json` file. Unless the file configures its
    /// own truncation, texts are truncated at `fallback_truncation_length` tokens
    /// (default 512).
    pub fn from_file(
        path: impl AsRef<Path>,
        fallback_truncation_length: Option<usize>,
    ) -> Result<Self, TokenizationError> {
        Self::from_json(&fs::read_to_string(path)?, fallback_truncation_length)
    }

    fn from_json(
        content: &str,
        fallback_truncation_length: Option<usize>,
    ) -> Result<Self, TokenizationError> {
        let spec: Spec = serde_json::from_str(content)?;

        // Special tokens in a text are tokenized like any other text, so they need no
        // handling here. Other added tokens would have to be matched before the model.
        if let Some(token) = spec.added_tokens.iter().find(|t| !t.special) {
            return Err(unsupported(format_args!(
                "added token '{}' is not a special token",
                token.content
            )));
        }

        let max_length = match spec.truncation {
            Some(t) if t.direction.as_deref().is_some_and(|d| d != "Right") => {
                return Err(unsupported("truncation from the left"));
            }
            Some(t) => t.max_length,
            None => fallback_truncation_length.unwrap_or(DEFAULT_MAX_LENGTH),
        };

        let model = spec.model.get();
        let model_kind: ModelKind = serde_json::from_str(model)?;
        let (pipeline, unknown_token) = match model_kind.name() {
            "WordPiece" => {
                let wordpiece = WordPiece::new(&spec.normalizer, &spec.pre_tokenizer, model)?;
                let unk = wordpiece.unknown_token();
                (Pipeline::WordPiece(wordpiece), Some(unk))
            }
            // A Unigram model has an `unk_id` but no `unk_token`, and its unknown token is
            // kept, as `model2vec-rs` does.
            "Unigram" => (
                Pipeline::Unigram(Box::new(Unigram::new(
                    &spec.normalizer,
                    &spec.pre_tokenizer,
                    model,
                )?)),
                None,
            ),
            other => return Err(unsupported(format_args!("the `{other}` model"))),
        };

        Ok(Self {
            pipeline,
            max_length,
            unknown_token,
        })
    }

    /// The token ids of `text`: truncated first, then without the unknown token.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = match &self.pipeline {
            Pipeline::WordPiece(wordpiece) => wordpiece.encode(text, self.max_length),
            Pipeline::Unigram(unigram) => unigram.encode(text, self.max_length),
        };
        if let Some(unk) = self.unknown_token {
            ids.retain(|&id| id != unk);
        }
        ids
    }

    /// Encodes each text of the batch.
    pub fn encode_batch(&self, texts: &[&str]) -> Vec<Vec<u32>> {
        #[cfg(feature = "rayon")]
        {
            use rayon::prelude::*;
            texts.par_iter().map(|text| self.encode(text)).collect()
        }
        #[cfg(not(feature = "rayon"))]
        texts.iter().map(|text| self.encode(text)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load() -> Tokenizer {
        Tokenizer::from_file("testfiles/tokenizer.json", None).expect("tokenizer should load")
    }

    #[test]
    fn loads_the_unknown_token_id() {
        // [UNK]
        assert_eq!(load().unknown_token, Some(1));
    }

    #[test]
    fn truncates_to_the_default_max_length() {
        let tk = load();
        assert_eq!(tk.encode(&"word ".repeat(3000)).len(), DEFAULT_MAX_LENGTH);
        assert!(tk.encode("what is rust?").len() < DEFAULT_MAX_LENGTH);
    }

    #[test]
    fn refuses_other_models() {
        let err = Tokenizer::from_json(r#"{"model":{"type":"BPE","vocab":{}}}"#, None).unwrap_err();
        assert!(err.cause.contains("BPE"), "{}", err.cause);
    }

    #[test]
    fn refuses_added_tokens_that_are_not_special() {
        let json = r#"{"added_tokens":[{"content":"<x>","special":false}],
            "model":{"type":"WordPiece","vocab":{}}}"#;
        let err = Tokenizer::from_json(json, None).unwrap_err();
        assert!(err.cause.contains("<x>"), "{}", err.cause);
    }
}
