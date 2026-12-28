//! `BertNormalizer`, `BertPreTokenizer` and `WordPiece`.

use std::cell::RefCell;

use bitcannon::classify::{classify, in_mask, mask};
use rustc_hash::FxHashMap;
use serde::Deserialize;
use serde_json::Value;
use unicode_categories::UnicodeCategories;
use unicode_normalization::UnicodeNormalization;

use super::{kind, unsupported};
use crate::errors::TokenizationError;

#[derive(Deserialize)]
struct ModelSpec {
    vocab: FxHashMap<String, u32>,
    unk_token: String,
    continuing_subword_prefix: String,
    max_input_chars_per_word: usize,
}

#[derive(Deserialize, Debug, Clone, Copy)]
struct Normalizer {
    clean_text: bool,
    handle_chinese_chars: bool,
    strip_accents: Option<bool>,
    lowercase: bool,
}

/// Characters that text cleaning removes.
fn is_removed(c: char) -> bool {
    if matches!(c, '\t' | '\n' | '\r') {
        return false;
    }
    // the Unicode tables are only searched for characters outside ASCII
    if c.is_ascii() {
        return c.is_ascii_control();
    }
    c == '\u{fffd}' || c.is_other()
}

/// The CJK blocks that are surrounded by spaces, so that each character is a word.
fn is_chinese(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B920..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
    )
}

impl Normalizer {
    /// Writes the normalized form of `text` to `out`.
    fn normalize(&self, text: &str, out: &mut String) {
        out.clear();
        if text.is_ascii() {
            for &b in text.as_bytes() {
                if self.clean_text {
                    match b {
                        b'\t' | b'\n' | b'\r' => {
                            out.push(' ');
                            continue;
                        }
                        // other control characters, including vertical tab and form feed
                        0..=0x1F | 0x7F => continue,
                        _ => {}
                    }
                }
                let b = if self.lowercase {
                    b.to_ascii_lowercase()
                } else {
                    b
                };
                out.push(b as char);
            }
            return;
        }

        let strip_accents = self.strip_accents.unwrap_or(self.lowercase);
        let cleaned = text
            .chars()
            .filter(|&c| !(self.clean_text && is_removed(c)))
            .flat_map(|c| {
                let c = if self.clean_text && c.is_whitespace() {
                    ' '
                } else {
                    c
                };
                if self.handle_chinese_chars && is_chinese(c) {
                    [Some(' '), Some(c), Some(' ')]
                } else {
                    [Some(c), None, None]
                }
            })
            .flatten();

        let lowercase = self.lowercase;
        let mut push = |c: char| {
            if lowercase && c.is_ascii() {
                out.push(c.to_ascii_lowercase());
            } else if lowercase {
                out.extend(c.to_lowercase());
            } else {
                out.push(c);
            }
        };
        if strip_accents {
            cleaned
                .nfd()
                .filter(|c| c.is_ascii() || !c.is_mark_nonspacing())
                .for_each(&mut push);
        } else {
            cleaned.for_each(&mut push);
        }
    }
}

/// Buffers reused between texts.
#[derive(Default)]
struct Scratch {
    normalized: String,
    tags: Vec<u8>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

#[derive(Debug)]
pub(super) struct WordPiece {
    normalizer: Normalizer,
    /// Pieces that can start a word.
    initial: FxHashMap<String, u32>,
    /// Pieces that continue a word, without the continuing prefix.
    continuing: FxHashMap<String, u32>,
    /// Length in bytes of the longest key of each map. Longer pieces are never tried.
    longest_initial: usize,
    longest_continuing: usize,
    unk: u32,
    max_word_chars: usize,
}

impl WordPiece {
    pub(super) fn new(
        normalizer: &Value,
        pre_tokenizer: &Value,
        model: &str,
    ) -> Result<Self, TokenizationError> {
        if kind(normalizer) != Some("BertNormalizer") {
            return Err(unsupported(
                "WordPiece needs the `BertNormalizer` normalizer",
            ));
        }
        if kind(pre_tokenizer) != Some("BertPreTokenizer") {
            return Err(unsupported(
                "WordPiece needs the `BertPreTokenizer` pre-tokenizer",
            ));
        }
        let normalizer = Normalizer::deserialize(normalizer)?;
        let spec: ModelSpec = serde_json::from_str(model)?;
        let unk = *spec
            .vocab
            .get(&spec.unk_token)
            .ok_or_else(|| TokenizationError {
                cause: format!("unk_token '{}' not found in vocabulary", spec.unk_token),
            })?;

        let continuing: FxHashMap<String, u32> = spec
            .vocab
            .iter()
            .filter_map(|(piece, &id)| {
                let rest = piece.strip_prefix(&spec.continuing_subword_prefix)?;
                Some((rest.to_owned(), id))
            })
            .collect();
        let longest = |map: &FxHashMap<String, u32>| map.keys().map(String::len).max().unwrap_or(0);

        Ok(Self {
            normalizer,
            longest_initial: longest(&spec.vocab),
            longest_continuing: longest(&continuing),
            initial: spec.vocab,
            continuing,
            unk,
            max_word_chars: spec.max_input_chars_per_word,
        })
    }

    pub(super) fn unknown_token(&self) -> u32 {
        self.unk
    }

    /// The first `max_length` token ids of `text`.
    pub(super) fn encode(&self, text: &str, max_length: usize) -> Vec<u32> {
        SCRATCH.with_borrow_mut(|scratch| {
            let Scratch { normalized, tags } = scratch;
            self.normalizer.normalize(text, normalized);
            tags.clear();
            tags.resize(normalized.len(), 0);
            classify(normalized.as_bytes(), tags);

            // whitespace separates words, and each punctuation character is a word
            let mut ids = Vec::new();
            let mut start = None;
            for (at, c) in normalized.char_indices() {
                let space = in_mask(tags[at], mask::WS);
                let punct = in_mask(tags[at], mask::PUNCT);
                if space || punct {
                    if let Some(start) = start.take() {
                        self.word(&normalized[start..at], &mut ids);
                    }
                    if punct {
                        self.word(&normalized[at..at + c.len_utf8()], &mut ids);
                    }
                    if ids.len() >= max_length {
                        break;
                    }
                } else if start.is_none() {
                    start = Some(at);
                }
            }
            if ids.len() < max_length
                && let Some(start) = start
            {
                self.word(&normalized[start..], &mut ids);
            }
            ids.truncate(max_length);
            ids
        })
    }

    /// Appends the pieces of `word`, found by greedy longest match. A word that cannot
    /// be split entirely into pieces is one unknown token.
    fn word(&self, word: &str, ids: &mut Vec<u32>) {
        // a word has at least as many bytes as characters
        if word.len() > self.max_word_chars && word.chars().count() > self.max_word_chars {
            ids.push(self.unk);
            return;
        }
        let checkpoint = ids.len();
        let mut start = 0;
        while start < word.len() {
            let (pieces, longest) = if start == 0 {
                (&self.initial, self.longest_initial)
            } else {
                (&self.continuing, self.longest_continuing)
            };
            let mut end = word.floor_char_boundary(word.len().min(start + longest));
            let found = loop {
                if end <= start {
                    break None;
                }
                if let Some(&id) = pieces.get(&word[start..end]) {
                    break Some(id);
                }
                end = word.floor_char_boundary(end - 1);
            };
            let Some(id) = found else {
                ids.truncate(checkpoint);
                ids.push(self.unk);
                return;
            };
            ids.push(id);
            start = end;
        }
    }
}
