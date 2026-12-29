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
        // An ASCII character is never reordered or composed with its neighbors, so each
        // run of ASCII and each run of other characters can be normalized on its own.
        let mut rest = text;
        while !rest.is_empty() {
            let ascii = rest
                .bytes()
                .position(|b| !b.is_ascii())
                .unwrap_or(rest.len());
            self.normalize_ascii(&rest[..ascii], out);
            rest = &rest[ascii..];
            let other = rest
                .bytes()
                .position(|b| b.is_ascii())
                .unwrap_or(rest.len());
            if other > 0 {
                self.normalize_unicode(&rest[..other], out);
                rest = &rest[other..];
            }
        }
    }

    fn normalize_ascii(&self, text: &str, out: &mut String) {
        let from = out.len();
        if self.clean_text && text.bytes().any(|b| b.is_ascii_control()) {
            // tabs and newlines become spaces; other control characters are removed
            out.extend(text.chars().filter_map(|c| match c {
                '\t' | '\n' | '\r' => Some(' '),
                _ => (!c.is_ascii_control()).then_some(c),
            }));
        } else {
            out.push_str(text);
        }
        if self.lowercase {
            out[from..].make_ascii_lowercase();
        }
    }

    /// Normalizes a run that has no ASCII character.
    fn normalize_unicode(&self, text: &str, out: &mut String) {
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

/// Checks that the pre-tokenizer is `BertPreTokenizer`, alone or followed by
/// `FixedLength`, and returns the length of the latter.
fn chunk_chars(pre_tokenizer: &Value) -> Result<Option<usize>, TokenizationError> {
    let needs = || unsupported("WordPiece needs the `BertPreTokenizer` pre-tokenizer");
    match kind(pre_tokenizer) {
        Some("BertPreTokenizer") => Ok(None),
        Some("Sequence") => match pre_tokenizer.get("pretokenizers").and_then(Value::as_array) {
            Some(steps) => match steps.as_slice() {
                [bert, fixed]
                    if kind(bert) == Some("BertPreTokenizer")
                        && kind(fixed) == Some("FixedLength") =>
                {
                    match fixed.get("length").and_then(Value::as_u64) {
                        Some(length) if length > 0 => Ok(Some(length as usize)),
                        _ => Err(unsupported("this `FixedLength` pre-tokenizer")),
                    }
                }
                _ => Err(needs()),
            },
            None => Err(needs()),
        },
        _ => Err(needs()),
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
    /// Words are cut into chunks of at most this many characters.
    chunk_chars: Option<usize>,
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
        let chunk_chars = chunk_chars(pre_tokenizer)?;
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
            chunk_chars,
        })
    }

    pub(super) fn unknown_token(&self) -> u32 {
        self.unk
    }

    /// Appends the token ids of `text`, and stops once `ids` holds `max_length` of them.
    /// It may hold more, so the caller truncates.
    pub(super) fn encode(&self, text: &str, max_length: usize, ids: &mut Vec<u32>) {
        SCRATCH.with_borrow_mut(|scratch| {
            let Scratch { normalized, tags } = scratch;
            self.normalizer.normalize(text, normalized);
            tags.clear();
            tags.resize(normalized.len(), 0);
            classify(normalized.as_bytes(), tags);

            // whitespace separates words, and each punctuation character is a word
            let mut start = None;
            for (at, c) in normalized.char_indices() {
                let space = in_mask(tags[at], mask::WS);
                let punct = in_mask(tags[at], mask::PUNCT);
                if space || punct {
                    if let Some(start) = start.take() {
                        self.words(&normalized[start..at], ids);
                    }
                    if punct {
                        self.word(&normalized[at..at + c.len_utf8()], ids);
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
                self.words(&normalized[start..], ids);
            }
        })
    }

    /// Appends the pieces of a word, chunk by chunk if words have a fixed length.
    fn words(&self, word: &str, ids: &mut Vec<u32>) {
        let Some(length) = self.chunk_chars.filter(|&n| word.len() > n) else {
            return self.word(word, ids);
        };
        let mut start = 0;
        for (end, _) in word.char_indices().step_by(length).skip(1) {
            self.word(&word[start..end], ids);
            start = end;
        }
        self.word(&word[start..], ids);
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
