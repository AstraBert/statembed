//! The SentencePiece style normalizer and the `Unigram` model.

use std::cell::RefCell;

use base64::{Engine, engine::general_purpose::STANDARD};
use serde::Deserialize;
use serde_json::Value;
use unicode_segmentation::UnicodeSegmentation;

use super::{kind, unsupported};
use crate::errors::TokenizationError;

/// The symbol that marks where a word starts.
const METASPACE: char = '\u{2581}';
/// How much worse than the worst piece of the vocabulary an unknown character scores.
const UNKNOWN_PENALTY: f64 = 10.0;

/// SentencePiece's `precompiled_charsmap`: a double array trie that maps a character or
/// a grapheme to its replacement.
#[derive(Debug)]
struct CharsMap {
    trie: Vec<u32>,
    /// The replacements, each one terminated by a NUL byte.
    replacements: String,
}

impl CharsMap {
    fn parse(bytes: &[u8]) -> Option<Self> {
        let size = u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?) as usize;
        let trie = bytes.get(4..4 + size / 4 * 4)?;
        Some(Self {
            trie: trie
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect(),
            replacements: String::from_utf8(bytes[4 + size / 4 * 4..].to_vec()).ok()?,
        })
    }

    /// The replacement of the shortest prefix of `chunk` that has one.
    fn get(&self, chunk: &str) -> Option<&str> {
        let offset = |unit: u32| ((unit >> 10) << ((unit & (1 << 9)) >> 6)) as usize;
        let mut pos = offset(*self.trie.first()?);
        for &byte in chunk.as_bytes() {
            if byte == 0 {
                break;
            }
            pos ^= byte as usize;
            let unit = *self.trie.get(pos)?;
            if unit & ((1 << 31) | 0xFF) != u32::from(byte) {
                break;
            }
            pos ^= offset(unit);
            if (unit >> 8) & 1 == 1 {
                let at = (*self.trie.get(pos)? & 0x7FFF_FFFF) as usize;
                let rest = self.replacements.get(at..)?;
                return Some(rest.split('\0').next().unwrap_or(rest));
            }
        }
        None
    }

    /// Replaces each grapheme, or else each of its characters, into `out`.
    fn apply(&self, text: &str, out: &mut String) {
        for grapheme in text.graphemes(true) {
            if grapheme.len() < 6
                && let Some(replacement) = self.get(grapheme)
            {
                out.push_str(replacement);
                continue;
            }
            for c in grapheme.chars() {
                let mut utf8 = [0; 4];
                match self.get(c.encode_utf8(&mut utf8)) {
                    Some(replacement) => out.push_str(replacement),
                    None => out.push(c),
                }
            }
        }
    }
}

/// The normalizer chain: the character map, then spaces around some punctuation,
/// single spaces, and `▁` at the start of every word.
#[derive(Debug)]
struct Normalizer {
    charsmap: Option<CharsMap>,
    /// The ASCII characters that are words of their own.
    isolated: [bool; 128],
}

impl Normalizer {
    fn new(normalizer: &Value, pre_tokenizer: &Value) -> Result<Self, TokenizationError> {
        fn flatten<'a>(value: &'a Value, out: &mut Vec<&'a Value>) {
            match value.get("normalizers").and_then(Value::as_array) {
                Some(members) => members.iter().for_each(|m| flatten(m, out)),
                None => out.push(value),
            }
        }
        let mut chain = Vec::new();
        flatten(normalizer, &mut chain);

        // `Metaspace` is a pre-tokenizer in the older file format, and the last
        // normalizer in the newer one. Either way it must not split the text.
        let metaspace = match kind(pre_tokenizer) {
            Some("Metaspace") => {
                if pre_tokenizer.get("split") != Some(&Value::Bool(false)) {
                    return Err(unsupported("a `Metaspace` that splits the text"));
                }
                pre_tokenizer
            }
            None if chain.last().and_then(|n| kind(n)) == Some("MetaspaceNormalizer") => {
                chain.pop().unwrap_or(pre_tokenizer)
            }
            _ => return Err(unsupported("Unigram needs a `Metaspace`")),
        };
        let prepend = metaspace
            .get("prepend_scheme")
            .or_else(|| metaspace.get("prepend"))
            .and_then(Value::as_str);
        if metaspace.get("replacement").and_then(Value::as_str) != Some("\u{2581}")
            || prepend.is_some_and(|p| p != "always")
            || metaspace.get("drop_whitespace") == Some(&Value::Bool(true))
        {
            return Err(unsupported("this `Metaspace` configuration"));
        }

        let mut charsmap = None;
        let mut isolated = [false; 128];
        let (mut collapses, mut strips) = (false, false);
        for (i, step) in chain.iter().enumerate() {
            match kind(step) {
                Some("Precompiled") if i == 0 => {
                    let bytes = step
                        .get("precompiled_charsmap")
                        .and_then(Value::as_str)
                        .and_then(|encoded| STANDARD.decode(encoded).ok())
                        .and_then(|bytes| CharsMap::parse(&bytes));
                    charsmap = Some(bytes.ok_or_else(|| unsupported("a broken charsmap"))?);
                }
                Some("Replace") => {
                    let content = step.get("content").and_then(Value::as_str);
                    let pattern = step.get("pattern");
                    let literal = pattern.and_then(|p| p.get("String")?.as_str());
                    let regex = pattern.and_then(|p| p.get("Regex")?.as_str());
                    match (literal, regex, content) {
                        // the spaces it collapses are collapsed again at the end
                        (None, Some(" {2,}"), Some(" ")) => {}
                        (None, Some("\\s+"), Some(" ")) => collapses = true,
                        (Some(literal), None, Some(content))
                            if literal.len() == 1
                                && literal.is_ascii()
                                && content == format!(" {literal} ") =>
                        {
                            isolated[literal.as_bytes()[0] as usize] = true;
                        }
                        _ => return Err(unsupported(format_args!("the normalizer {step}"))),
                    }
                }
                Some("Strip")
                    if step.get("strip_left") == Some(&Value::Bool(true))
                        && step.get("strip_right") == Some(&Value::Bool(true)) =>
                {
                    strips = true;
                }
                _ => return Err(unsupported(format_args!("the normalizer {step}"))),
            }
        }
        if !(collapses && strips) {
            return Err(unsupported("a normalizer that keeps extra whitespace"));
        }
        Ok(Self { charsmap, isolated })
    }

    /// Writes the normalized form of `text` to `out`, using `mapped` as a buffer.
    fn normalize(&self, text: &str, mapped: &mut String, out: &mut String) {
        mapped.clear();
        out.clear();
        let mapped = match &self.charsmap {
            Some(charsmap) => {
                charsmap.apply(text, mapped);
                mapped.as_str()
            }
            None => text,
        };

        let mut push = |word: &str| {
            if !(out.is_empty() && word.starts_with(METASPACE)) {
                out.push(METASPACE);
            }
            out.push_str(word);
        };
        for chunk in mapped.split_whitespace() {
            let mut start = 0;
            for (at, byte) in chunk.bytes().enumerate() {
                if byte.is_ascii() && self.isolated[byte as usize] {
                    if start < at {
                        push(&chunk[start..at]);
                    }
                    push(&chunk[at..at + 1]);
                    start = at + 1;
                }
            }
            if start < chunk.len() {
                push(&chunk[start..]);
            }
        }
    }
}

/// A trie over the bytes of the vocabulary. The children of a node are stored next to
/// each other, sorted by byte.
#[derive(Debug)]
struct Trie {
    nodes: Vec<Node>,
    /// The child of the root for each byte, or 0.
    root: [u32; 256],
}

#[derive(Debug, Clone, Copy, Default)]
struct Node {
    first_child: u32,
    children: u16,
    byte: u8,
    /// Index of the piece that ends here, plus one.
    piece: u32,
}

impl Trie {
    fn new(vocab: &[(String, f64)]) -> Self {
        let mut order: Vec<u32> = (0..vocab.len() as u32).collect();
        order.sort_unstable_by_key(|&i| vocab[i as usize].0.as_bytes());

        // breadth first: each node owns the range of sorted pieces that share its prefix
        let mut nodes = vec![Node::default()];
        let mut ranges = vec![(0usize, order.len(), 0usize)];
        let mut next = 0;
        while next < nodes.len() {
            let (mut from, to, depth) = ranges[next];
            let key = |i: usize| vocab[order[i] as usize].0.as_bytes();
            while from < to && key(from).len() == depth {
                nodes[next].piece = order[from] + 1;
                from += 1;
            }
            nodes[next].first_child = nodes.len() as u32;
            while from < to {
                let byte = key(from)[depth];
                let mut end = from + 1;
                while end < to && key(end)[depth] == byte {
                    end += 1;
                }
                nodes[next].children += 1;
                nodes.push(Node {
                    byte,
                    ..Node::default()
                });
                ranges.push((from, end, depth + 1));
                from = end;
            }
            next += 1;
        }

        let mut root = [0; 256];
        for child in 1..=u32::from(nodes[0].children) {
            root[nodes[child as usize].byte as usize] = child;
        }
        Self { nodes, root }
    }

    /// Calls `found` with the length and the index of every piece that starts `text`,
    /// shortest first.
    fn prefixes(&self, text: &[u8], mut found: impl FnMut(usize, u32)) {
        let Some(&first) = text.first() else {
            return;
        };
        let mut at = self.root[first as usize] as usize;
        let mut len = 1;
        while at != 0 {
            let node = self.nodes[at];
            if node.piece != 0 {
                found(len, node.piece - 1);
            }
            let Some(&byte) = text.get(len) else {
                return;
            };
            let first = node.first_child as usize;
            let children = &self.nodes[first..first + node.children as usize];
            at = match children.binary_search_by_key(&byte, |c| c.byte) {
                Ok(i) => first + i,
                Err(_) => 0,
            };
            len += 1;
        }
    }
}

#[derive(Deserialize)]
struct ModelSpec {
    vocab: Vec<(String, f64)>,
    unk_id: u32,
    #[serde(default)]
    byte_fallback: bool,
}

/// The best way to reach a byte position of the text.
#[derive(Debug, Clone, Copy)]
struct Step {
    score: f64,
    /// Where the last piece starts, or `u32::MAX` if the position is not reached.
    start: u32,
    id: u32,
}

/// Buffers reused between texts.
#[derive(Default)]
struct Scratch {
    mapped: String,
    normalized: String,
    steps: Vec<Step>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

#[derive(Debug)]
pub(super) struct Unigram {
    normalizer: Normalizer,
    trie: Trie,
    scores: Vec<f64>,
    unk: u32,
    unknown_score: f64,
}

impl Unigram {
    pub(super) fn new(
        normalizer: &Value,
        pre_tokenizer: &Value,
        model: &str,
    ) -> Result<Self, TokenizationError> {
        let normalizer = Normalizer::new(normalizer, pre_tokenizer)?;
        let spec: ModelSpec = serde_json::from_str(model)?;
        if spec.byte_fallback {
            return Err(unsupported("`byte_fallback`"));
        }
        if spec.unk_id as usize >= spec.vocab.len() {
            return Err(unsupported("an `unk_id` outside the vocabulary"));
        }
        let trie = Trie::new(&spec.vocab);
        let scores: Vec<f64> = spec.vocab.iter().map(|(_, score)| *score).collect();
        let worst = scores.iter().copied().fold(f64::INFINITY, f64::min);
        Ok(Self {
            normalizer,
            trie,
            scores,
            unk: spec.unk_id,
            unknown_score: worst - UNKNOWN_PENALTY,
        })
    }

    /// The first `max_length` token ids of `text`: the split into pieces with the
    /// highest total score (Viterbi), with runs of unknown characters as one token.
    pub(super) fn encode(&self, text: &str, max_length: usize) -> Vec<u32> {
        SCRATCH.with_borrow_mut(|scratch| {
            let Scratch {
                mapped,
                normalized,
                steps,
            } = scratch;
            self.normalizer.normalize(text, mapped, normalized);
            let text = normalized.as_str();

            steps.clear();
            steps.resize(
                text.len() + 1,
                Step {
                    score: 0.0,
                    start: u32::MAX,
                    id: 0,
                },
            );
            for (start, c) in text.char_indices() {
                let before = steps[start].score;
                let width = c.len_utf8();
                let mut has_single = false;
                let mut reach = |len: usize, score: f64, id: u32| {
                    let step = &mut steps[start + len];
                    let score = score + before;
                    if step.start == u32::MAX || score > step.score {
                        *step = Step {
                            score,
                            start: start as u32,
                            id,
                        };
                    }
                };
                self.trie.prefixes(&text.as_bytes()[start..], |len, piece| {
                    has_single |= len == width;
                    reach(len, self.scores[piece as usize], piece);
                });
                if !has_single {
                    reach(width, self.unknown_score, self.unk);
                }
            }

            let mut ids = Vec::new();
            let mut at = text.len();
            while at > 0 {
                let step = steps[at];
                if !(step.id == self.unk && ids.last() == Some(&self.unk)) {
                    ids.push(step.id);
                }
                at = step.start as usize;
            }
            ids.reverse();
            ids.truncate(max_length);
            ids
        })
    }
}
