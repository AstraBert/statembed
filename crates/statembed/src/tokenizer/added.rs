//! Added tokens that are not special tokens: they are cut out of the raw text before
//! the normalizer sees it, and each one is a token id of its own.

use super::trie::Trie;

#[derive(Debug)]
pub(super) struct AddedTokens {
    trie: Trie,
    ids: Vec<u32>,
}

/// A part of a text.
pub(super) enum Segment<'a> {
    Text(&'a str),
    Token(u32),
}

impl AddedTokens {
    pub(super) fn new(tokens: &[(&str, u32)]) -> Self {
        let contents: Vec<&str> = tokens.iter().map(|(content, _)| *content).collect();
        Self {
            trie: Trie::new(&contents),
            ids: tokens.iter().map(|(_, id)| *id).collect(),
        }
    }

    /// Calls `each` with the added tokens of `text` and the text between them, in order.
    /// The leftmost token wins, and the longest one at that position. `each` returns
    /// `false` to stop.
    pub(super) fn split(&self, text: &str, mut each: impl FnMut(Segment) -> bool) {
        let bytes = text.as_bytes();
        let (mut done, mut at) = (0, 0);
        while at < bytes.len() {
            let mut longest = None;
            self.trie
                .prefixes(&bytes[at..], |len, piece| longest = Some((len, piece)));
            let Some((len, piece)) = longest else {
                // a token starts with a whole character, so inner bytes match nothing
                at += 1;
                continue;
            };
            if done < at && !each(Segment::Text(&text[done..at])) {
                return;
            }
            if !each(Segment::Token(self.ids[piece as usize])) {
                return;
            }
            at += len;
            done = at;
        }
        if done < bytes.len() {
            each(Segment::Text(&text[done..]));
        }
    }
}
