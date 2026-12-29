//! A byte trie, used for the Unigram vocabulary and for added tokens.

/// Nodes with at least this many children get a lookup table instead of a binary search.
const DENSE_CHILDREN: u16 = 16;

/// A trie over the bytes of the vocabulary. The children of a node are stored next to
/// each other, sorted by byte.
#[derive(Debug)]
pub(super) struct Trie {
    nodes: Vec<Node>,
    /// The child of each node with many children, for each byte, or 0. The root is first.
    tables: Vec<[u32; 256]>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Node {
    first_child: u32,
    children: u16,
    byte: u8,
    /// Index of the piece that ends here, plus one.
    piece: u32,
    /// Index in `tables`, plus one.
    table: u32,
}

impl Trie {
    /// Builds the trie of `pieces`. A piece is identified by its index.
    pub(super) fn new(pieces: &[&str]) -> Self {
        let mut order: Vec<u32> = (0..pieces.len() as u32).collect();
        order.sort_unstable_by_key(|&i| pieces[i as usize].as_bytes());

        // breadth first: each node owns the range of sorted pieces that share its prefix
        let mut nodes = vec![Node::default()];
        let mut ranges = vec![(0usize, order.len(), 0usize)];
        let mut next = 0;
        while next < nodes.len() {
            let (mut from, to, depth) = ranges[next];
            let key = |i: usize| pieces[order[i] as usize].as_bytes();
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

        let mut tables = Vec::new();
        for at in 0..nodes.len() {
            let node = nodes[at];
            if at != 0 && node.children < DENSE_CHILDREN {
                continue;
            }
            let mut table = [0; 256];
            for child in node.first_child..node.first_child + u32::from(node.children) {
                table[usize::from(nodes[child as usize].byte)] = child;
            }
            tables.push(table);
            nodes[at].table = tables.len() as u32;
        }
        Self { nodes, tables }
    }

    /// Calls `found` with the length and the index of every piece that starts `text`,
    /// shortest first.
    pub(super) fn prefixes(&self, text: &[u8], mut found: impl FnMut(usize, u32)) {
        let Some(&first) = text.first() else {
            return;
        };
        let mut at = self.tables[0][first as usize] as usize;
        let mut len = 1;
        while at != 0 {
            let node = self.nodes[at];
            if node.piece != 0 {
                found(len, node.piece - 1);
            }
            let Some(&byte) = text.get(len) else {
                return;
            };
            at = if node.table != 0 {
                self.tables[node.table as usize - 1][usize::from(byte)] as usize
            } else {
                let first = node.first_child as usize;
                let children = &self.nodes[first..first + node.children as usize];
                match children.binary_search_by_key(&byte, |c| c.byte) {
                    Ok(i) => first + i,
                    Err(_) => 0,
                }
            };
            len += 1;
        }
    }
}
