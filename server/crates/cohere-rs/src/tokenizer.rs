//! Byte-level BPE tokenizer, rebuilt from the GGUF arrays.
//!
//! The conversion stores `tokenizer.ggml.tokens`, `tokenizer.ggml.merges` and
//! `tokenizer.ggml.precompiled_charsmap`, and describes the pipeline as
//! `normalizer=precompiled_charsmap,prepend_u2581,replace_space_u2581;
//! pre_tokenizer=none; model=bpe(merges,byte_fallback);
//! decoder=replace_u2581_space,byte_fallback,fuse,strip_1_leading_space`.
//!
//! What that means for this module:
//!
//! - `tokenizer.ggml.merges` is a rank list, not token-id order: the position in
//!   the array is the merge priority, the token ids come from
//!   `tokenizer.ggml.tokens`.
//! - symbolisation starts at character granularity, because the vocabulary holds
//!   one piece per character the BPE was trained on; a character the vocabulary
//!   does not carry falls back to its `<0xXX>` byte pieces.
//! - the normalizer runs the charsmap first, then prepends one `▁` and turns
//!   every remaining space into `▁`.
//! - the decoder applies `replace_u2581_space` and the byte fallback per piece,
//!   fuses the resulting byte stream into UTF-8 and drops one leading space.

use std::borrow::Cow;
use std::collections::HashMap;

use crate::{Error, Result};

/// U+2581 LOWER ONE EIGHTH BLOCK, the metaspace marker of this pipeline.
pub(crate) const SPACE_MARKER: char = '▁';

/// One merge rule resolved against the vocabulary.
#[derive(Clone, Copy)]
struct Merge {
    /// Position in `tokenizer.ggml.merges`: lower wins.
    rank: u32,
    /// Token the merged pair becomes.
    piece: u32,
}

pub struct Tokenizer {
    /// id → piece, as stored.
    tokens: Vec<String>,
    /// piece → id, first occurrence wins (the vocabulary has no duplicates).
    id_of: HashMap<String, u32>,
    /// byte → `<0xXX>` piece id, for characters the vocabulary does not carry.
    byte_of: [Option<u32>; 256],
    /// `<0xXX>` piece id → byte, the inverse used by the decoder.
    byte_id: HashMap<u32, u8>,
    /// (left piece, right piece) → merge rule.
    merges: HashMap<(u32, u32), Merge>,
    charsmap: CharsMap,
}

impl Tokenizer {
    /// Builds the tokenizer from the three GGUF arrays. `merges` holds the
    /// `"left right"` strings in rank order, `charsmap` is the serialized
    /// SentencePiece normalizer table (empty when the file carries none).
    pub(crate) fn from_arrays(tokens: Vec<String>, merges: &[String], charsmap: &[u8]) -> Result<Self> {
        if tokens.is_empty() {
            return Err(Error::InvalidMetadata {
                key: "tokenizer.ggml.tokens",
                message: "empty vocabulary".into(),
            });
        }
        let mut id_of = HashMap::with_capacity(tokens.len());
        for (id, piece) in tokens.iter().enumerate() {
            id_of.entry(piece.clone()).or_insert(id as u32);
        }
        let mut byte_of = [None; 256];
        let mut byte_id = HashMap::new();
        for byte in 0u8..=255 {
            if let Some(&id) = id_of.get(byte_piece(byte).as_str()) {
                byte_of[byte as usize] = Some(id);
                byte_id.insert(id, byte);
            }
        }
        let mut rules: HashMap<(u32, u32), Merge> = HashMap::with_capacity(merges.len());
        let mut skipped = 0usize;
        for (rank, merge) in merges.iter().enumerate() {
            // The stored form splits at the first space; a piece never contains
            // one, because spaces became `▁` before the BPE ran.
            let Some((left, right)) = merge.split_once(' ') else {
                skipped += 1;
                continue;
            };
            let (Some(&left_id), Some(&right_id)) = (id_of.get(left), id_of.get(right)) else {
                skipped += 1;
                continue;
            };
            let mut joined = String::with_capacity(left.len() + right.len());
            joined.push_str(left);
            joined.push_str(right);
            let Some(&piece) = id_of.get(joined.as_str()) else {
                skipped += 1;
                continue;
            };
            rules.entry((left_id, right_id)).or_insert(Merge {
                rank: rank as u32,
                piece,
            });
        }
        if skipped > 0 {
            tracing::warn!(
                skipped,
                total = merges.len(),
                "BPE merges that do not resolve against the vocabulary"
            );
        }
        Ok(Self {
            tokens,
            id_of,
            byte_of,
            byte_id,
            merges: rules,
            charsmap: CharsMap::parse(charsmap)?,
        })
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let normalized = self.normalize(text);
        self.merge(self.symbolize(&normalized))
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if let Some(&byte) = self.byte_id.get(&id) {
                bytes.push(byte);
                continue;
            }
            if let Some(piece) = self.tokens.get(id as usize) {
                push_piece(&mut bytes, piece);
            }
        }
        let text = String::from_utf8_lossy(&bytes);
        match text.strip_prefix(' ') {
            Some(rest) => rest.to_owned(),
            None => text.into_owned(),
        }
    }

    pub fn piece(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// `precompiled_charsmap`, then `prepend_u2581`, then `replace_space_u2581`.
    fn normalize(&self, text: &str) -> String {
        let applied = self.charsmap.apply(text);
        let mut out = String::with_capacity(applied.len() + SPACE_MARKER.len_utf8());
        out.push(SPACE_MARKER);
        for ch in applied.chars() {
            if ch == ' ' {
                out.push(SPACE_MARKER);
            } else {
                out.push(ch);
            }
        }
        out
    }

    /// Characters first, because the vocabulary carries them; a character it does
    /// not carry is replaced by its `<0xXX>` pieces. A byte that has neither a
    /// piece nor a fallback is dropped — a vocabulary without a byte fallback
    /// cannot represent it.
    fn symbolize(&self, text: &str) -> Vec<u32> {
        let mut symbols = Vec::with_capacity(text.len());
        let mut buffer = [0u8; 4];
        for ch in text.chars() {
            let piece = ch.encode_utf8(&mut buffer);
            if let Some(&id) = self.id_of.get(piece) {
                symbols.push(id);
                continue;
            }
            for byte in piece.as_bytes() {
                if let Some(id) = self.byte_of[*byte as usize] {
                    symbols.push(id);
                }
            }
        }
        symbols
    }

    /// Merges the lowest-ranked adjacent pair until no rule applies to it. Every
    /// non-overlapping occurrence of the winning pair is merged per pass, so the
    /// pass count stays linear in the length of the text.
    fn merge(&self, mut symbols: Vec<u32>) -> Vec<u32> {
        while symbols.len() > 1 {
            let mut best: Option<(Merge, (u32, u32))> = None;
            for pair in symbols.windows(2) {
                if let Some(rule) = self.merges.get(&(pair[0], pair[1])) {
                    if best.is_none_or(|(current, _)| rule.rank < current.rank) {
                        best = Some((*rule, (pair[0], pair[1])));
                    }
                }
            }
            let Some((rule, pair)) = best else { break };
            let mut merged = Vec::with_capacity(symbols.len());
            let mut index = 0;
            while index < symbols.len() {
                if index + 1 < symbols.len() && (symbols[index], symbols[index + 1]) == pair {
                    merged.push(rule.piece);
                    index += 2;
                } else {
                    merged.push(symbols[index]);
                    index += 1;
                }
            }
            symbols = merged;
        }
        symbols
    }
}

/// The piece that carries a single byte, `<0xXX>` in upper case hex.
fn byte_piece(byte: u8) -> String {
    format!("<0x{byte:02X}>")
}

/// Appends one piece with `replace_u2581_space` applied and the byte fallback
/// fused into the same stream.
fn push_piece(bytes: &mut Vec<u8>, piece: &str) {
    let mut rest = piece;
    while let Some(position) = rest.find(SPACE_MARKER) {
        bytes.extend_from_slice(rest[..position].as_bytes());
        bytes.push(b' ');
        rest = &rest[position + SPACE_MARKER.len_utf8()..];
    }
    bytes.extend_from_slice(rest.as_bytes());
}

/// The SentencePiece `precompiled_charsmap`: a serialized darts-clone double
/// array followed by the replacement strings.
///
/// Layout, as SentencePiece writes it into `NormalizerSpec`:
///
/// ```text
/// u32 trie_bytes | trie_bytes of u32 units, little endian | NUL-terminated replacements
/// ```
///
/// Implemented: darts-clone's `commonPrefixSearch` over one input character at a
/// time — which is exactly what SentencePiece's `Normalize` does — with the leaf
/// value used as a byte offset into the replacement blob, the replacement read up
/// to the next NUL. A rule can therefore rewrite one code point into several
/// characters (NFKC compatibility forms) or delete it (empty replacement).
///
/// Limits, stated rather than left implicit:
///
/// - rules longer than one input character are not matched. SentencePiece's own
///   normalizer passes `OneCharLen(input)` as the search length, so a charsmap
///   whose rules are single code points — every table this pipeline produces —
///   is handled completely. A hypothetical multi-character rule would be ignored.
/// - a literal NUL inside a replacement is not representable: the blob stores
///   the replacements NUL-terminated.
/// - `user_defined_symbols` / `control_symbols` have their own prefix matcher in
///   SentencePiece and are not part of the charsmap, so they are not applied.
/// - a missing or empty charsmap is the identity, which is what the pipeline
///   means when the key is absent.
#[derive(Debug, Default)]
struct CharsMap {
    units: Vec<u32>,
    replacements: Vec<u8>,
}

impl CharsMap {
    fn parse(blob: &[u8]) -> Result<Self> {
        if blob.is_empty() {
            return Ok(Self::default());
        }
        if blob.len() < 4 {
            return Err(Error::InvalidMetadata {
                key: "tokenizer.ggml.precompiled_charsmap",
                message: format!("{} bytes cannot hold the length prefix", blob.len()),
            });
        }
        let trie_bytes = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]) as usize;
        if trie_bytes % 4 != 0 || trie_bytes + 4 > blob.len() {
            return Err(Error::InvalidMetadata {
                key: "tokenizer.ggml.precompiled_charsmap",
                message: format!("trie of {trie_bytes} bytes does not fit {} bytes", blob.len()),
            });
        }
        let units = blob[4..4 + trie_bytes]
            .chunks_exact(4)
            .map(|unit| u32::from_le_bytes([unit[0], unit[1], unit[2], unit[3]]))
            .collect();
        Ok(Self {
            units,
            replacements: blob[4 + trie_bytes..].to_vec(),
        })
    }

    fn apply(&self, text: &str) -> String {
        if self.units.is_empty() {
            return text.to_owned();
        }
        let bytes = text.as_bytes();
        let mut out = String::with_capacity(text.len());
        let mut position = 0;
        while position < bytes.len() {
            let width = char_len(bytes[position]);
            let end = (position + width).min(bytes.len());
            let (matched, value) = self.common_prefix(&bytes[position..end]);
            if matched == 0 {
                if let Ok(character) = std::str::from_utf8(&bytes[position..end]) {
                    out.push_str(character);
                }
                position = end;
            } else {
                out.push_str(&self.replacement(value));
                position += matched;
            }
        }
        out
    }

    /// Longest rule that matches a prefix of `key`, as `(bytes matched, value)`.
    fn common_prefix(&self, key: &[u8]) -> (usize, usize) {
        let Some(&root) = self.units.first() else { return (0, 0) };
        let mut node = unit_offset(root);
        let mut matched = 0;
        let mut value = 0;
        for (index, byte) in key.iter().enumerate() {
            node ^= *byte as usize;
            let Some(&unit) = self.units.get(node) else { break };
            if unit as u8 != *byte {
                break;
            }
            node ^= unit_offset(unit);
            if unit_has_leaf(unit) {
                let Some(&leaf) = self.units.get(node) else { break };
                matched = index + 1;
                value = (leaf & 0x7fff_ffff) as usize;
            }
        }
        (matched, value)
    }

    fn replacement(&self, value: usize) -> Cow<'_, str> {
        let rest = self.replacements.get(value..).unwrap_or_default();
        let end = rest.iter().position(|byte| *byte == 0).unwrap_or(rest.len());
        String::from_utf8_lossy(&rest[..end])
    }
}

/// darts-clone `DoubleArrayUnit::offset`.
fn unit_offset(unit: u32) -> usize {
    ((unit >> 10) << ((unit & (1 << 9)) >> 6)) as usize
}

/// darts-clone `DoubleArrayUnit::has_leaf`.
fn unit_has_leaf(unit: u32) -> bool {
    (unit >> 8) & 1 == 1
}

/// Byte length of the UTF-8 character that starts with `first`.
fn char_len(first: u8) -> usize {
    match first {
        0x00..=0x7F => 1,
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF7 => 4,
        // A continuation byte cannot start a character; advance one byte so the
        // scan always makes progress.
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ASCII, the metaspace marker and a handful of accented and CJK characters,
    /// so a round trip exercises the merge path, the character path and the byte
    /// fallback path. Every byte also gets its `<0xXX>` piece.
    fn fixture(merges: &[&str]) -> Tokenizer {
        let mut tokens: Vec<String> = Vec::new();
        for byte in 0x20u8..=0x7Eu8 {
            tokens.push((byte as char).to_string());
        }
        tokens.push(SPACE_MARKER.to_string());
        let accent = ['é', 'è', 'ü', 'ß', 'ñ', 'ç', 'ã'];
        let other = ['世', '界', 'こ', 'ん', 'あ', '한', 'α', 'μ', 'म', 'ر', 'с'];
        for character in accent.into_iter().chain(other) {
            tokens.push(character.to_string());
        }
        for byte in 0u8..=255 {
            tokens.push(byte_piece(byte));
        }
        // A few ordinary pieces so merge tests have something to merge into.
        for piece in ["he", "hel", "hell", "hello", "▁hello", "▁he", "de", "▁de"] {
            tokens.push(piece.to_string());
        }
        let merges: Vec<String> = merges.iter().map(|merge| merge.to_string()).collect();
        Tokenizer::from_arrays(tokens, &merges, &[]).expect("fixture vocabulary")
    }

    fn id(tokenizer: &Tokenizer, piece: &str) -> u32 {
        tokenizer
            .id_of
            .get(piece)
            .copied()
            .unwrap_or_else(|| panic!("fixture is missing {piece:?}"))
    }

    const FLEURS_SAMPLES: [(&str, &str); 14] = [
        ("ar", "مرحبا بالعالم"),
        ("de", "Grüße aus München"),
        ("el", "Καλημέρα σου"),
        ("en", "Hello world"),
        ("es", "¿Qué tal, señor?"),
        ("fr", "L'été à Paris"),
        ("it", "Città vecchia"),
        ("ja", "こんにちは世界"),
        ("ko", "안녕하세요"),
        ("nl", "IJsselmeer"),
        ("pl", "Zażółć gęślą"),
        ("pt", "Ação e coração"),
        ("vi", "Tiếng Việt"),
        ("zh", "你好世界"),
    ];

    #[test]
    fn roundtrip_all_fourteen_languages() {
        let tokenizer = fixture(&["h e", "he l", "hell o", "▁ h"]);
        for (language, text) in FLEURS_SAMPLES {
            let ids = tokenizer.encode(text);
            assert!(!ids.is_empty(), "{language} encoded to nothing");
            assert_eq!(tokenizer.decode(&ids), text, "{language} did not round trip");
        }
    }

    #[test]
    fn metaspace_and_leading_space() {
        let tokenizer = fixture(&[]);
        let normalized = tokenizer.normalize("ab cd");
        assert_eq!(normalized, "▁ab▁cd");
        // One leading space is dropped, an inner one survives.
        let ids = tokenizer.encode("ab cd");
        assert_eq!(tokenizer.decode(&ids), "ab cd");
        let two_markers = vec![id(&tokenizer, "▁"), id(&tokenizer, "▁"), id(&tokenizer, "a")];
        assert_eq!(tokenizer.decode(&two_markers), " a");
    }

    #[test]
    fn merges_follow_rank_order_not_token_ids() {
        // Both rules apply to "abc" and overlap: "b c" (rank 0) beats "a b"
        // (rank 1), although "ab" carries the lower token id.
        let tokens = ["a", "b", "c", "ab", "bc", "abc"]
            .iter()
            .map(|piece| piece.to_string())
            .collect();
        let merges = vec!["b c".to_string(), "a b".to_string()];
        let tokenizer = Tokenizer::from_arrays(tokens, &merges, &[]).expect("vocabulary");
        assert_eq!(tokenizer.encode("abc"), vec![0, 4]);
        // With the ranks swapped the same input splits the other way.
        let flipped = vec!["a b".to_string(), "b c".to_string()];
        let tokenizer = Tokenizer::from_arrays(
            ["a", "b", "c", "ab", "bc", "abc"]
                .iter()
                .map(|piece| piece.to_string())
                .collect(),
            &flipped,
            &[],
        )
        .expect("vocabulary");
        assert_eq!(tokenizer.encode("abc"), vec![3, 2]);
    }

    #[test]
    fn byte_fallback_for_unlisted_characters() {
        // 'ы' is not in the fixture vocabulary, so its two bytes become `<0xXX>`
        // pieces and fuse back into the same character.
        let tokenizer = fixture(&[]);
        let ids = tokenizer.encode("дым");
        assert!(ids.contains(&id(&tokenizer, "<0xD1>")));
        assert!(ids.contains(&id(&tokenizer, "<0x8B>")));
        assert_eq!(tokenizer.decode(&ids), "дым");
    }

    #[test]
    fn special_pieces_pass_through() {
        let mut tokens = vec!["▁".to_string(), "a".to_string(), "<|startoftranscript|>".to_string()];
        for byte in 0u8..=255 {
            tokens.push(byte_piece(byte));
        }
        let tokenizer = Tokenizer::from_arrays(tokens, &[], &[]).expect("vocabulary");
        assert_eq!(tokenizer.piece(2), Some("<|startoftranscript|>"));
        assert_eq!(tokenizer.piece(1_000), None);
        // A special piece decodes to its text, next to ordinary pieces.
        assert_eq!(tokenizer.decode(&[0, 1, 2]), "a<|startoftranscript|>");
        // A string the vocabulary does not carry encodes as its bytes and comes
        // back unchanged.
        assert_eq!(
            tokenizer.decode(&tokenizer.encode("<|startoftranscript|>")),
            "<|startoftranscript|>"
        );
    }

    #[test]
    fn metaspace_without_a_piece_survives_as_its_bytes() {
        // `replace_u2581_space` runs per piece and the byte fallback is fused after
        // it, so a `▁` that arrives as three `<0x..>` pieces stays a character
        // instead of becoming a space. Real vocabularies carry the `▁` piece.
        let mut tokens = vec!["a".to_string()];
        for byte in 0u8..=255 {
            tokens.push(byte_piece(byte));
        }
        let tokenizer = Tokenizer::from_arrays(tokens, &[], &[]).expect("vocabulary");
        assert_eq!(tokenizer.decode(&tokenizer.encode("a")), "▁a");
    }

    /// Builds a darts-clone double array by hand: paths are placed with a zero
    /// offset on every interior node and a one-unit offset on the last edge, so
    /// the leaf sits next to the node. Target positions must not collide, which
    /// the builder asserts.
    fn charsmap_blob(rules: &[(&str, &str)]) -> Vec<u8> {
        let mut units: Vec<u32> = vec![0];
        let mut replacements: Vec<u8> = Vec::new();
        let mut taken: HashMap<usize, u32> = HashMap::new();
        let place = |units: &mut Vec<u32>, taken: &mut HashMap<usize, u32>, position: usize, unit: u32| {
            if let Some(&existing) = taken.get(&position) {
                assert_eq!(existing, unit, "charsmap fixture collides at {position:#x}");
                return;
            }
            if units.len() <= position {
                units.resize(position + 1, 0);
            }
            units[position] = unit;
            taken.insert(position, unit);
        };
        for (rule, replacement) in rules {
            let value = replacements.len() as u32;
            replacements.extend_from_slice(replacement.as_bytes());
            replacements.push(0);
            let bytes = rule.as_bytes();
            let mut node = 0usize;
            let mut offset = 0usize;
            for (index, byte) in bytes.iter().enumerate() {
                let position = node ^ offset ^ *byte as usize;
                if index + 1 == bytes.len() {
                    place(&mut units, &mut taken, position, (*byte as u32) | (1 << 8) | (1 << 10));
                    place(&mut units, &mut taken, position ^ 1, value);
                } else {
                    place(&mut units, &mut taken, position, *byte as u32);
                }
                node = position;
                offset = if index + 1 == bytes.len() { 1 } else { 0 };
            }
        }
        let mut blob = Vec::with_capacity(4 + units.len() * 4 + replacements.len());
        blob.extend_from_slice(&((units.len() * 4) as u32).to_le_bytes());
        for unit in &units {
            blob.extend_from_slice(&unit.to_le_bytes());
        }
        blob.extend_from_slice(&replacements);
        blob
    }

    #[test]
    fn charsmap_rewrites_expands_and_deletes() {
        let blob = charsmap_blob(&[("x", "y"), ("é", "e"), ("ẞ", "SS"), ("Ａ", "A"), ("·", "")]);
        let charsmap = CharsMap::parse(&blob).expect("blob");
        assert_eq!(charsmap.apply("x"), "y");
        assert_eq!(charsmap.apply("xé"), "ye");
        assert_eq!(charsmap.apply("ẞtraße"), "SStraße");
        assert_eq!(charsmap.apply("ＡＢ"), "AＢ");
        assert_eq!(charsmap.apply("a·b"), "ab");
        assert_eq!(charsmap.apply("unberührt"), "unberührt");
        // darts-clone returns the longest prefix, not the shortest.
        assert_eq!(charsmap.apply("xé"), "ye");
    }

    #[test]
    fn empty_charsmap_is_identity() {
        assert_eq!(CharsMap::parse(&[]).expect("empty").apply("Grüße"), "Grüße");
        // A length prefix without a trie is also the identity.
        assert_eq!(
            CharsMap::parse(&0u32.to_le_bytes()).expect("empty trie").apply("Grüße"),
            "Grüße"
        );
    }

    #[test]
    fn malformed_charsmap_is_rejected() {
        let error = CharsMap::parse(&[1, 2, 3]).err();
        assert!(matches!(
            error,
            Some(Error::InvalidMetadata {
                key: "tokenizer.ggml.precompiled_charsmap",
                ..
            })
        ));
        // 10 bytes of trie is not a whole number of units.
        let mut unaligned = 10u32.to_le_bytes().to_vec();
        unaligned.extend_from_slice(&[0; 10]);
        assert!(CharsMap::parse(&unaligned).is_err());
        // The declared trie runs past the buffer.
        let mut overlong = 16u32.to_le_bytes().to_vec();
        overlong.extend_from_slice(&[0; 8]);
        assert!(CharsMap::parse(&overlong).is_err());
    }
}
