//! The models' symbols for phonemes, and their token ids.
//!
//! Derived from KittenTTS kittentts2_tiny/frontend (Copyright KittenML, Apache-2.0): `phonemize` and
//! `KittenTTS2Tiny._tokens`. Changed: ported to Rust. See THIRD_PARTY_NOTICES.md.
use super::data::{text, StrTable};
use crate::check;
use crate::error::Result;
use crate::weights::Weights;
use std::collections::HashMap;

/// The token before the first phoneme.
pub const START_TOKEN: i32 = 0;

/// The model's symbols and their token ids.
pub struct SymbolTable {
    ids: HashMap<char, i32>,
}

impl SymbolTable {
    /// Loads the table from the front end's data file.
    pub fn load(weights: &Weights) -> Result<Self> {
        let table = StrTable::open(weights, "vocab")?;
        check!(table.iter().all(|(_, id)| id.len() == 4), "bad vocab entry");
        let entry = |(symbol, id): (&[u8], &[u8])| {
            // symbols of several characters cannot occur in a phoneme string
            let [symbol] = <[char; 1]>::try_from(text(symbol).chars().collect::<Vec<_>>()).ok()?;
            Some((symbol, i32::from_le_bytes(*id.first_chunk()?)))
        };
        Ok(SymbolTable { ids: table.iter().filter_map(entry).collect() })
    }

    /// Whether the table has the symbol.
    pub fn contains(&self, symbol: char) -> bool {
        self.ids.contains_key(&symbol)
    }

    /// Whether a token stands for one of these symbols.
    pub fn is_any(&self, token: i32, symbols: &str) -> bool {
        symbols.chars().any(|symbol| self.ids.get(&symbol) == Some(&token))
    }

    /// The model input for a chunk (`_tokens`). Parentheses without a token of their own become commas.
    pub fn tokens(&self, chunk: &str, end_tokens: &[i32]) -> Vec<i32> {
        let id = |symbol| {
            let id = self.ids.get(&symbol);
            id.or_else(|| self.ids.get(&',').filter(|_| matches!(symbol, '(' | ')')))
        };
        let mut tokens = vec![START_TOKEN];
        tokens.extend(chunk.chars().filter_map(id));
        tokens.extend(end_tokens);
        tokens
    }
}

/// KittenTTS' spelling of a phoneme symbol, or `None` for symbols it left out.
pub fn fold(c: char) -> Option<char> {
    match c {
        // diacritics: dental, syllabic (below and above), non-syllabic
        '\u{32A}' | '\u{329}' | '\u{30D}' | '\u{32F}' => None,
        '\u{5}'..='\u{8}' | '{' | '}' | '[' | ']' | '¿' | '¡' => None,
        'ɭ' | 'ɫ' => Some('l'),
        'ɵ' => Some('ø'),
        // Greek epsilon for the IPA letter
        '\u{3B5}' => Some('\u{25B}'),
        '\u{202F}' => Some(' '),
        _ => Some(c),
    }
}
