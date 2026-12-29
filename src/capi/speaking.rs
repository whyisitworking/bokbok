//! A piece of speech that the caller may look at until the next call.
use super::c_string;
use crate::speech::Speech;
use std::ffi::{c_char, CString};

#[derive(Default)]
pub struct Latest {
    speech: Speech,
    /// Its words, whose texts are in `word_texts`.
    words: Vec<BbWord>,
    word_texts: Vec<CString>,
}

impl Latest {
    pub fn set(&mut self, speech: Speech) {
        self.words.clear();
        self.word_texts = speech.words().iter().map(|word| c_string(word.text())).collect();
        self.words.extend(speech.words().iter().zip(&self.word_texts).map(|(word, text)| {
            let (source, samples) = (word.source(), word.samples());
            BbWord {
                text: text.as_ptr(),
                text_start: source.start as i64,
                text_end: source.end as i64,
                start: samples.start as i64,
                end: samples.end as i64,
            }
        }));
        self.speech = speech;
    }

    pub fn samples(&self) -> &[f32] {
        self.speech.samples()
    }

    pub fn words(&self) -> &[BbWord] {
        &self.words
    }
}

/// `bb_word` in the header.
#[repr(C)]
pub struct BbWord {
    pub text: *const c_char,
    pub text_start: i64,
    pub text_end: i64,
    pub start: i64,
    pub end: i64,
}
