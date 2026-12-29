// SPDX-License-Identifier: GPL-3.0-or-later

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;
use std::sync::Mutex;

const AUDIO_OUTPUT_SYNCHRONOUS: c_int = 2;
const INITIALIZE_DONT_EXIT: c_int = 0x8000;
const CHARS_UTF8: c_int = 1;
const PHONEMES_IPA: c_int = 0x02;

extern "C" {
    fn espeak_Initialize(output: c_int, buflength: c_int, path: *const c_char, options: c_int) -> c_int;
    fn espeak_SetVoiceByName(name: *const c_char) -> c_int;
    fn espeak_TextToPhonemes(textptr: *mut *const c_void, textmode: c_int, phonememode: c_int) -> *const c_char;
}

const PUNCTUATION: &str = ";:,.!?¡¿—…\"«»“”()";

pub struct Phonemizer {
    state: Mutex<Option<String>>,
}

impl Phonemizer {
    pub fn new(data_dir: Option<&Path>) -> Result<Phonemizer, String> {
        let path = data_dir.map(|p| CString::new(p.as_os_str().as_encoded_bytes()).unwrap());
        let rate = unsafe {
            espeak_Initialize(
                AUDIO_OUTPUT_SYNCHRONOUS,
                0,
                path.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
                INITIALIZE_DONT_EXIT,
            )
        };
        if rate < 0 {
            return Err(String::from("espeak_Initialize failed"));
        }
        Ok(Phonemizer { state: Mutex::new(None) })
    }

    pub fn phonemize(&self, text: &str, language: &str) -> Result<String, String> {
        let mut current = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if current.as_deref() != Some(language) {
            let name = CString::new(language).map_err(|_| String::from("bad language"))?;
            if unsafe { espeak_SetVoiceByName(name.as_ptr()) } != 0 {
                return Err(format!("espeak-ng has no voice `{language}`"));
            }
            *current = Some(language.to_string());
        }
        let mut out = String::new();
        let mut run = String::new();
        for c in text.chars() {
            if PUNCTUATION.contains(c) {
                out.push_str(&clause_phonemes(&run));
                run.clear();
                out.push(c);
            } else {
                run.push(c);
            }
        }
        out.push_str(&clause_phonemes(&run));
        Ok(out)
    }
}

fn clause_phonemes(text: &str) -> String {
    let text = text.trim();
    if text.is_empty() {
        return String::new();
    }
    let c_text = CString::new(text.replace('\0', " ")).unwrap();
    let mut cursor = c_text.as_ptr() as *const c_void;
    let mut clauses: Vec<String> = Vec::new();
    while !cursor.is_null() {
        let ptr = unsafe { espeak_TextToPhonemes(&mut cursor, CHARS_UTF8, PHONEMES_IPA) };
        if ptr.is_null() {
            break;
        }
        let clause = unsafe { CStr::from_ptr(ptr) }.to_string_lossy();
        clauses.push(strip_language_switch(clause.trim()));
    }
    clauses.join(" ")
}

fn strip_language_switch(phonemes: &str) -> String {
    let mut out = String::with_capacity(phonemes.len());
    let mut rest = phonemes;
    while let Some(open) = rest.find('(') {
        let Some(close) = rest[open..].find(')') else { break };
        let flag = &rest[open + 1..open + close];
        if flag.chars().all(|c| c.is_ascii_alphabetic() || c == '-') {
            out.push_str(&rest[..open]);
            rest = &rest[open + close + 1..];
        } else {
            out.push_str(&rest[..open + 1]);
            rest = &rest[open + 1..];
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_switch_flags_are_removed() {
        assert_eq!(strip_language_switch("a(en)bʊk(fr-fr)"), "abʊk");
        assert_eq!(strip_language_switch("a(1)b"), "a(1)b");
    }
}
