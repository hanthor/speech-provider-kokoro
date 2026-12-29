// SPDX-License-Identifier: GPL-3.0-or-later

use crate::espeak::Phonemizer;
use ort::session::Session;
use ort::value::Tensor;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex, Once};

pub const SAMPLE_RATE: u32 = 24000;
const STYLE_DIM: usize = 256;
const SPLIT_AT: usize = 400;
const SILENCE_THRESHOLD: f32 = 0.01;
const TRIM_MARGIN: usize = SAMPLE_RATE as usize / 100;

static VOCAB: LazyLock<HashMap<char, i64>> = LazyLock::new(|| {
    let raw: HashMap<String, i64> = serde_json::from_str(include_str!("vocab.json")).expect("vocab.json");
    raw.into_iter().filter_map(|(k, v)| (k.chars().count() == 1).then(|| (k.chars().next().unwrap(), v))).collect()
});

pub fn init_runtime(library: &Path) -> Result<(), String> {
    static INIT: Once = Once::new();
    let mut result = Ok(());
    INIT.call_once(|| {
        result = ort::init_from(library.to_string_lossy().into_owned())
            .commit()
            .map(|_| ())
            .map_err(|e| format!("cannot load onnxruntime from {}: {e}", library.display()));
    });
    result
}

pub struct Engine {
    session: Mutex<Session>,
    voices_path: PathBuf,
    phonemizer: Phonemizer,
}

impl Engine {
    pub fn load(model: &Path, voices: &Path, espeak_data: Option<&Path>) -> Result<Engine, String> {
        let mut builder = Session::builder().map_err(|e| e.to_string())?;
        if let Some(n) = std::env::var("KOKORO_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|n| *n > 0) {
            builder = builder.with_intra_threads(n).map_err(|e| e.to_string())?;
        }
        let session = builder
            .commit_from_file(model)
            .map_err(|e| format!("cannot load {}: {e}", model.display()))?;
        Ok(Engine {
            session: Mutex::new(session),
            voices_path: voices.to_path_buf(),
            phonemizer: Phonemizer::new(espeak_data)?,
        })
    }

    pub fn style(&self, voice: &str) -> Result<Style, String> {
        read_style(&self.voices_path, voice)
    }

    pub fn phonemes(&self, text: &str, language: &str) -> Result<String, String> {
        let phonemes = self.phonemizer.phonemize(text, language)?;
        Ok(phonemes.split_whitespace().collect::<Vec<_>>().join(" "))
    }

    pub fn infer(&self, batch: &str, style: &Style, speed: f32) -> Result<Vec<f32>, String> {
        let mut tokens: Vec<i64> = vec![0];
        tokens.extend(batch.chars().filter_map(|c| VOCAB.get(&c).copied()));
        let spoken = tokens.len() - 1;
        if spoken == 0 {
            return Ok(Vec::new());
        }
        tokens.push(0);
        let row = style.row(spoken);
        let n = tokens.len() as i64;
        let tokens = Tensor::from_array(([1i64, n], tokens)).map_err(|e| e.to_string())?;
        let style = Tensor::from_array(([1i64, STYLE_DIM as i64], row.to_vec())).map_err(|e| e.to_string())?;
        let speed = Tensor::from_array(([1i64], vec![speed])).map_err(|e| e.to_string())?;
        let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let outputs = session
            .run(ort::inputs!["tokens" => tokens, "style" => style, "speed" => speed])
            .map_err(|e| e.to_string())?;
        let (_, audio) = outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        Ok(trim_silence(audio))
    }
}

pub struct Style(Vec<f32>);

impl Style {
    fn row(&self, tokens: usize) -> &[f32] {
        let rows = self.0.len() / STYLE_DIM;
        let index = tokens.clamp(1, rows) - 1;
        &self.0[index * STYLE_DIM..(index + 1) * STYLE_DIM]
    }
}

pub fn voice_ids(path: &Path) -> Result<Vec<String>, String> {
    let archive = zip::ZipArchive::new(File::open(path).map_err(|e| format!("{}: {e}", path.display()))?)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let mut ids: Vec<String> = archive
        .file_names()
        .filter_map(|n| n.strip_suffix(".npy").map(String::from))
        .collect();
    ids.sort();
    Ok(ids)
}

fn read_style(path: &Path, voice: &str) -> Result<Style, String> {
    let mut archive = zip::ZipArchive::new(File::open(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let mut entry = archive.by_name(&format!("{voice}.npy")).map_err(|e| format!("voice `{voice}`: {e}"))?;
    let mut bytes = Vec::new();
    entry.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    parse_npy_f32(&bytes).map(Style)
}

fn parse_npy_f32(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(String::from("not an npy file"));
    }
    let (header_len, start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        _ => (u32::from_le_bytes(bytes[8..12].try_into().map_err(|_| "short npy")?) as usize, 12),
    };
    let header = std::str::from_utf8(bytes.get(start..start + header_len).ok_or("short npy")?).map_err(|e| e.to_string())?;
    if !header.contains("'<f4'") || header.contains("True") {
        return Err(format!("unsupported npy header {header}"));
    }
    let data = &bytes[start + header_len..];
    if data.len() % (4 * STYLE_DIM) != 0 || data.is_empty() {
        return Err(String::from("unexpected voice shape"));
    }
    Ok(data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

fn trim_silence(audio: &[f32]) -> Vec<f32> {
    let first = audio.iter().position(|s| s.abs() > SILENCE_THRESHOLD);
    let last = audio.iter().rposition(|s| s.abs() > SILENCE_THRESHOLD);
    match (first, last) {
        (Some(a), Some(b)) => audio[a.saturating_sub(TRIM_MARGIN)..(b + 1 + TRIM_MARGIN).min(audio.len())].to_vec(),
        _ => Vec::new(),
    }
}

/// Cuts a phoneme string into batches the model accepts, at punctuation or spaces.
pub fn split_batches(phonemes: &str) -> Vec<String> {
    let chars: Vec<char> = phonemes.chars().collect();
    let mut batches = Vec::new();
    let mut start = 0;
    while start < chars.len() {
        let mut end = (start + SPLIT_AT).min(chars.len());
        if end < chars.len() {
            let window = &chars[start..end];
            let cut = window
                .iter()
                .rposition(|c| ".!?;:,—…".contains(*c))
                .or_else(|| window.iter().rposition(|c| *c == ' '))
                .map(|i| start + i + 1);
            if let Some(cut) = cut.filter(|c| *c > start) {
                end = cut;
            }
        }
        let batch: String = chars[start..end].iter().collect::<String>().trim().to_string();
        if !batch.is_empty() {
            batches.push(batch);
        }
        start = end;
    }
    batches
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_loads() {
        assert!(VOCAB.len() > 100);
        assert_eq!(VOCAB.get(&' '), Some(&16));
    }

    #[test]
    fn short_text_is_one_batch() {
        assert_eq!(split_batches("həlˈoʊ wˈɜːld."), vec!["həlˈoʊ wˈɜːld."]);
    }

    #[test]
    fn long_text_is_split_at_punctuation_within_the_limit() {
        let sentence = "a".repeat(150);
        let text = format!("{sentence}, {sentence}, {sentence}, {sentence}.");
        let batches = split_batches(&text);
        assert!(batches.len() >= 2);
        assert!(batches.iter().all(|b| b.chars().count() <= SPLIT_AT));
        assert_eq!(batches.join(" ").replace(' ', "").len(), text.replace(' ', "").len());
    }

    #[test]
    fn style_row_is_clamped_to_the_table() {
        let style = Style((0..STYLE_DIM * 3).map(|i| (i / STYLE_DIM) as f32).collect());
        assert_eq!(style.row(1)[0], 0.0);
        assert_eq!(style.row(2)[0], 1.0);
        assert_eq!(style.row(500)[0], 2.0);
    }

    #[test]
    fn npy_header_is_parsed() {
        let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (1, 256), }";
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        bytes.extend((header.len() as u16).to_le_bytes());
        bytes.extend(header.as_bytes());
        bytes.extend((0..STYLE_DIM).flat_map(|i| (i as f32).to_le_bytes()));
        assert_eq!(parse_npy_f32(&bytes).unwrap().len(), STYLE_DIM);
    }

    #[test]
    fn silence_is_trimmed_with_a_margin() {
        let mut audio = vec![0.0; 5000];
        audio.extend(vec![0.5; 100]);
        audio.extend(vec![0.0; 5000]);
        assert_eq!(trim_silence(&audio).len(), 100 + 2 * TRIM_MARGIN);
        assert!(trim_silence(&[0.0; 100]).is_empty());
    }
}
