// SPDX-License-Identifier: GPL-3.0-or-later

use crate::kokoro;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq)]
pub struct Assets {
    pub model: PathBuf,
    pub voices: PathBuf,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Voice {
    pub name: String,
    pub identifier: String,
    pub language_tag: &'static str,
    pub espeak_voice: &'static str,
}

struct Language {
    prefix: char,
    tag: &'static str,
    espeak: &'static str,
    label: &'static str,
}

// Japanese and Mandarin voices need Kokoro's own G2P (misaki), which the eSpeak NG phonemizer cannot replace.
const LANGUAGES: &[Language] = &[
    Language { prefix: 'a', tag: "en-US", espeak: "en-us", label: "American English" },
    Language { prefix: 'b', tag: "en-GB", espeak: "en-gb", label: "British English" },
    Language { prefix: 'e', tag: "es", espeak: "es", label: "Spanish" },
    Language { prefix: 'f', tag: "fr-FR", espeak: "fr-fr", label: "French" },
    Language { prefix: 'h', tag: "hi", espeak: "hi", label: "Hindi" },
    Language { prefix: 'i', tag: "it", espeak: "it", label: "Italian" },
    Language { prefix: 'p', tag: "pt-BR", espeak: "pt-br", label: "Brazilian Portuguese" },
];

pub fn assets_dirs(build_time: &str) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("KOKORO_MODEL_PATH") {
        dirs.extend(p.split(':').filter(|s| !s.is_empty()).map(PathBuf::from));
    }
    dirs.push(PathBuf::from(build_time));
    let home_data = std::env::var("XDG_DATA_HOME")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var("HOME").ok().map(|h| Path::new(&h).join(".local/share")));
    dirs.extend(home_data.map(|h| h.join("kokoro")));
    let data_dirs = std::env::var("XDG_DATA_DIRS")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| String::from("/usr/local/share:/usr/share"));
    dirs.extend(data_dirs.split(':').filter(|s| !s.is_empty()).map(|d| Path::new(d).join("kokoro")));
    dirs
}

fn first_with(dir: &Path, matches: impl Fn(&str) -> bool) -> Option<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.file_name().and_then(|n| n.to_str()).is_some_and(&matches))
        .collect();
    found.sort();
    found.into_iter().next()
}

pub fn find_assets(dirs: &[PathBuf]) -> Option<Assets> {
    dirs.iter().find_map(|dir| {
        Some(Assets {
            model: first_with(dir, |n| n.ends_with(".onnx"))?,
            voices: first_with(dir, |n| n.starts_with("voices") && n.ends_with(".bin"))?,
        })
    })
}

fn language_of(id: &str) -> Option<&'static Language> {
    let prefix = id.chars().next()?;
    LANGUAGES.iter().find(|l| l.prefix == prefix)
}

fn display_name(id: &str, language: &Language) -> String {
    let given = id.split_once('_').map_or(id, |(_, n)| n);
    let mut chars = given.chars();
    let capitalised: String = chars.next().into_iter().flat_map(char::to_uppercase).chain(chars).collect();
    format!("{capitalised} ({})", language.label)
}

pub fn voices_in(assets: &Assets) -> Vec<Voice> {
    let ids = match kokoro::voice_ids(&assets.voices) {
        Ok(ids) => ids,
        Err(e) => {
            eprintln!("speech-provider-kokoro: {e}");
            return Vec::new();
        }
    };
    ids.into_iter()
        .filter_map(|id| {
            let language = language_of(&id)?;
            Some(Voice {
                name: display_name(&id, language),
                identifier: id,
                language_tag: language.tag,
                espeak_voice: language.espeak,
            })
        })
        .collect()
}

pub fn espeak_voice_for(identifier: &str) -> Option<&'static str> {
    language_of(identifier).map(|l| l.espeak)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_carry_the_language() {
        let l = language_of("bf_emma").unwrap();
        assert_eq!(display_name("bf_emma", l), "Emma (British English)");
        assert_eq!(l.tag, "en-GB");
    }

    #[test]
    fn unsupported_languages_are_not_listed() {
        assert!(language_of("jf_alpha").is_none());
        assert!(language_of("zm_yunxi").is_none());
        assert_eq!(espeak_voice_for("am_adam"), Some("en-us"));
    }

    #[test]
    fn assets_are_found_by_extension() {
        let dir = std::env::temp_dir().join(format!("kokoro-assets-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(find_assets(&[dir.clone()]).is_none());
        std::fs::write(dir.join("kokoro-v1.0.int8.onnx"), b"").unwrap();
        std::fs::write(dir.join("voices-v1.0.bin"), b"").unwrap();
        let assets = find_assets(&[dir.clone()]).unwrap();
        assert!(assets.model.ends_with("kokoro-v1.0.int8.onnx"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
