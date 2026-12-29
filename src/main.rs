// SPDX-License-Identifier: GPL-3.0-or-later
//
// Kokoro speech provider for Spiel: org.freedesktop.Speech.Provider at
// ai.kokoro.Speech.Provider, /ai/kokoro/Speech/Provider.

mod audio;
mod espeak;
mod kokoro;
#[macro_use]
mod synth;
mod text;
mod voices;

use speechprovider::VoiceFeature;
use std::future::pending;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use zbus::zvariant::OwnedFd;
use zbus::{dbus_interface, ConnectionBuilder};

static MODEL_DIR: &str = include_str!(concat!(env!("OUT_DIR"), "/model_path.txt"));
static ESPEAK_DATA_DIR: &str = include_str!(concat!(env!("OUT_DIR"), "/espeak_data_path.txt"));
static ONNXRUNTIME_LIBRARY: &str = include_str!(concat!(env!("OUT_DIR"), "/onnxruntime_path.txt"));

#[derive(Clone, Debug, zbus::DBusError)]
#[dbus_error(prefix = "ai.kokoro.Speech.Provider.Error")]
pub enum KokoroProviderError {
    Failed,
}

fn voice_features() -> VoiceFeature {
    VoiceFeature::EVENTS_SENTENCE
        | VoiceFeature::EVENTS_SSML_MARK
        | VoiceFeature::SSML_SAY_AS_TELEPHONE
        | VoiceFeature::SSML_SAY_AS_CHARACTERS
        | VoiceFeature::SSML_SAY_AS_CHARACTERS_GLYPHS
        | VoiceFeature::SSML_SUB
        | VoiceFeature::SSML_BREAK
        | VoiceFeature::SSML_SENTENCE_PARAGRAPH
}

fn env_path(name: &str, built_in: &str) -> Option<PathBuf> {
    std::env::var_os(name).map(PathBuf::from).or_else(|| (!built_in.is_empty()).then(|| PathBuf::from(built_in)))
}

struct Speaker {
    runtime: Arc<synth::Runtime>,
}

#[dbus_interface(name = "org.freedesktop.Speech.Provider")]
impl Speaker {
    #[dbus_interface(property)]
    async fn name(&self) -> String {
        "Kokoro".to_string()
    }

    #[dbus_interface(property)]
    async fn voices(&self) -> Vec<(String, String, String, u64, Vec<String>)> {
        let features = voice_features().bits() as u64;
        let Some(assets) = self.runtime.assets() else { return Vec::new() };
        voices::voices_in(&assets)
            .into_iter()
            .map(|v| {
                (
                    v.name,
                    v.identifier,
                    format!("audio/x-spiel,format=S16LE,channels=1,rate={}", kokoro::SAMPLE_RATE),
                    features,
                    vec![v.language_tag.to_string()],
                )
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    async fn synthesize(
        &self,
        fd: OwnedFd,
        utterance: &str,
        voice_id: &str,
        pitch: f32,
        rate: f32,
        is_ssml: bool,
        _language: &str,
    ) -> Result<(), KokoroProviderError> {
        debug!("synthesize voice={voice_id} pitch={pitch} rate={rate} ssml={is_ssml} len={}", utterance.len());
        let req = synth::Request {
            // SAFETY: into_raw_fd() hands over ownership of a valid descriptor
            fd: unsafe {
                <std::os::fd::OwnedFd as std::os::fd::FromRawFd>::from_raw_fd(std::os::fd::IntoRawFd::into_raw_fd(fd))
            },
            text: utterance.to_string(),
            voice: voice_id.to_string(),
            pitch,
            rate,
            is_ssml,
        };
        let runtime = self.runtime.clone();
        thread::Builder::new()
            .name(String::from("synth"))
            .spawn(move || synth::run(req, &runtime))
            .map_err(|_| KokoroProviderError::Failed)?;
        Ok(())
    }
}

#[async_std::main]
async fn main() -> zbus::Result<()> {
    let runtime = synth::Runtime::new(
        voices::assets_dirs(MODEL_DIR),
        env_path("KOKORO_ONNXRUNTIME", ONNXRUNTIME_LIBRARY).unwrap_or_else(|| PathBuf::from("libonnxruntime.so.1")),
        env_path("KOKORO_ESPEAK_DATA", ESPEAK_DATA_DIR),
    );
    let speaker = Speaker { runtime: Arc::new(runtime) };

    let _conn = ConnectionBuilder::session()?
        .name("ai.kokoro.Speech.Provider")?
        .serve_at("/ai/kokoro/Speech/Provider", speaker)?
        .build()
        .await?;

    pending::<()>().await;
    Ok(())
}
