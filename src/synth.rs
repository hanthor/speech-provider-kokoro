// SPDX-License-Identifier: GPL-3.0-or-later
//
// One Synthesize request. The request thread phonemizes and runs the model
// sentence by sentence; a writer thread streams the audio and events to the
// client's pipe. Inference of the next sentence overlaps the playback of the
// last, and the first audio goes out when the first sentence is ready.
//
// Cancel: libspiel cancels by closing the read end of the pipe. The writer
// polls it before every write and the request thread before every model run.

use crate::audio::{pitch_factor, to_s16le, Resampler};
use crate::kokoro::{self, Engine, SAMPLE_RATE};
use crate::text::{self, Piece};
use crate::voices::{self, Assets};
use speechprovider::{EventType, StreamWriter};
use std::os::fd::{OwnedFd, RawFd};
use std::path::PathBuf;
use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Instant;

/// Must not exceed PIPE_BUF: libspeechprovider's reader does one read() per
/// field and does not retry short reads, and only writes up to PIPE_BUF are atomic.
const AUDIO_FRAME_BYTES: usize = 4096;
const SENTENCE_PAUSE_MS: u32 = 250;
const CLAUSE_PAUSE_MS: u32 = 120;
const QUEUED_MESSAGES: usize = 3;
const MIN_SPEED: f32 = 0.5;
const MAX_SPEED: f32 = 2.0;

pub fn debug_enabled() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("KOKORO_PROVIDER_DEBUG").is_some());
    *ON
}

macro_rules! debug {
    ($($arg:tt)*) => {
        if crate::synth::debug_enabled() {
            eprintln!("[speech-provider-kokoro {:?}] {}", std::thread::current().id(), format!($($arg)*));
        }
    };
}

pub fn peer_closed(fd: RawFd) -> bool {
    let mut pfd = libc::pollfd { fd, events: 0, revents: 0 };
    let r = unsafe { libc::poll(&mut pfd, 1, 0) };
    r > 0 && (pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0
}

pub struct Runtime {
    pub dirs: Vec<PathBuf>,
    pub onnxruntime: PathBuf,
    pub espeak_data: Option<PathBuf>,
    engine: Mutex<Option<Arc<Engine>>>,
}

impl Runtime {
    pub fn new(dirs: Vec<PathBuf>, onnxruntime: PathBuf, espeak_data: Option<PathBuf>) -> Runtime {
        Runtime { dirs, onnxruntime, espeak_data, engine: Mutex::new(None) }
    }

    pub fn assets(&self) -> Option<Assets> {
        voices::find_assets(&self.dirs)
    }

    fn engine(&self) -> Result<Arc<Engine>, String> {
        let mut slot = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(engine) = slot.as_ref() {
            return Ok(engine.clone());
        }
        let assets = self.assets().ok_or("no Kokoro model and voices found")?;
        let started = Instant::now();
        kokoro::init_runtime(&self.onnxruntime)?;
        let engine = Arc::new(Engine::load(&assets.model, &assets.voices, self.espeak_data.as_deref())?);
        debug!("loaded {} in {:?}", assets.model.display(), started.elapsed());
        *slot = Some(engine.clone());
        Ok(engine)
    }
}

pub struct Request {
    pub fd: OwnedFd,
    pub text: String,
    pub voice: String,
    pub pitch: f32,
    pub rate: f32,
    pub is_ssml: bool,
}

enum Message {
    Audio(Vec<f32>),
    Event { kind: EventType, start: u32, end: u32, name: String },
}

fn silence(ms: u32) -> Vec<f32> {
    vec![0.0; (SAMPLE_RATE as u64 * ms as u64 / 1000) as usize]
}

fn pause_after(batch: &str) -> u32 {
    match batch.chars().last() {
        Some('.' | '!' | '?' | '…') => SENTENCE_PAUSE_MS,
        Some(',' | ';' | ':' | '—') => CLAUSE_PAUSE_MS,
        _ => 0,
    }
}

fn write_stream(rx: Receiver<Message>, raw_fd: RawFd, pitch: f64, started: Instant) {
    let writer = StreamWriter::new(raw_fd);
    writer.send_stream_header();
    let mut resampler = Resampler::new(pitch);
    let (mut shifted, mut bytes) = (Vec::new(), Vec::new());
    let mut first_audio = None;
    for message in rx {
        if peer_closed(raw_fd) {
            debug!("cancelled after {:?}", started.elapsed());
            return;
        }
        match message {
            Message::Event { kind, start, end, name } => writer.send_event(kind, start, end, &name),
            Message::Audio(samples) => {
                shifted.clear();
                resampler.process(&samples, &mut shifted);
                bytes.clear();
                to_s16le(&shifted, &mut bytes);
                for frame in bytes.chunks(AUDIO_FRAME_BYTES) {
                    if peer_closed(raw_fd) {
                        debug!("cancelled after {:?}", started.elapsed());
                        return;
                    }
                    writer.send_audio(frame);
                    first_audio.get_or_insert_with(Instant::now);
                }
            }
        }
    }
    debug!("done in {:?}, first audio after {:?}", started.elapsed(), first_audio.map(|t| t - started));
}

pub fn run(req: Request, runtime: &Runtime) {
    let started = Instant::now();
    let raw_fd = std::os::fd::IntoRawFd::into_raw_fd(req.fd);
    let pitch = pitch_factor(req.pitch);
    let (tx, rx) = sync_channel(QUEUED_MESSAGES);
    let writer = std::thread::Builder::new()
        .name(String::from("writer"))
        .spawn(move || write_stream(rx, raw_fd, pitch, started))
        .expect("spawn writer");

    if let Err(e) = produce(&req.text, &req.voice, req.rate, pitch, req.is_ssml, runtime, raw_fd, &tx) {
        eprintln!("speech-provider-kokoro: {e}");
    }
    drop(tx);
    let _ = writer.join();
}

#[allow(clippy::too_many_arguments)]
fn produce(
    text: &str,
    voice: &str,
    rate: f32,
    pitch: f64,
    is_ssml: bool,
    runtime: &Runtime,
    fd: RawFd,
    tx: &std::sync::mpsc::SyncSender<Message>,
) -> Result<(), String> {
    let language = voices::espeak_voice_for(voice).ok_or_else(|| format!("unknown voice `{voice}`"))?;
    let engine = runtime.engine()?;
    let style = engine.style(voice)?;
    let speed = (if rate.is_finite() { rate.clamp(0.1, 10.0) } else { 1.0 } / pitch as f32).clamp(MIN_SPEED, MAX_SPEED);
    let pieces = if is_ssml { text::ssml(text) } else { text::plain(text) };

    for piece in pieces {
        if peer_closed(fd) {
            return Ok(());
        }
        let sent = match piece {
            Piece::Mark { name, pos } => tx.send(Message::Event { kind: EventType::Mark, start: pos, end: pos, name }),
            Piece::Break { ms } => tx.send(Message::Audio(silence(ms))),
            Piece::Sentence { text, start, end } => {
                if tx.send(Message::Event { kind: EventType::Sentence, start, end, name: String::new() }).is_err() {
                    return Ok(());
                }
                let phonemes = engine.phonemes(&text, language)?;
                for batch in kokoro::split_batches(&phonemes) {
                    if peer_closed(fd) {
                        return Ok(());
                    }
                    let mut audio = engine.infer(&batch, &style, speed)?;
                    audio.extend(silence(pause_after(&batch)));
                    if tx.send(Message::Audio(audio)).is_err() {
                        return Ok(());
                    }
                }
                Ok(())
            }
        };
        if sent.is_err() {
            return Ok(());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pauses_follow_punctuation() {
        assert_eq!(pause_after("həlˈoʊ."), SENTENCE_PAUSE_MS);
        assert_eq!(pause_after("həlˈoʊ,"), CLAUSE_PAUSE_MS);
        assert_eq!(pause_after("həlˈoʊ"), 0);
    }

    #[test]
    fn silence_has_the_requested_length() {
        assert_eq!(silence(250).len(), 6000);
    }

    #[test]
    fn closed_pipe_is_detected() {
        let mut fds = [0; 2];
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        assert!(!peer_closed(fds[1]));
        unsafe { libc::close(fds[0]) };
        assert!(peer_closed(fds[1]));
        unsafe { libc::close(fds[1]) };
    }
}
