use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::Command;
use std::sync::{atomic::{AtomicBool, Ordering}, Arc, Mutex};
use std::time::Duration;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

const PID_FILE: &str = "/tmp/vox_clip.pid";
const MODEL_PATH: &str = "/home/sflan/models/ggml-large-v3-turbo.bin";

struct Config {
    sample_rate: u32,
    max_chunk_secs: usize,
    silence_threshold: f32,
    overlap_secs: usize,
    hangover_ms: u64,
}

impl Config {
    fn from_args() -> Self {
        let mut cfg = Config { sample_rate: 16000, max_chunk_secs: 30, silence_threshold: 0.01, overlap_secs: 1, hangover_ms: 400 };
        let args: Vec<String> = std::env::args().collect();
        let mut i = 1;
        while i < args.len() {
            match args[i].as_str() {
                "--sample-rate" => {
                    cfg.sample_rate = args.get(i + 1)
                        .and_then(|v| v.parse().ok())
                        .unwrap_or_else(|| { eprintln!("--sample-rate requires a value"); std::process::exit(1); });
                    i += 2;
                }
                "--max-chunk-secs" => {
                    cfg.max_chunk_secs = args.get(i + 1)
                        .and_then(|v| v.parse().ok())
                        .unwrap_or_else(|| { eprintln!("--max-chunk-secs requires a value"); std::process::exit(1); });
                    i += 2;
                }
                "--hangover-ms" => {
                    cfg.hangover_ms = args.get(i + 1)
                        .and_then(|v| v.parse().ok())
                        .unwrap_or_else(|| { eprintln!("--hangover-ms requires a value"); std::process::exit(1); });
                    i += 2;
                }
                "--silence-threshold" => {
                    cfg.silence_threshold = args.get(i + 1)
                        .and_then(|v| v.parse().ok())
                        .unwrap_or_else(|| { eprintln!("--silence-threshold requires a value"); std::process::exit(1); });
                    i += 2;
                }
                "--overlap-secs" => {
                    cfg.overlap_secs = args.get(i + 1)
                        .and_then(|v| v.parse().ok())
                        .unwrap_or_else(|| { eprintln!("--overlap-secs requires a value"); std::process::exit(1); });
                    i += 2;
                }
                "--help" | "-h" => {
                    eprintln!("Usage: vox-clip [OPTIONS]");
                    eprintln!("  --sample-rate <Hz>        Audio sample rate (default: 16000)");
                    eprintln!("  --hangover-ms <ms>        Silence after speech before cutting (default: 400)");
                    eprintln!("  --silence-threshold <f>   RMS below this is treated as silence (default: 0.01)");
                    eprintln!("  --overlap-secs <s>        Audio overlap prepended to each chunk (default: 1)");
                    eprintln!("  --max-chunk-secs <s>      Force a cut after this many seconds of speech (default: 30)");
                    std::process::exit(0);
                }
                other => {
                    eprintln!("Unknown option: {}", other);
                    std::process::exit(1);
                }
            }
        }
        cfg
    }
}

fn main() {
    if Path::new(PID_FILE).exists() {
        // --- TOGGLE OFF: Stop the active recording process ---
        let pid = fs::read_to_string(PID_FILE).unwrap().trim().to_string();
        Command::new("kill").args(["-2", &pid]).output().unwrap();
        return;
    }

    // --- TOGGLE ON: Start Recording ---
    let cfg = Config::from_args();
    fs::write(PID_FILE, std::process::id().to_string()).unwrap();

    eprintln!("Loading model...");
    let ctx = WhisperContext::new_with_params(MODEL_PATH, WhisperContextParameters::default())
        .expect("Failed to load Whisper model");

    let audio_buffer: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::new()));
    let running = Arc::new(AtomicBool::new(true));

    let running_ctrlc = running.clone();
    ctrlc::set_handler(move || {
        running_ctrlc.store(false, Ordering::SeqCst);
    }).expect("Error setting signal handler");

    let audio_stream = audio_buffer.clone();
    let running_stream = running.clone();

    let host = cpal::default_host();
    let device = host.default_input_device().expect("No input device found");
    let config = cpal::StreamConfig {
        channels: 1,
        sample_rate: cpal::SampleRate(cfg.sample_rate),
        buffer_size: cpal::BufferSize::Default,
    };

    let stream = device.build_input_stream(
        &config,
        move |data: &[f32], _: &cpal::InputCallbackInfo| {
            if running_stream.load(Ordering::SeqCst) {
                audio_stream.lock().unwrap().extend_from_slice(data);
            }
        },
        |err| eprintln!("Audio stream error: {}", err),
        None,
    ).expect("Failed to build input stream");

    stream.play().expect("Failed to play audio stream");
    eprintln!("Listening... (invoke again to stop)\n");

    // --- Transcription thread: process audio in chunks, print as we go ---
    let audio_transcribe = audio_buffer.clone();
    let running_transcribe = running.clone();
    let sample_rate = cfg.sample_rate;
    let max_chunk_secs = cfg.max_chunk_secs;
    let silence_threshold = cfg.silence_threshold;
    let overlap_secs = cfg.overlap_secs;
    let hangover_ms = cfg.hangover_ms;
    let transcribe_handle = std::thread::spawn(move || {
        let mut state = ctx.create_state().expect("Failed to create Whisper state");
        let mut processed: usize = 0;

        // VAD parameters
        let frame_samples = (sample_rate as usize * 30) / 1000; // 30 ms per VAD frame
        let hangover_frames = ((hangover_ms as usize) + 29) / 30; // frames of silence before cut
        let min_speech_frames = 3;  // ~90 ms — ignore noise bursts shorter than this
        let max_chunk_samples = sample_rate as usize * max_chunk_secs;
        let overlap_samples = sample_rate as usize * overlap_secs;

        let mut overlap_audio: Vec<f32> = Vec::new();
        let mut context_text = String::new();

        // VAD state
        let mut speech_buf: Vec<f32> = Vec::new();
        let mut speech_started = false;
        let mut speech_frames = 0usize;
        let mut silent_frames = 0usize;

        'outer: loop {
            std::thread::sleep(Duration::from_millis(10));

            let still_running = running_transcribe.load(Ordering::SeqCst);

            let new_samples: Vec<f32> = {
                let buf = audio_transcribe.lock().unwrap();
                let available = buf.len() - processed;
                if available == 0 {
                    if !still_running { break 'outer; }
                    continue;
                }
                // While running, only consume complete 30ms frames so VAD is consistent.
                // On stop, consume everything so no audio is discarded.
                let take = if still_running {
                    (available / frame_samples) * frame_samples
                } else {
                    available
                };
                if take == 0 {
                    if !still_running { break 'outer; }
                    continue;
                }
                let s = buf[processed..processed + take].to_vec();
                processed += take;
                s
            };

            // Run each 30ms frame through the VAD state machine.
            let mut offset = 0;
            while offset < new_samples.len() {
                let end = (offset + frame_samples).min(new_samples.len());
                let frame = &new_samples[offset..end];
                offset = end;

                if !is_silent(frame, silence_threshold) {
                    // Speech frame
                    speech_started = true;
                    speech_frames += 1;
                    silent_frames = 0;
                    speech_buf.extend_from_slice(frame);
                } else if speech_started {
                    // Silence after speech — keep in buffer so the tail of the utterance is
                    // complete, and count towards hangover.
                    silent_frames += 1;
                    speech_buf.extend_from_slice(frame);
                }
                // Leading silence before any speech: discard.

                let hangover_expired = speech_started
                    && silent_frames >= hangover_frames
                    && speech_frames >= min_speech_frames;
                let max_exceeded = speech_buf.len() >= max_chunk_samples;

                if hangover_expired || max_exceeded {
                    let chunk: Vec<f32> = [overlap_audio.as_slice(), speech_buf.as_slice()].concat();
                    let text = transcribe_chunk(&mut state, &chunk, &context_text);
                    if !text.is_empty() {
                        print!("{}", text);
                        std::io::stdout().flush().ok();
                        context_text.push_str(&text);
                        if context_text.len() > 200 {
                            let trim = context_text.len() - 200;
                            context_text = context_text[trim..].to_string();
                        }
                    }
                    overlap_audio = if speech_buf.len() > overlap_samples {
                        speech_buf[speech_buf.len() - overlap_samples..].to_vec()
                    } else {
                        speech_buf.clone()
                    };
                    speech_buf.clear();
                    speech_started = false;
                    speech_frames = 0;
                    silent_frames = 0;
                }
            }

            if !still_running {
                // Flush whatever speech is in the buffer.
                if speech_started && speech_frames >= min_speech_frames {
                    let chunk: Vec<f32> = [overlap_audio.as_slice(), speech_buf.as_slice()].concat();
                    let text = transcribe_chunk(&mut state, &chunk, &context_text);
                    if !text.is_empty() {
                        print!("{}", text);
                        std::io::stdout().flush().ok();
                    }
                }
                break 'outer;
            }
        }
    });

    while running.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(50));
    }

    drop(stream);
    eprintln!("\n[stopped — finishing transcription...]");
    transcribe_handle.join().ok();
    println!();

    cleanup();
}

fn is_silent(samples: &[f32], threshold: f32) -> bool {
    if samples.is_empty() {
        return true;
    }
    let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt();
    rms < threshold
}

fn transcribe_chunk(state: &mut whisper_rs::WhisperState, samples: &[f32], prompt: &str) -> String {
    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    params.set_n_threads(4);
    params.set_single_segment(false);
    // With a prompt we rely on linguistic context instead of internal state carry-over.
    params.set_no_context(true);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    if !prompt.is_empty() {
        params.set_initial_prompt(prompt);
    }

    if state.full(params, samples).is_err() {
        return String::new();
    }

    let mut text = String::new();
    let n = state.full_n_segments();
    for i in 0..n {
        if let Some(seg) = state.get_segment(i) {
            if let Ok(s) = seg.to_str() {
                text.push_str(s);
            }
        }
    }
    text
}

fn cleanup() {
    if Path::new(PID_FILE).exists() {
        let _ = fs::remove_file(PID_FILE);
    }
}


