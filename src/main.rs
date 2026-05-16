use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::Command;
use std::sync::{atomic::{AtomicBool, Ordering}, Arc, Mutex};
use std::time::{Duration, Instant};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

const PID_FILE: &str = "/tmp/vox_clip.pid";
const MODEL_PATH: &str = "/home/sflan/models/ggml-large-v3-turbo.bin";

struct Config {
    sample_rate: u32,
    chunk_secs: usize,
    silence_threshold: f32,
}

impl Config {
    fn from_args() -> Self {
        let mut cfg = Config { sample_rate: 16000, chunk_secs: 2, silence_threshold: 0.01 };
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
                "--chunk-secs" => {
                    cfg.chunk_secs = args.get(i + 1)
                        .and_then(|v| v.parse().ok())
                        .unwrap_or_else(|| { eprintln!("--chunk-secs requires a value"); std::process::exit(1); });
                    i += 2;
                }
                "--silence-threshold" => {
                    cfg.silence_threshold = args.get(i + 1)
                        .and_then(|v| v.parse().ok())
                        .unwrap_or_else(|| { eprintln!("--silence-threshold requires a value"); std::process::exit(1); });
                    i += 2;
                }
                "--help" | "-h" => {
                    eprintln!("Usage: vox-clip [OPTIONS]");
                    eprintln!("  --sample-rate <Hz>        Audio sample rate (default: 16000)");
                    eprintln!("  --chunk-secs <s>          Seconds of audio per inference chunk (default: 2)");
                    eprintln!("  --silence-threshold <f>   RMS below this is treated as silence (default: 0.01)");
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
    let chunk_secs = cfg.chunk_secs;
    let silence_threshold = cfg.silence_threshold;
    let transcribe_handle = std::thread::spawn(move || {
        let mut state = ctx.create_state().expect("Failed to create Whisper state");
        let mut processed: usize = 0;
        let chunk_samples = sample_rate as usize * chunk_secs;
        let mut deadline = Instant::now() + Duration::from_secs(chunk_secs as u64);

        loop {
            std::thread::sleep(Duration::from_millis(50));

            let still_running = running_transcribe.load(Ordering::SeqCst);
            let available = audio_transcribe.lock().unwrap().len() - processed;

            // Process when a full chunk is ready, the deadline passed, or recording stopped
            let should_process = available >= chunk_samples
                || Instant::now() >= deadline
                || (!still_running && available > 0);

            if should_process && available > 0 {
                let chunk: Vec<f32> = {
                    let buf = audio_transcribe.lock().unwrap();
                    buf[processed..].to_vec()
                };

                let text = if is_silent(&chunk, silence_threshold) {
                    String::new()
                } else {
                    transcribe_chunk(&mut state, &chunk)
                };
                if !text.is_empty() {
                    print!("{}", text);
                    std::io::stdout().flush().ok();
                }
                processed += chunk.len();
                deadline = Instant::now() + Duration::from_secs(chunk_secs as u64);
            }

            if !still_running {
                break;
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

fn transcribe_chunk(state: &mut whisper_rs::WhisperState, samples: &[f32]) -> String {
    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    params.set_n_threads(4);
    params.set_single_segment(false);
    params.set_no_context(true);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);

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


