use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{atomic::{AtomicBool, Ordering}, Arc, Mutex};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

const PID_FILE: &str = "/tmp/vox_clip.pid";
const MODEL_PATH: &str = "/home/sflan/models/ggml-large-v3-turbo.bin"; // Update to your path

fn main() {
    if Path::new(PID_FILE).exists() {
        // --- TOGGLE OFF: Stop the active recording process ---
        let pid = fs::read_to_string(PID_FILE).unwrap().trim().to_string();
        Command::new("kill").args(["-2", &pid]).output().unwrap(); // Send SIGINT
        return;
    }

    // --- TOGGLE ON: Start Recording ---
    fs::write(PID_FILE, std::process::id().to_string()).unwrap();
    println!("Listening... Press hotkey again to stop.");

    // Shared thread-safe vector for raw 16kHz f32 audio samples
    let audio_buffer = Arc::new(Mutex::new(Vec::<f32>::new()));
    let audio_buffer_clone = audio_buffer.clone();

    // Signal flag to stop recording loop
    let running = Arc::new(AtomicBool::new(true));
    let running_ctrlc = running.clone();
    let running_stream = running.clone();

    // Set up the SIGINT (Ctrl+C) handler to break the recording loop gracefully
    ctrlc::set_handler(move || {
        running_ctrlc.store(false, Ordering::SeqCst);
    }).expect("Error setting signal handler");

    // Initialize audio device via CPAL
    let host = cpal::default_host();
    let device = host.default_input_device().expect("No input device found");
    
    // Whisper natively expects 16000Hz Mono F32
    let config = cpal::StreamConfig {
        channels: 1,
        sample_rate: cpal::SampleRate(16000),
        buffer_size: cpal::BufferSize::Default,
    };

    let stream = device.build_input_stream(
        &config,
        move |data: &[f32], _: &cpal::InputCallbackInfo| {
            if running_stream.load(Ordering::SeqCst) {
                audio_buffer_clone.lock().unwrap().extend_from_slice(data);
            }
        },
        |err| eprintln!("Audio stream error: {}", err),
        None
    ).expect("Failed to build input stream");

    stream.play().expect("Failed to play audio stream");

    // Block main thread until the second invocation sends SIGINT
    while running.load(Ordering::SeqCst) {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }

    // Explicitly drop stream to release audio device hardware
    drop(stream);
    println!("\nRecording stopped. Transcribing...");

    // Retrieve full audio data from RAM
    let samples = audio_buffer.lock().unwrap();
    if samples.is_empty() {
        cleanup();
        return;
    }

    // --- Whisper Inference Phase ---
    let params = WhisperContextParameters::default();
    let ctx = WhisperContext::new_with_params(MODEL_PATH, params)
        .expect("Failed to load Whisper model");
    let mut state = ctx.create_state().expect("Failed to create Whisper state");
    // Set up greedy sampling
    let mut w_params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    w_params.set_n_threads(4);
    w_params.set_single_segment(true); // Optimized for short dictation fragments

    // Run the native inference pipeline
    state.full(w_params, &samples).expect("Failed to run Whisper inference");

// Aggregate tokens into a single String
    let mut full_text = String::new();
    
    let num_segments = state.full_n_segments();
    for i in 0..num_segments {
        // get_segment_text returns a Result<&str, WhisperError>
        if let Some(segment) = state.get_segment(i) {
            if let Ok(text) = segment.to_str() {
                full_text.push_str(text);
            }
        }
    }

    let clean_text = full_text.trim();
    if !clean_text.is_empty() {
        pipe_to_clipboard(clean_text);
        send_notification(clean_text);
    }

    cleanup();
}

fn pipe_to_clipboard(text: &str) {
    if let Ok(mut child) = Command::new("wl-copy")
        .stdin(Stdio::piped())
        .spawn() 
    {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(text.as_bytes());
        }
        let _ = child.wait();
    }
}

fn send_notification(text: &str) {
    let truncated = if text.len() > 60 { format!("{}...", &text[..60]) } else { text.to_string() };
    let _ = Command::new("notify-send")
        .args(["Dictation Copied", &truncated])
        .output();
}

fn cleanup() {
    if Path::new(PID_FILE).exists() {
        let _ = fs::remove_file(PID_FILE);
    }
}

