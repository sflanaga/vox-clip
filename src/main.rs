use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::io::Write;
use std::sync::mpsc;
use std::time::{Duration, Instant};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContextParameters};

const MODEL_PATH: &str = "/home/sflan/models/ggml-large-v3-turbo.bin";

struct Config {
    sample_rate: u32,
    max_chunk_secs: usize,
    min_chunk_secs: usize,
    silence_threshold: f32,
    hangover_ms: u64,
}

impl Config {
    fn from_args() -> Self {
        let mut cfg = Config { sample_rate: 16000, max_chunk_secs: 30, min_chunk_secs: 5, silence_threshold: 0.01, hangover_ms: 400 };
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
                "--min-chunk-secs" => {
                    cfg.min_chunk_secs = args.get(i + 1)
                        .and_then(|v| v.parse().ok())
                        .unwrap_or_else(|| { eprintln!("--min-chunk-secs requires a value"); std::process::exit(1); });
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
                "--help" | "-h" => {
                    eprintln!("Usage: vox-clip [OPTIONS]");
                    eprintln!("  --sample-rate <Hz>        Audio sample rate (default: 16000)");
                    eprintln!("  --hangover-ms <ms>        Silence after speech before cutting (default: 400)");
                    eprintln!("  --silence-threshold <f>   RMS below this is treated as silence (default: 0.01)");
                    eprintln!("  --min-chunk-secs <s>      Minimum audio length before submitting to inference (default: 5)");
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
    let cfg = Config::from_args();

    eprintln!("Loading model...");
    let ctx = whisper_rs::WhisperContext::new_with_params(MODEL_PATH, WhisperContextParameters::default())
        .expect("Failed to load Whisper model");

    // ── Channel 1: cpal callback  →  VAD thread (30ms frames) ──────────────
    let (raw_tx, raw_rx) = mpsc::channel::<Vec<f32>>();

    // ── Channel 2: VAD thread  →  Inference thread (complete speech clips) ─
    let (clip_tx, clip_rx) = mpsc::sync_channel::<(Vec<f32>, String, Instant)>(1); // bounded: backpressure to VAD

    // ── Stage 1: audio capture ──────────────────────────────────────────────
    // The cpal callback sends each incoming buffer as a Vec<f32> down raw_tx.
    // When raw_tx is dropped the VAD thread's raw_rx will return Err and shut down.
    let host = cpal::default_host();
    let device = host.default_input_device().expect("No input device found");
    let stream_cfg = cpal::StreamConfig {
        channels: 1,
        sample_rate: cpal::SampleRate(cfg.sample_rate),
        buffer_size: cpal::BufferSize::Default,
    };
    let stream = device.build_input_stream(
        &stream_cfg,
        move |data: &[f32], _: &cpal::InputCallbackInfo| {
            let _ = raw_tx.send(data.to_vec());
        },
        |err| eprintln!("Audio stream error: {}", err),
        None,
    ).expect("Failed to build input stream");
    stream.play().expect("Failed to play audio stream");
    eprintln!("Listening... (Ctrl+C to stop)\n");

    // ── Stage 2: VAD thread ─────────────────────────────────────────────────
    // Receives raw frames, runs the VAD state machine, sends complete clips.
    let sample_rate      = cfg.sample_rate;
    let max_chunk_secs   = cfg.max_chunk_secs;
    let min_chunk_secs   = cfg.min_chunk_secs;
    let silence_threshold = cfg.silence_threshold;
    let hangover_ms      = cfg.hangover_ms;

    let vad_handle = std::thread::spawn(move || {
        let frame_samples     = (sample_rate as usize * 30) / 1000; // 30ms frames
        let hangover_frames   = ((hangover_ms as usize) + 29) / 30;
        let min_speech_frames = 3; // ~90ms — ignore noise bursts
        let max_chunk_samples = sample_rate as usize * max_chunk_secs;
        let min_chunk_samples = sample_rate as usize * min_chunk_secs;

        let mut speech_buf    = Vec::<f32>::new();
        let mut speech_started = false;
        let mut speech_frames  = 0usize;
        let mut silent_frames  = 0usize;
        let mut backpressure_logged = false;
        let mut speech_start: Instant = Instant::now(); // set when speech_started flips true

        // raw_rx.recv() blocks until a frame arrives or the sender (cpal stream)
        // is dropped (SIGINT → stream dropped in main).
        'outer: for incoming in &raw_rx {
            // Process incoming data one VAD frame at a time.
            let mut offset = 0;
            while offset < incoming.len() {
                let end = (offset + frame_samples).min(incoming.len());
                let frame = &incoming[offset..end];
                offset = end;

                if !is_silent(frame, silence_threshold) {
                    if !speech_started {
                        speech_start = Instant::now();
                    }
                    speech_started = true;
                    speech_frames += 1;
                    silent_frames = 0;
                    speech_buf.extend_from_slice(frame);
                } else if speech_started {
                    silent_frames += 1;
                    speech_buf.extend_from_slice(frame);
                }
                // Leading silence before any speech: discard.

                let hangover_expired = speech_started
                    && silent_frames >= hangover_frames
                    && speech_frames >= min_speech_frames;
                let max_exceeded = speech_buf.len() >= max_chunk_samples;

                if hangover_expired || max_exceeded {
                    let reason = if max_exceeded { "max duration" } else { "pause" };
                    let secs = speech_buf.len() as f32 / sample_rate as f32;

                    if max_exceeded {
                        // Safety valve: must send even if it means blocking briefly.
                        eprintln!("\n[{reason}] submitting {secs:.2}s to inference");
                        if clip_tx.send((std::mem::take(&mut speech_buf), reason.to_string(), speech_start)).is_err() {
                            break 'outer;
                        }
                        speech_started = false;
                        speech_frames = 0;
                        silent_frames = 0;
                    } else {
                        // Pause detected: only send if we have enough audio and inference isn't backed up.
                        if speech_buf.len() < min_chunk_samples {
                            // Too short — wait for more speech before submitting.
                            // Reset VAD state but keep speech_buf so next utterance appends to it.
                            speech_started = false;
                            speech_frames = 0;
                            silent_frames = 0;
                        } else {
                        match clip_tx.try_send((std::mem::take(&mut speech_buf), reason.to_string(), speech_start)) {
                            Ok(()) => {
                                eprintln!("\n[{reason}] submitting {secs:.2}s to inference");
                                speech_started = false;
                                speech_frames = 0;
                                silent_frames = 0;
                                backpressure_logged = false;
                            }
                            Err(mpsc::TrySendError::Full(returned)) => {
                                // Put the audio back and keep going.
                                speech_buf = returned.0;
                                if !backpressure_logged {
                                    eprintln!("\n[backpressure] inference busy, accumulating...");
                                    backpressure_logged = true;
                                }
                            }
                            Err(mpsc::TrySendError::Disconnected(_)) => break 'outer,
                        }
                        } // end min_chunk_samples check
                    }
                }
            }
        }

        // raw_rx drained — flush any remaining speech.
        if speech_started && speech_frames >= min_speech_frames {
            let secs = speech_buf.len() as f32 / sample_rate as f32;
            eprintln!("\n[stop] submitting {secs:.2}s to inference");
            let _ = clip_tx.send((speech_buf, "stop".to_string(), speech_start));
        }
        // clip_tx dropped here → inference thread's clip_rx will finish.
    });

    // ── Stage 3: inference thread ───────────────────────────────────────────
    // Blocks on clip_rx. While it processes a clip the VAD thread keeps running
    // and will queue the next clip — nothing is missed.
    let infer_handle = std::thread::spawn(move || {
        let mut state = ctx.create_state().expect("Failed to create Whisper state");
        let mut context_text = String::new();

        for (samples, _reason, chunk_start) in clip_rx {
            let text = transcribe_chunk(&mut state, &samples, &context_text);
            if !text.is_empty() {
                let latency_ms = chunk_start.elapsed().as_millis();
                let ts = chrono::Local::now().format("%H:%M:%S");
                print!("\n[{ts} +{latency_ms}ms] {}", text.trim_start());
                std::io::stdout().flush().ok();
                context_text.push_str(&text);
                if context_text.len() > 200 {
                    let trim = context_text.len() - 200;
                    context_text = context_text[trim..].to_string();
                }
            }
        }
    });

    // ── Main thread: wait for SIGINT then drain the pipeline ────────────────
    // Press count governs escalating shutdown:
    //   1st Ctrl-C → graceful: wait for threads to finish
    //   2nd Ctrl-C → forced:   2-second grace period then process::exit
    //   3rd Ctrl-C → immediate: process::exit right now
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
    let press_count = Arc::new(AtomicUsize::new(0));
    let pc = press_count.clone();
    ctrlc::set_handler(move || {
        let n = pc.fetch_add(1, Ordering::SeqCst) + 1;
        match n {
            1 => {
                eprint!("\n[Ctrl-C: stopping — finishing transcription... (Ctrl-C again to force)]\n");
                std::io::stderr().flush().ok();
            }
            2 => {
                eprint!("\n[Ctrl-C: forcing shutdown, exiting in 2s...]\n");
                std::io::stderr().flush().ok();
            }
            _ => {
                eprintln!("\n[Ctrl-C: immediate exit]");
                std::process::exit(130);
            }
        }
    }).expect("Error setting signal handler");

    // Wait for first Ctrl-C.
    while press_count.load(Ordering::SeqCst) == 0 {
        std::thread::sleep(Duration::from_millis(50));
    }

    drop(stream); // closes raw_tx inside cpal callback → VAD thread exits

    // Join both worker threads in background threads so we can apply a deadline.
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let dtx = done_tx.clone();
    std::thread::spawn(move || { vad_handle.join().ok(); dtx.send(()).ok(); });
    std::thread::spawn(move || { infer_handle.join().ok(); done_tx.send(()).ok(); });

    let mut force_deadline: Option<Instant> = None;
    let mut joined = 0usize;
    loop {
        match done_rx.try_recv() {
            Ok(()) => {
                joined += 1;
                if joined >= 2 { break; }
            }
            Err(mpsc::TryRecvError::Disconnected) => break,
            Err(mpsc::TryRecvError::Empty) => {}
        }

        if press_count.load(Ordering::SeqCst) >= 2 {
            let deadline = force_deadline.get_or_insert_with(|| Instant::now() + Duration::from_secs(2));
            if Instant::now() >= *deadline {
                eprintln!("[forced exit — transcription incomplete]");
                println!();
                std::process::exit(130);
            }
        }

        std::thread::sleep(Duration::from_millis(50));
    }
    println!();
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




