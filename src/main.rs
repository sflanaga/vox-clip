use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::io::Write;
use std::sync::{Arc, Mutex};
use std::sync::mpsc;
use std::time::{Duration, Instant};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContextParameters};

// ── Status line ─────────────────────────────────────────────────────────────
// Shared snapshot updated by VAD and inference threads; rendered by the status
// thread to /dev/tty at ~10 Hz so it never interferes with stdout or stderr.

#[derive(Clone, Default)]
enum VadState { #[default] Listen, Speech, Parked, Backpressure }

#[derive(Clone, Default)]
struct StatusSnapshot {
    // VAD fields
    vad_state:        VadState,
    buf_secs:         f32,   // total audio in speech_buf
    speech_secs:      f32,   // speech portion of buf
    silence_secs:     f32,   // silence portion of buf
    hangover_left_ms: u64,   // ms remaining in hangover countdown (0 = not ticking)
    flush_left_secs:  f32,   // seconds until flush-silence fires (0 = not parked)
    // Inference fields
    inf_running:      bool,
    inf_clip_secs:    f32,   // duration of clip currently being processed
    inf_elapsed_secs: f32,   // how long the last completed inference took
    inf_start:        Option<Instant>, // set when inf starts, cleared when done
    clips_done:       u32,   // total clips fully processed
    // Uptime
    started:          Option<Instant>,
    stopping:         bool,   // true after first Ctrl-C
}

const MODEL_PATH: &str = "/home/sflan/models/ggml-large-v3-turbo.bin";

struct Config {
    sample_rate: u32,
    max_chunk_secs: usize,
    min_chunk_secs: usize,
    silence_threshold: f32,
    hangover_ms: u64,
    flush_silence_secs: f32,
    no_speech_threshold: f32,
    logprob_threshold: f32,
}

impl Config {
    fn from_args() -> Self {
        let mut cfg = Config { sample_rate: 16000, max_chunk_secs: 30, min_chunk_secs: 5, silence_threshold: 0.01, hangover_ms: 400, flush_silence_secs: 3.0, no_speech_threshold: 0.6, logprob_threshold: -1.0 };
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
                "--flush-silence-secs" => {
                    cfg.flush_silence_secs = args.get(i + 1)
                        .and_then(|v| v.parse().ok())
                        .unwrap_or_else(|| { eprintln!("--flush-silence-secs requires a value"); std::process::exit(1); });
                    i += 2;
                }
                "--no-speech-threshold" => {
                    cfg.no_speech_threshold = args.get(i + 1)
                        .and_then(|v| v.parse().ok())
                        .unwrap_or_else(|| { eprintln!("--no-speech-threshold requires a value"); std::process::exit(1); });
                    i += 2;
                }
                "--logprob-threshold" => {
                    cfg.logprob_threshold = args.get(i + 1)
                        .and_then(|v| v.parse().ok())
                        .unwrap_or_else(|| { eprintln!("--logprob-threshold requires a value"); std::process::exit(1); });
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
                    eprintln!("  --flush-silence-secs <s>  Flush parked buffer after this many seconds of silence (default: 3.0)");
                    eprintln!("  --no-speech-threshold <f> Suppress segment if no_speech_prob exceeds this (default: 0.6)");
                    eprintln!("  --logprob-threshold <f>   Suppress segment if avg token logprob below this (default: -1.0)");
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

    // ── Shared status snapshot ───────────────────────────────────────────────
    let status = Arc::new(Mutex::new(StatusSnapshot {
        started: Some(Instant::now()),
        ..Default::default()
    }));

    // ── Stage 2: VAD thread ─────────────────────────────────────────────────
    // Receives raw frames, runs the VAD state machine, sends complete clips.
    let sample_rate        = cfg.sample_rate;
    let max_chunk_secs     = cfg.max_chunk_secs;
    let min_chunk_secs     = cfg.min_chunk_secs;
    let silence_threshold  = cfg.silence_threshold;
    let hangover_ms        = cfg.hangover_ms;
    let flush_silence_secs = cfg.flush_silence_secs;
    let status_vad         = Arc::clone(&status);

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
        // When a buffer is parked (below min_chunk_secs), record when parking began so
        // we can force-flush if silence persists beyond flush_silence_secs.
        let mut park_start: Option<Instant> = None;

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
                    park_start = None; // new speech arrived — cancel flush timer
                    speech_buf.extend_from_slice(frame);
                } else if speech_started {
                    silent_frames += 1;
                    speech_buf.extend_from_slice(frame);
                } else if !speech_buf.is_empty() {
                    // Buffer is parked (speech_started == false but buf non-empty).
                    // Tick the flush timer; leading silence frames are discarded.
                    if park_start.is_none() {
                        park_start = Some(Instant::now());
                    }
                }
                // Leading silence with empty buffer: discard.

                // ── Update status snapshot ───────────────────────────────
                {
                    let buf_secs     = speech_buf.len() as f32 / sample_rate as f32;
                    let speech_secs  = speech_frames as f32 * 0.030;
                    let silence_secs = buf_secs - speech_secs;
                    let hangover_left_ms = if speech_started && silent_frames > 0 && silent_frames < hangover_frames {
                        ((hangover_frames - silent_frames) * 30) as u64
                    } else { 0 };
                    let flush_left_secs = park_start.map_or(0.0, |t| {
                        (flush_silence_secs - t.elapsed().as_secs_f32()).max(0.0)
                    });
                    let vad_state = if backpressure_logged {
                        VadState::Backpressure
                    } else if park_start.is_some() {
                        VadState::Parked
                    } else if speech_started {
                        VadState::Speech
                    } else {
                        VadState::Listen
                    };
                    if let Ok(mut s) = status_vad.lock() {
                        s.vad_state        = vad_state;
                        s.buf_secs         = buf_secs;
                        s.speech_secs      = speech_secs.max(0.0);
                        s.silence_secs     = silence_secs.max(0.0);
                        s.hangover_left_ms = hangover_left_ms;
                        s.flush_left_secs  = flush_left_secs;
                    }
                }

                let hangover_expired = speech_started
                    && silent_frames >= hangover_frames
                    && speech_frames >= min_speech_frames;
                let max_exceeded = speech_buf.len() >= max_chunk_samples;
                let flush_due = !speech_buf.is_empty()
                    && !speech_started
                    && park_start.map_or(false, |t| {
                        t.elapsed() >= Duration::from_secs_f32(flush_silence_secs)
                    });

                if hangover_expired || max_exceeded || flush_due {
                    let reason = if max_exceeded { "max duration" } else if flush_due { "flush-silence" } else { "pause" };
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
                        park_start = None;
                    } else if flush_due {
                        // Parked buffer has been silent too long — force submit regardless of min size.
                        eprintln!("\n[{reason}] submitting {secs:.2}s to inference");
                        match clip_tx.try_send((std::mem::take(&mut speech_buf), reason.to_string(), speech_start)) {
                            Ok(()) => {
                                speech_started = false;
                                speech_frames = 0;
                                silent_frames = 0;
                                park_start = None;
                                backpressure_logged = false;
                            }
                            Err(mpsc::TrySendError::Full(returned)) => {
                                speech_buf = returned.0;
                                // Reset park timer so we try again after another flush_silence_secs.
                                park_start = Some(Instant::now());
                                if !backpressure_logged {
                                    eprintln!("\n[backpressure] inference busy, accumulating...");
                                    backpressure_logged = true;
                                }
                            }
                            Err(mpsc::TrySendError::Disconnected(_)) => break 'outer,
                        }
                    } else {
                        // Pause detected: only send if we have enough audio and inference isn't backed up.
                        if speech_buf.len() < min_chunk_samples {
                            // Too short — park the buffer and start the flush timer.
                            speech_started = false;
                            speech_frames = 0;
                            silent_frames = 0;
                            // park_start will be set on the next silent frame (handled above).
                        } else {
                        match clip_tx.try_send((std::mem::take(&mut speech_buf), reason.to_string(), speech_start)) {
                            Ok(()) => {
                                eprintln!("\n[{reason}] submitting {secs:.2}s to inference");
                                speech_started = false;
                                speech_frames = 0;
                                silent_frames = 0;
                                park_start = None;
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

        // raw_rx drained — flush any remaining speech (including parked buffers).
        if !speech_buf.is_empty() && (speech_started || park_start.is_some()) && speech_frames >= min_speech_frames {
            let secs = speech_buf.len() as f32 / sample_rate as f32;
            eprintln!("\n[stop] submitting {secs:.2}s to inference");
            let _ = clip_tx.send((speech_buf, "stop".to_string(), speech_start));
        }
        // clip_tx dropped here → inference thread's clip_rx will finish.
    });

    // ── Stage 3: inference thread ───────────────────────────────────────────
    // Blocks on clip_rx. While it processes a clip the VAD thread keeps running
    // and will queue the next clip — nothing is missed.
    //
    // Open /dev/tty once here and share it with both the inference thread and the
    // status thread so all terminal writes are coordinated through one mutex.
    // If /dev/tty can't be opened (no controlling terminal), both threads fall back
    // to stdout (inference) or silent no-op (status).
    let tty_shared: Option<Arc<Mutex<std::fs::File>>> = std::fs::OpenOptions::new()
        .write(true)
        .open("/dev/tty")
        .ok()
        .map(|f| Arc::new(Mutex::new(f)));

    let status_inf   = Arc::clone(&status);
    let tty_inf      = tty_shared.as_ref().map(Arc::clone);
    let infer_sample_rate = cfg.sample_rate;
    let infer_handle = std::thread::spawn(move || {
        let mut state = ctx.create_state().expect("Failed to create Whisper state");
        let mut context_text = String::new();
        let no_speech_threshold = cfg.no_speech_threshold;
        let logprob_threshold   = cfg.logprob_threshold;

        for (samples, _reason, chunk_start) in clip_rx {
            let clip_secs = samples.len() as f32 / infer_sample_rate as f32;
            let inf_start = Instant::now();
            if let Ok(mut s) = status_inf.lock() {
                s.inf_running      = true;
                s.inf_clip_secs    = clip_secs;
                s.inf_elapsed_secs = 0.0;
                s.inf_start        = Some(inf_start);
            }
            let text = transcribe_chunk(&mut state, &samples, &context_text, no_speech_threshold, logprob_threshold);
            if let Ok(mut s) = status_inf.lock() {
                s.inf_running      = false;
                s.inf_elapsed_secs = inf_start.elapsed().as_secs_f32();
                s.inf_start        = None;
                s.clips_done      += 1;
            }
            if !text.is_empty() {
                let latency_ms = chunk_start.elapsed().as_millis();
                let ts = chrono::Local::now().format("%H:%M:%S");
                let line = format!("[{ts} +{latency_ms}ms] {}", text.trim_start());
                // Write through the shared tty so the status line is cleared first.
                // \r\x1b[K clears the current status, then the transcript line, then
                // \n moves to a fresh line so the next status tick has a clean row.
                if let Some(ref tw) = tty_inf {
                    if let Ok(mut f) = tw.lock() {
                        let _ = writeln!(f, "\r\x1b[K{line}");
                        let _ = f.flush();
                    }
                } else {
                    println!("{line}");
                    std::io::stdout().flush().ok();
                }
                if text != "[undecipherable]" {
                    context_text.push_str(&text);
                    if context_text.len() > 200 {
                        let trim = context_text.len() - 200;
                        context_text = context_text[trim..].to_string();
                    }
                }
            }
        }
    });

    // ── Status thread (writes to /dev/tty at 10 Hz) ─────────────────────────
    // Uses the shared tty_shared mutex so status and transcript never interleave.
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let status_running  = Arc::new(AtomicBool::new(true));
    let status_running2 = Arc::clone(&status_running);
    let status_tty      = Arc::clone(&status);
    let tty_status      = tty_shared.as_ref().map(Arc::clone);
    std::thread::spawn(move || {
        let tty_arc = match tty_status {
            Some(a) => a,
            None    => return, // no controlling terminal — silent no-op
        };
        while status_running2.load(Ordering::Relaxed) {
            let snap = match status_tty.lock() {
                Ok(s)  => s.clone(),
                Err(_) => { std::thread::sleep(Duration::from_millis(100)); continue; }
            };

            // ── Fixed-width columns so the line never jumps around ────────
            // VAD state: BACKPRESSURE is longest at 12 chars
            let vad_label = match snap.vad_state {
                VadState::Listen       => "LISTEN      ",
                VadState::Speech       => "SPEECH      ",
                VadState::Parked       => "PARKED      ",
                VadState::Backpressure => "BACKPRESSURE",
            };
            // Phase prefix replaces label when stopping.
            let phase = if snap.stopping { "STOPPING    " } else { vad_label };

            let uptime = snap.started.map_or(0, |t| t.elapsed().as_secs());
            let up_str = format!("{:02}:{:02}", uptime / 60, uptime % 60);

            // cut: always 9 chars wide (' cut:X.Xs' or 9 spaces)
            let hang_str = if snap.hangover_left_ms > 0 {
                format!(" cut:{:3.1}s", snap.hangover_left_ms as f32 / 1000.0)
            } else {
                "         ".to_string()
            };

            // flush: always 9 chars wide (' fl:X.Xs' or 9 spaces)
            let flush_str = if snap.flush_left_secs > 0.01 {
                format!(" fl:{:4.1}s", snap.flush_left_secs)
            } else {
                "         ".to_string()
            };

            // INF section: fixed layout regardless of RUNNING/IDLE
            let live_elapsed = snap.inf_start.map_or(snap.inf_elapsed_secs, |t| t.elapsed().as_secs_f32());
            let inf_state = if snap.inf_running { "RUNNING" } else { "IDLE   " };
            let clip_str  = if snap.inf_running {
                format!("clip:{:5.1}s", snap.inf_clip_secs)
            } else {
                "clip:  --- ".to_string()
            };
            let time_str  = format!("t:{:5.1}s", live_elapsed);

            let line = format!(
                "VAD:{phase}  buf:{:4.1}s (sp:{:4.1}s si:{:4.1}s){hang_str}{flush_str}  │  INF:{inf_state}  {clip_str}  {time_str}  │  clips:{:3}  up:{up_str}",
                snap.buf_secs, snap.speech_secs, snap.silence_secs, snap.clips_done,
            );

            if let Ok(mut tty) = tty_arc.lock() {
                let _ = write!(tty, "\r\x1b[K{line}");
                let _ = tty.flush();
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        // Clear status line on exit.
        if let Ok(mut tty) = tty_arc.lock() {
            let _ = write!(tty, "\r\x1b[K");
            let _ = tty.flush();
        }
    });

    // ── Main thread: wait for SIGINT then drain the pipeline ────────────────
    // Press count governs escalating shutdown:
    //   1st Ctrl-C → graceful: wait for threads to finish
    //   2nd Ctrl-C → forced:   2-second grace period then process::exit
    //   3rd Ctrl-C → immediate: process::exit right now
    let press_count = Arc::new(AtomicUsize::new(0));
    let pc = press_count.clone();
    let status_ctrlc = Arc::clone(&status);
    ctrlc::set_handler(move || {
        let n = pc.fetch_add(1, Ordering::SeqCst) + 1;
        if n == 1 {
            if let Ok(mut s) = status_ctrlc.lock() { s.stopping = true; }
        }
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
    status_running.store(false, Ordering::Relaxed); // stop status thread, clears tty line
    std::thread::sleep(Duration::from_millis(150)); // let status thread clear the line
    println!();
}

fn is_silent(samples: &[f32], threshold: f32) -> bool {
    if samples.is_empty() {
        return true;
    }
    let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt();
    rms < threshold
}

fn transcribe_chunk(state: &mut whisper_rs::WhisperState, samples: &[f32], prompt: &str, no_speech_thold: f32, logprob_thold: f32) -> String {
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
    let mut suppressed = 0i32;
    for i in 0..n {
        if let Some(seg) = state.get_segment(i) {
            // Compute avg log-probability from token probabilities.
            let n_tok = seg.n_tokens();
            let avg_logprob = if n_tok > 0 {
                let sum: f32 = (0..n_tok)
                    .filter_map(|t| seg.get_token(t))
                    .map(|tok| tok.token_probability().max(1e-9).ln())
                    .sum();
                sum / n_tok as f32
            } else {
                f32::NEG_INFINITY
            };

            let no_speech = seg.no_speech_probability() > no_speech_thold;
            let low_conf  = avg_logprob < logprob_thold;

            if no_speech || low_conf {
                eprintln!("[suppressed] no_speech_prob={:.2} avg_logprob={:.2}",
                    seg.no_speech_probability(), avg_logprob);
                suppressed += 1;
            } else if let Ok(s) = seg.to_str() {
                text.push_str(s);
            }
        }
    }
    // If every segment was suppressed and there were segments, the clip had
    // audible noise but no recognisable speech — emit a placeholder.
    if text.is_empty() && suppressed > 0 {
        return "[undecipherable]".to_string();
    }
    text
}




