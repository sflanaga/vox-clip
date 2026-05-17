mod audio;
mod compress;
mod config;
mod recorder;
mod status;
mod transcribe;
mod vad;

use clap::Parser;
use config::{Config, RecordQuality, SAMPLE_RATE};
use std::io::Write;
use std::sync::{Arc, Mutex};
use std::sync::mpsc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Set to `true` once at startup when `--quiet` is passed.
/// Checked by all modules before writing to stderr.
pub static QUIET: AtomicBool = AtomicBool::new(false);
use std::time::{Duration, Instant};
use whisper_rs::WhisperContextParameters;

fn main() {
    let mut cfg = Config::parse();
    QUIET.store(!cfg.events, Ordering::Relaxed);

    // Resolve the -o auto-filename sentinel (set when -o is given without a value).
    if cfg.record_to.as_deref() == Some(std::path::Path::new("auto")) {
        let ts = chrono::Local::now().format("%Y%m%d_%H%M%S");
        cfg.record_to = Some(std::path::PathBuf::from(format!("audio.{}.ogg", ts)));
    }

    if !QUIET.load(Ordering::Relaxed) { eprintln!("Loading model..."); }
    let ctx = whisper_rs::WhisperContext::new_with_params(&cfg.model, WhisperContextParameters::default())
        .expect("Failed to load Whisper model");

    // ── Channel: VAD thread  →  Inference thread (complete speech clips) ──
    let (clip_tx, clip_rx) = mpsc::sync_channel::<(Vec<f32>, String, Instant)>(1); // bounded: backpressure to VAD

    // ── Optional recording channel (tee from cpal callback or VAD thread) ───
    // An *unbounded* mpsc channel is used so the cpal callback's send() never
    // blocks or drops frames.  A guard clone of the sender is kept in main;
    // it is dropped only after both vad_handle and infer_handle have been
    // joined, ensuring the recorder thread stays alive — and continues
    // draining any remaining samples — until the entire pipeline has finished.
    let (record_tx, record_rx, record_tx_guard) = if cfg.record_to.is_some() {
        let (tx, rx) = mpsc::channel::<Vec<f32>>();
        let guard = tx.clone(); // held in main until after vad+inference join
        (Some(tx), Some(rx), Some(guard))
    } else {
        (None, None, None)
    };

    // By default the VAD thread tees speech clips to the recorder (silence excluded).
    // With --record-raw the cpal callback feeds the recorder directly with everything.
    // With --compress (speech-only mode), the inference thread owns the record_tx so
    // the OGG receives post-compression audio — matching exactly what Whisper heard.
    let (cpal_record_tx, vad_record_tx, infer_record_tx) = if cfg.record_raw {
        (record_tx, None, None)
    } else if cfg.compress {
        (None, None, record_tx)
    } else {
        (None, record_tx, None)
    };

    // ── Stage 1: audio capture ──────────────────────────────────────────────
    // Dropping `stream` closes the sender inside the cpal callback, which causes
    // raw_rx to drain and return Err — the normal shutdown signal to the VAD thread.
    // The record_tx inside the callback closes at the same time, but record_tx_guard
    // keeps the recorder channel open until we explicitly drop it below.
    let (stream, raw_rx) = audio::build_input_stream(SAMPLE_RATE, cpal_record_tx);
    if !QUIET.load(Ordering::Relaxed) { eprintln!("Listening... (Ctrl+C to stop)\n"); }

    // ── Stage 1b: recorder thread (optional) ────────────────────────────────
    let recorder_handle = if let (Some(path), Some(rx)) = (cfg.record_to.clone(), record_rx) {
        let bitrate = match cfg.record_quality {
            RecordQuality::Low    => opus::Bitrate::Bits(16_000),
            RecordQuality::Medium => opus::Bitrate::Bits(32_000),
            RecordQuality::High   => opus::Bitrate::Bits(64_000),
            RecordQuality::Max    => opus::Bitrate::Max,
        };
        let label = match cfg.record_quality {
            RecordQuality::Low    => "16kbps",
            RecordQuality::Medium => "32kbps",
            RecordQuality::High   => "64kbps",
            RecordQuality::Max    => "max VBR",
        };
        if !QUIET.load(Ordering::Relaxed) {
            eprintln!(
                "[recorder] writing to {:?} (quality: {}, mode: {})",
                path,
                label,
                if cfg.record_raw { "raw" } else { "speech-only" },
            );
        }
        Some(recorder::spawn_recorder_thread(path, SAMPLE_RATE, bitrate, rx))
    } else {
        None
    };

    // ── Shared status snapshot ───────────────────────────────────────────────
    let status = Arc::new(Mutex::new(status::StatusSnapshot {
        started: Some(Instant::now()),
        ..Default::default()
    }));

    // ── Stage 2: VAD thread ─────────────────────────────────────────────────
    let vad_handle = vad::spawn_vad_thread(
        SAMPLE_RATE,
        cfg.max_clip_secs,
        cfg.min_clip_secs,
        cfg.silence_threshold,
        cfg.end_pause_ms,
        cfg.park_timeout_secs,
        raw_rx,
        clip_tx,
        vad_record_tx,
        cfg.silence_cap_ms,
        Arc::clone(&status),
    );

    // ── Stage 3: inference thread ───────────────────────────────────────────
    // Open /dev/tty once and share it with both the inference and status threads
    // so all terminal writes are coordinated through one mutex.  Falls back to
    // stdout (inference) or silent no-op (status) when no controlling terminal.
    let tty_shared: Option<Arc<Mutex<std::fs::File>>> = std::fs::OpenOptions::new()
        .write(true)
        .open("/dev/tty")
        .ok()
        .map(|f| Arc::new(Mutex::new(f)));

    let infer_handle = transcribe::spawn_infer_thread(
        ctx,
        SAMPLE_RATE,
        cfg.no_speech_threshold,
        cfg.logprob_threshold,
        if cfg.compress {
            Some(compress::CompressCfg {
                threshold_db:  cfg.compress_threshold,
                ratio:         cfg.compress_ratio,
                makeup_gain_db: cfg.compress_makeup,
                ..compress::CompressCfg::default()
            })
        } else {
            None
        },
        infer_record_tx,
        clip_rx,
        Arc::clone(&status),
        tty_shared.as_ref().map(Arc::clone),
    );

    // ── Status thread (writes to /dev/tty at 10 Hz) ─────────────────────────
    // Uses the shared tty_shared mutex so status and transcript never interleave.
    let status_running = status::spawn_status_thread(
        Arc::clone(&status),
        tty_shared.as_ref().map(Arc::clone),
    );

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
                if !crate::QUIET.load(Ordering::Relaxed) {
                    eprint!("\n[Ctrl-C: stopping — finishing transcription... (Ctrl-C again to force)]\n");
                    std::io::stderr().flush().ok();
                }
            }
            2 => {
                if !crate::QUIET.load(Ordering::Relaxed) {
                    eprint!("\n[Ctrl-C: forcing shutdown, exiting in 2s...]\n");
                    std::io::stderr().flush().ok();
                }
            }
            _ => {
                if !crate::QUIET.load(Ordering::Relaxed) { eprintln!("\n[Ctrl-C: immediate exit]"); }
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
                if !QUIET.load(Ordering::Relaxed) { eprintln!("[forced exit — transcription incomplete]"); }
                println!();
                std::process::exit(130);
            }
        }

        std::thread::sleep(Duration::from_millis(50));
    }
    status_running.store(false, Ordering::Relaxed); // stop status thread, clears tty line
    std::thread::sleep(Duration::from_millis(150)); // let status thread clear the line
    // Drop the guard sender *after* VAD+inference are done.  This is the last
    // reference to the recorder's channel — the recorder thread now sees EOF,
    // flushes the final Opus frame, writes EndOfStream, and exits cleanly.
    drop(record_tx_guard);
    if let Some(rh) = recorder_handle { rh.join().ok(); } // wait for file to be fully written
    println!();
}

