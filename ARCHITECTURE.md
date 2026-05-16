# vox-clip — How It Works

## Overview

`vox-clip` is a real-time speech-to-text tool written in Rust. It captures audio from the default microphone, detects speech boundaries automatically, and streams transcribed text to standard output with wall-clock timestamps and latency measurements. The design is a three-stage pipeline of concurrent threads communicating over message-passing channels.

---

## The Two Models / Roles

### 1. CPAL — Audio Capture Model

**Library:** `cpal` v0.15 (Cross-Platform Audio Library)  
**Role:** The *source* of all audio data. It owns the OS-level audio stream.

CPAL runs an OS callback on its own thread at whatever buffer cadence the OS decides (typically every 10–20 ms). Its only job is to copy each raw buffer of `f32` audio samples and forward them into the pipeline. It does not look at the audio content at all — it knows nothing about speech or silence.

Key configuration:
- 1 channel (mono)
- 16 000 Hz sample rate (configurable via `--sample-rate`)
- 32-bit float samples (`f32`)

### 2. Whisper — Speech Recognition Model

**Library:** `whisper-rs` v0.16.0 (Rust bindings to [whisper.cpp](https://github.com/ggerganov/whisper.cpp))  
**Feature flag:** `cuda` — inference runs on the GPU via CUDA  
**Model file:** `ggml-large-v3-turbo.bin` (1.6 GB, loaded once at startup)  
**Role:** The *consumer* of complete speech clips. It turns audio into text.

Whisper is a transformer-based encoder-decoder model. It does not process a live stream frame-by-frame; it expects a complete audio segment (up to 30 seconds) and produces a full transcript. This is why the pipeline's middle stage is necessary: something must decide *when* a complete utterance has ended before handing audio to Whisper.

Two whisper-rs objects are used:
- **`WhisperContext`** — loaded once at startup, holds the model weights in GPU memory. Shared (via `move`) with the inference thread.
- **`WhisperState`** — created per-thread from the context. Holds the working memory for a single inference session (KV cache, etc.). One state object is reused for all clips on the inference thread to amortise allocation cost.

Inference settings applied per chunk:
- Greedy sampling (`best_of: 1`) — fast, deterministic
- 4 CPU threads (GPU does most of the work; CPU threads handle pre/post processing)
- Internal context carry-over disabled (`set_no_context(true)`) — linguistic continuity is provided explicitly via `initial_prompt` instead
- All whisper.cpp console output suppressed (progress, timestamps, special tokens)
- `initial_prompt` set to the last ≤200 characters of previously transcribed text, giving Whisper vocabulary and punctuation context across clips

---

## Silence and Speech Detection (VAD)

There is no external VAD library. Detection is done with a simple energy-based state machine on 30 ms frames.

### Energy Measurement — `is_silent()`

```
RMS = sqrt( mean(sample²) )
```

A frame is *silent* if its RMS falls below the `silence_threshold` (default `0.01`). This rejects background noise and low-level hum while catching any real speech.

### The VAD State Machine

The VAD thread processes incoming audio one **30 ms frame** at a time, regardless of how the cpal callback chopped it up. Its state variables:

| Variable | Purpose |
|---|---|
| `speech_started` | True once at least one non-silent frame has been seen in the current accumulation window |
| `speech_buf` | Accumulator: all audio (both speech and included silence) collected since speech began |
| `speech_frames` | Count of non-silent frames seen since `speech_started` — used to reject short noise bursts |
| `silent_frames` | Count of consecutive silent frames since the last speech frame |
| `speech_start` | `Instant` recorded the moment the first speech frame of the current window arrived; used for latency calculation |
| `backpressure_logged` | De-duplication flag so a backed-up inference queue only logs once per event |

**Transition rules:**

1. **Leading silence** — discarded, no state change.  
2. **Speech frame arrives** — if `speech_started` is false, record `speech_start`. Set `speech_started = true`, increment `speech_frames`, reset `silent_frames`, append frame to `speech_buf`.  
3. **Silent frame while in speech** — increment `silent_frames`, still append to `speech_buf` (so the audio across a natural pause mid-sentence is preserved).

**Cut conditions** (checked after every frame):

| Condition | Trigger | Behaviour |
|---|---|---|
| `hangover_expired` | `speech_started && silent_frames >= hangover_frames && speech_frames >= min_speech_frames` | End of a natural pause |
| `max_exceeded` | `speech_buf.len() >= max_chunk_samples` | Safety valve — Whisper's 30 s limit |

**`hangover_frames`** is `(hangover_ms + 29) / 30` — the number of consecutive silent 30 ms frames that must pass before a pause is declared. Default 400 ms → 14 frames.

**`min_speech_frames = 3`** (~90 ms) filters out single-click noise bursts that would otherwise trigger a cut immediately.

### Minimum Clip Duration

When a pause is detected (`hangover_expired`), the VAD first checks whether the accumulated audio is at least `min_chunk_secs` long (default 5 s):

- **Too short:** VAD state (`speech_started`, `speech_frames`, `silent_frames`) is reset so the next speech onset is detected cleanly, but `speech_buf` is *kept*. The next utterance is appended to the existing buffer, gradually building toward the minimum length before submission.  
- **Long enough:** the clip is submitted to inference (subject to backpressure, below).

`max_exceeded` always overrides the minimum — no clip will grow beyond `max_chunk_secs` (default 30 s).

---

## The Pipeline

```
Microphone
    │
    │  raw f32 samples (OS callback cadence, ~10–20 ms)
    ▼
┌──────────────────────────────────────────────┐
│  Stage 1 — cpal audio capture thread         │
│  device.build_input_stream(...)              │
│  Callback: raw_tx.send(data.to_vec())        │
└──────────────────┬───────────────────────────┘
                   │  mpsc::channel<Vec<f32>>  (unbounded)
                   │  raw_tx / raw_rx
                   ▼
┌──────────────────────────────────────────────┐
│  Stage 2 — VAD thread                        │
│  - Slices buffers into 30 ms frames          │
│  - Runs is_silent() per frame                │
│  - Drives speech/silence state machine       │
│  - Accumulates speech_buf                    │
│  - Emits complete clips when pause or max    │
└──────────────────┬───────────────────────────┘
                   │  mpsc::sync_channel<(Vec<f32>, String, Instant)>  (capacity 1)
                   │  clip_tx / clip_rx
                   ▼
┌──────────────────────────────────────────────┐
│  Stage 3 — Inference thread                  │
│  - Calls transcribe_chunk() on each clip     │
│  - Runs Whisper on GPU                       │
│  - Prints [HH:MM:SS +Xms] text to stdout     │
│  - Updates context_text for next prompt      │
└──────────────────────────────────────────────┘
```

### Channel Design and Backpressure

**Channel 1 (cpal → VAD):** Unbounded `mpsc::channel`. The cpal callback must never block (doing so would cause audio dropouts). Sending into an unbounded channel is always instantaneous. The VAD thread drains it fast enough — 30 ms frame processing is trivially cheap.

**Channel 2 (VAD → Inference):** Bounded `mpsc::sync_channel(1)`. Capacity of 1 means the queue can hold one pending clip while inference is processing another. This creates backpressure:

- VAD uses `try_send` (non-blocking). If the queue is full, the audio is put back into `speech_buf` and accumulation continues. A one-time log message `[backpressure] inference busy, accumulating...` is printed. This means no audio is ever lost — it just builds up until inference catches up.
- The `max_exceeded` safety valve uses blocking `send` to guarantee the clip is always eventually submitted.

Each clip tuple carries three fields:
- `Vec<f32>` — the audio samples
- `String` — reason for the cut (`"pause"`, `"max duration"`, or `"stop"`)
- `Instant` — wall time when speech started, used to compute end-to-end latency

### Output Format

Each transcribed clip prints to stdout:

```
[14:32:07 +1843ms] And then she said it was the best thing she had ever heard.
```

- `14:32:07` — wall clock at the moment inference finished
- `+1843ms` — time elapsed between first voice sample of the clip and the printed result
- Text begins on the same line; consecutive clips each start with `\n` so they form a readable transcript

### Shutdown Sequence

Ctrl-C triggers an escalating shutdown governed by how many times it is pressed:

1. **1st Ctrl-C** — Graceful. The audio stream is dropped, which causes the cpal callback closure to be dropped, which drops `raw_tx`. The VAD thread's `raw_rx` iterator returns `Err` and exits its loop. The VAD flushes any remaining speech in `speech_buf` as a final clip, then drops `clip_tx`. The inference thread's `clip_rx` loop ends. Both threads are joined. The final newline is printed.

2. **2nd Ctrl-C** — Forced. A 2-second countdown starts. If both threads have not joined within 2 seconds, `[forced exit — transcription incomplete]` is printed and the process exits with code 130.

3. **3rd Ctrl-C** — Immediate. `process::exit(130)` is called directly from the signal handler with no further waiting.

---

## Configuration Reference

| Option | Default | Description |
|---|---|---|
| `--sample-rate <Hz>` | `16000` | Microphone sample rate |
| `--hangover-ms <ms>` | `400` | Silence duration after speech before a cut is made |
| `--silence-threshold <f>` | `0.01` | RMS level below which a frame is considered silent |
| `--min-chunk-secs <s>` | `5` | Minimum clip length before submitting to inference |
| `--max-chunk-secs <s>` | `30` | Maximum clip length (Whisper hard limit guard) |
