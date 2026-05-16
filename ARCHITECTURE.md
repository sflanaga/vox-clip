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
- 16 000 Hz sample rate (fixed — Whisper requires exactly 16 kHz and there is no resampler in the pipeline)
- 32-bit float samples (`f32`)

### 2. Whisper — Speech Recognition Model

**Library:** `whisper-rs` v0.16.0 (Rust bindings to [whisper.cpp](https://github.com/ggerganov/whisper.cpp))  
**Feature flag:** `cuda` — inference runs on the GPU via CUDA  
**Model file:** discovered at runtime — the largest file in `~/models/` is selected automatically. Falls back to `~/models/ggml-large-v3-turbo.bin` if the directory is empty. Overridable with `--model` / `VOX_CLIP_MODEL`.  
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
| `park_start` | `Option<Instant>` set when the buffer is parked (below `min_chunk_secs`); drives the flush-silence timer |
| `backpressure_logged` | De-duplication flag so a backed-up inference queue only logs once per event |

**Transition rules:**

1. **Leading silence, empty buffer** — discarded, no state change.
2. **Speech frame arrives** — if `speech_started` is false, record `speech_start` and cancel `park_start`. Set `speech_started = true`, increment `speech_frames`, reset `silent_frames`, append frame to `speech_buf`.
3. **Silent frame while in speech** — increment `silent_frames`, still append to `speech_buf` (so the audio across a natural pause mid-sentence is preserved).
4. **Silent frame while buffer is parked** (`speech_started == false`, `speech_buf` non-empty) — start `park_start` timer if not already running. The frame itself is discarded (not appended).

**Cut conditions** (checked after every frame):

| Condition | Trigger | Behaviour |
|---|---|---|
| `hangover_expired` | `speech_started && silent_frames >= hangover_frames && speech_frames >= min_speech_frames` | End of a natural pause |
| `max_exceeded` | `speech_buf.len() >= max_chunk_samples` | Safety valve — Whisper's 30 s limit |
| `flush_due` | `!speech_buf.is_empty() && !speech_started && park_start.elapsed() >= flush_silence_secs` | Parked buffer has been silent too long |

**`hangover_frames`** is `(hangover_ms + 29) / 30` — the number of consecutive silent 30 ms frames that must pass before a pause is declared. Default 400 ms → 14 frames.

**`min_speech_frames = 3`** (~90 ms) filters out single-click noise bursts that would otherwise trigger a cut immediately.

### Minimum Clip Duration and Flush-Silence Timer

When a pause is detected (`hangover_expired`), the VAD first checks whether the accumulated audio is at least `min_chunk_secs` long (default 5 s):

- **Too short:** VAD state (`speech_started`, `speech_frames`, `silent_frames`) is reset so the next speech onset is detected cleanly, but `speech_buf` is *kept*. The `park_start` timer is started. The next utterance appends to the existing buffer, building toward the minimum.
- **Long enough:** the clip is submitted to inference (subject to backpressure, below).

**Flush-silence timer (`flush_due`):** While the buffer is parked, every subsequent silent frame checks whether `park_start.elapsed() >= flush_silence_secs` (default 3.0 s). If the user remains silent for that long, the buffer is force-submitted to inference regardless of its size — bypassing the minimum. This prevents a short utterance from being trapped indefinitely when the speaker stops talking.

Key interactions:
- When **new speech arrives** while the buffer is parked, `park_start` is cancelled and normal accumulation continues — the 5 s minimum is still enforced on the next hangover.
- When the flush fires and inference is **backed up** (`TrySendError::Full`), `park_start` is reset to `now()` so the flush retries after another `flush_silence_secs` rather than spinning.
- `max_exceeded` always overrides everything — no clip ever exceeds `max_chunk_secs` (default 30 s).
- At shutdown (`stop`), any parked buffer with at least `min_speech_frames` is flushed unconditionally.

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
│            record_tx.send(v.clone())  ──────────────────────────────┐
└──────────────────┬───────────────────────────┘                      │
                   │  mpsc::channel<Vec<f32>>  (unbounded)            │  mpsc::channel<Vec<f32>>
                   │  raw_tx / raw_rx                                 │  record_tx / record_rx
                   ▼                                                  ▼
┌──────────────────────────────────────────────┐   ┌──────────────────────────────────────────┐
│  Stage 2 — VAD thread                        │   │  Stage 1b — Recorder thread (optional)   │
│  - Slices buffers into 30 ms frames          │   │  Only active when --record-to is set.    │
│  - Runs is_silent() per frame                │   │  - Receives every raw sample from cpal   │
│  - Drives speech/silence state machine       │   │  - Encodes 60 ms Opus frames             │
│  - Accumulates speech_buf                    │   │  - Writes valid Ogg Opus file to disk    │
│  - Emits complete clips when pause or max    │   │  - Stays alive until after VAD+inference │
└──────────────────┬───────────────────────────┘   │    join (guard sender held in main)      │
                   │                               └──────────────────────────────────────────┘
                   │  mpsc::sync_channel<(Vec<f32>, String, Instant)>  (capacity 1)
                   │  clip_tx / clip_rx
                   ▼
┌──────────────────────────────────────────────┐
│  Stage 3 — Inference thread                  │
│  - Calls transcribe_chunk() on each clip     │
│  - Runs Whisper on GPU                       │
│  - Filters segments by quality scores        │
│  - Prints [HH:MM:SS +Xms] text to stdout     │
│  - Prints [undecipherable] for noise-only    │
│  - Updates context_text for next prompt      │
└──────────────────────────────────────────────┘
```

### Channel Design and Backpressure

**Channel 1 (cpal → VAD):** Unbounded `mpsc::channel`. The cpal callback must never block (doing so would cause audio dropouts). Sending into an unbounded channel is always instantaneous. The VAD thread drains it fast enough — 30 ms frame processing is trivially cheap.

**Channel 1b (cpal → Recorder):** Also unbounded `mpsc::channel`. The same unbounded guarantee applies: `send()` never blocks, so the recorder can never stall the audio path. No frames are ever dropped. A *guard* clone of `record_tx` is held in `main` (separate from the copy moved into the cpal callback) and is dropped only after both VAD and inference threads are joined — this keeps the recorder channel open and the recorder thread running until the entire transcription pipeline has finished.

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

If a clip contained audible noise but every segment failed quality filtering, the output is:

```
[14:32:07 +1843ms] [undecipherable]
```

`[undecipherable]` is never fed back into `context_text` (the `initial_prompt`) to avoid corrupting Whisper's linguistic context for the next clip.

### Segment Quality Filtering

Whisper operates at two levels of granularity: a *clip* (the whole audio buffer submitted) and *segments* (shorter time-aligned phrases within it). After inference, each segment carries two quality metrics that `transcribe_chunk` reads before accepting the text:

**`no_speech_probability`** (from `WhisperSegment::no_speech_probability()`)  
Whisper's own probability estimate that the segment contains no real speech. Computed during decoding from the `[_NOSP_]` token probability. Values close to 1.0 indicate the model believes it heard silence or unintelligible noise. Segments where this exceeds `no_speech_threshold` (default `0.6`) are suppressed.

**`avg_logprob`** (computed in `transcribe_chunk`)  
The average natural log of each token's output probability across the segment. Formally:

$$\text{avg\_logprob} = \frac{1}{N} \sum_{i=1}^{N} \ln(p_i)$$

Values close to 0 mean high confidence; large negative values mean the model was guessing. `avg_logprob` is not directly exposed by `WhisperSegment` in whisper-rs 0.16, so it is computed by iterating `seg.get_token(i)` → `token.token_probability().ln()`. Segments below `logprob_threshold` (default `-1.0`) are suppressed.

**Decision logic per clip:**
- A segment is emitted if *both* checks pass.
- If a segment fails either check, it is skipped and a `[suppressed]` line is written to stderr with the raw scores (useful for threshold tuning).
- If *every* segment in the clip was suppressed and at least one segment existed, `[undecipherable]` is returned instead of an empty string — indicating audible noise with no recognisable speech.
- If no segments were produced at all (Whisper returned nothing), an empty string is returned and nothing is printed.

### Shutdown Sequence

Ctrl-C triggers an escalating shutdown governed by how many times it is pressed:

1. **1st Ctrl-C** — Graceful. The audio stream is dropped, which causes the cpal callback closure to be dropped, which drops `raw_tx` (and the callback's copy of `record_tx`). The VAD thread's `raw_rx` iterator returns `Err` and exits its loop. The VAD flushes any remaining speech in `speech_buf` as a final clip, then drops `clip_tx`. The inference thread's `clip_rx` loop ends. Both threads are joined. After joining, `record_tx_guard` (the main-thread guard sender) is dropped — this is the last sender on the recorder channel, so the recorder thread's `rx` iterator returns `Err`, it encodes any remaining samples, writes the `EndOfStream` Ogg packet, and exits. The recorder thread is then joined to guarantee the file is fully written to disk before the process exits.

2. **2nd Ctrl-C** — Forced. A 2-second countdown starts. If both VAD and inference threads have not joined within 2 seconds, `[forced exit — transcription incomplete]` is printed and the process exits with code 130.

3. **3rd Ctrl-C** — Immediate. `process::exit(130)` is called directly from the signal handler with no further waiting.

---

## Configuration Reference

All options accept an environment variable with the `VOX_CLIP_` prefix as an alternative to the CLI flag.

| Short | Long | Env var | Default | Description |
|---|---|---|---|---|
| `-m` | `--model` | `VOX_CLIP_MODEL` | largest file in `~/models/` | Path to the Whisper GGML model file |
| `-x` | `--max-chunk-secs` | `VOX_CLIP_MAX_CHUNK_SECS` | `30` | Maximum clip length in seconds (Whisper hard-limit guard) |
| `-n` | `--min-chunk-secs` | `VOX_CLIP_MIN_CHUNK_SECS` | `5` | Minimum clip length before submitting to inference |
| `-s` | `--silence-threshold` | `VOX_CLIP_SILENCE_THRESHOLD` | `0.01` | RMS level below which a frame is considered silent |
| `-H` | `--hangover-ms` | `VOX_CLIP_HANGOVER_MS` | `400` | Silence duration after speech before a cut is made (ms) |
| `-f` | `--flush-silence-secs` | `VOX_CLIP_FLUSH_SILENCE_SECS` | `3.0` | Force-submit a parked buffer after this many seconds of silence |
| `-N` | `--no-speech-threshold` | `VOX_CLIP_NO_SPEECH_THRESHOLD` | `0.6` | Suppress a segment if Whisper's no-speech probability exceeds this |
| `-l` | `--logprob-threshold` | `VOX_CLIP_LOGPROB_THRESHOLD` | `-1.0` | Suppress a segment if its average token log-probability is below this |
| `-o` | `--record-to [FILE]` | `VOX_CLIP_RECORD_TO` | *(disabled)* | Write raw audio to an Ogg Opus file. Omit `FILE` to auto-generate `audio.YYYYMMDD_HHMMSS.ogg` |
| `-q` | `--record-quality` | `VOX_CLIP_RECORD_QUALITY` | `high` | Opus quality preset: `low` (16 kbps), `medium` (32 kbps), `high` (64 kbps), `max` (unconstrained VBR) |
