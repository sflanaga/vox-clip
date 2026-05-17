# vox-clip

Real-time speech-to-text via Whisper. Captures microphone audio, applies voice
activity detection (VAD), and emits timestamped transcripts to the terminal.

```
./vox-clip [OPTIONS]
```

---

## Quick Start

```bash
# Bare minimum — auto-detects the largest model in ~/models/
vox-clip

# Record speech to a timestamped file and transcribe simultaneously
vox-clip -o

# Low-latency mode: cut clips quickly, send immediately
vox-clip --end-pause-ms 200 --min-clip-secs 0

# Noisy room: raise the silence threshold so background noise is ignored
vox-clip --silence-threshold 0.03

# Audit mode: record everything including silence, low bitrate
vox-clip -o session.ogg --record-raw -q low
```

---

## Theory of Operation

vox-clip is a three-stage pipeline. Each stage runs in its own thread and
communicates through channels. Understanding each stage makes every option
obvious.

```
Microphone
    │
    ▼
┌─────────────────────┐
│  Stage 1: Capture   │  cpal thread — raw PCM at 16 kHz mono
│  (audio.rs)         │
└──────────┬──────────┘
           │ raw frames (Vec<f32>)
           ▼
┌─────────────────────┐   ┌──────────────────────────┐
│  Stage 2: VAD       │──▶│  Optional: Recorder       │
│  (vad.rs)           │   │  (recorder.rs)            │
└──────────┬──────────┘   └──────────────────────────┘
           │ complete speech clips
           ▼
┌─────────────────────┐
│  Stage 3: Inference │
│  (transcribe.rs)    │
└──────────┬──────────┘
           │ text
           ▼
        Terminal
```

### Stage 1: Capture

The capture thread opens the default system input device at 16 kHz mono — the
exact sample rate Whisper was trained on. No resampling occurs. Audio arrives
as a continuous stream of raw `f32` PCM frames and is forwarded to Stage 2
over an unbounded channel (so no frames are ever dropped or delayed).

If `--record-to` is used and `--record-raw` is set, the raw cpal frames are
also teed directly to the recorder here, before any VAD processing.

### Stage 2: Voice Activity Detection (VAD)

This is the most complex stage. It classifies each 30 ms frame as speech or
silence using RMS energy (`--silence-threshold`), then drives a state machine
that decides *when* to send audio clips to the inference stage.

**The VAD state machine has four states:**

```
  ┌─────────┐  speech frame   ┌─────────┐
  │  Listen │────────────────▶│  Speech │
  └─────────┘                 └────┬────┘
       ▲                           │ hangover expires
       │                           ▼
       │               ┌──────────────────────┐
       │               │ clip long enough?     │
       │               │ YES → submit → Listen │
       │               │ NO  → park            │
       │               └──────────┬───────────┘
       │                          │
       │              ┌───────────▼───────────┐
       │  new speech  │        Parked          │
       │◀─────────────│  (accumulating short  │
       │              │   clips together)      │
       │              └───────────┬───────────┘
       │                          │ park timeout
       │                          ▼
       │              ┌──────────────────────┐
       └──────────────│ force-submit → Listen │
                      └──────────────────────┘
```

#### Silence classification — `--silence-threshold`

Every 30 ms frame is tested by computing its RMS amplitude. If RMS is below
this threshold, the frame is "silent"; otherwise it is "speech." This single
threshold is shared everywhere: VAD decisions, hangover counting, and silence
cap trimming all use it.

- **Too low** (e.g. `0.003`): keyboard clicks and room noise trigger speech
  state constantly; clips are full of non-speech.
- **Too high** (e.g. `0.05`): quiet or distant voices are missed; sentences
  appear truncated.
- **Default `0.01`**: works well for a close-field microphone in a typical room.

#### End-of-utterance detection — `--end-pause-ms`

When in Speech state, the VAD counts consecutive silent frames. Once the
silence run reaches `end-pause-ms` milliseconds, the utterance is declared
over. This is sometimes called a "hangover" in DSP literature — it's a
deliberate delay before cutting, so short breathing pauses mid-sentence
don't trigger premature cuts.

- **Too short** (e.g. `100 ms`): clips split mid-sentence at every pause;
  Whisper loses sentence context and accuracy drops.
- **Too long** (e.g. `1000 ms`): every clip carries one full second of
  trailing silence; transcription feels sluggish.
- **Default `400 ms`**: covers most natural speaking cadences.

#### Parking and the minimum clip gate — `--min-clip-secs`

Whisper is a large sequence model internally designed to work on clips of
around 30 seconds. While it will transcribe short clips, it has significantly
more context — and therefore better accuracy — when given longer audio. It also
does a better job continuing context from one clip into the next when each clip
has enough material for it to "read" the surrounding speech.

When an utterance ends and the clip is shorter than `--min-clip-secs`, the VAD
*parks* it rather than sending it immediately. Any following speech is appended
to the parked buffer, effectively batching short utterances together. The buffer
is sent only when it grows long enough, or when the park timeout fires.

Setting `--min-clip-secs 0` disables parking entirely: every utterance is sent
immediately after `--end-pause-ms` expires, and `--park-timeout-secs` is
irrelevant.

#### Park timeout — `--park-timeout-secs`

If a parked buffer receives no new speech for `--park-timeout-secs` seconds,
it is force-submitted to inference regardless of length. This is the escape
hatch: without it, a short phrase said at the end of a session could sit in
the parked buffer forever.

This timeout also acts as a "flush" for dictation-style usage where you
occasionally dictate a single short command and then pause.

Only meaningful when `--min-clip-secs > 0`.

#### Hard ceiling — `--max-clip-secs`

An absolute safety valve. If a clip grows beyond this limit — because the
speaker never pauses, or `--end-pause-ms` is very long — the clip is
force-submitted immediately using a blocking send. No audio is lost. Default
of 30 seconds matches Whisper's internal context window.

#### Silence cap (trimming) — `--silence-cap-ms`

Before a clip is sent to inference, any contiguous run of silent 30 ms frames
is trimmed down to at most `--silence-cap-ms` milliseconds. This affects
leading silence, trailing silence, and gaps between words.

Why this matters for inference quality: Whisper's attention mechanism works on
mel-spectrogram patches. When a large portion of the clip is silence, the model
expends capacity attending to "nothing" and may hallucinate filler text or
produce lower-confidence tokens for real speech. Trimming keeps the signal
dense with actual speech content.

The trimming is applied to the clip *before* it is passed to both inference and
the recorder (unless `--record-raw` is used, which bypasses VAD entirely and
records the raw stream).

- **Set to `0`**: disables trimming; all silence is preserved.
- **Default `300 ms`**: allows about one breath's worth of silence between
  words while discarding long pauses.

**Relationship between `--end-pause-ms` and `--silence-cap-ms`:**  
These work at different points in the pipeline. `--end-pause-ms` controls
*when* to cut the clip (it measures trailing silence in real time). 
`--silence-cap-ms` runs *after* the cut is decided, trimming silence from the
already-assembled clip before it goes to Whisper. They do not interfere.

### Stage 3: Inference

The inference thread receives complete audio clips from the VAD and runs
Whisper on each one. Two parameters filter out low-quality segments:

#### No-speech filter — `--no-speech-threshold`

Whisper produces a per-segment probability that the audio contains no speech.
Segments where this probability exceeds `--no-speech-threshold` are suppressed
and replaced with `[undecipherable]`. This catches clips that contain sound
but not recognizable speech — a cough, a door slam, background music.

- **Lower values** (e.g. `0.4`): stricter — more segments are suppressed.
- **Higher values** (e.g. `0.9`): permissive — nearly everything passes.
- **Default `0.6`**: reasonable for typical microphone conditions.

#### Log-probability filter — `--logprob-threshold`

Average token log-probability measures Whisper's confidence in its own output.
Log-probability of `0` means perfect confidence; it becomes more negative as
confidence decreases. Segments whose average token log-prob falls below
`--logprob-threshold` are suppressed.

At the default of `-1.0` this filter rarely fires — it only catches clips where
the model is very uncertain about almost every token. In practice the
no-speech filter catches most bad audio first.

- **`-0.5`**: tighter — only high-confidence output passes.
- **`-2.0`**: very loose — accepts even uncertain guesses.
- **Default `-1.0`**: effectively a last-resort filter.

#### Context carry-over

Between clips, vox-clip feeds the last 200 characters of transcribed text back
to Whisper as an `initial_prompt`. This gives the model linguistic context:
it knows what words and phrasing were used in recent speech, which significantly
helps with proper nouns, domain vocabulary, and sentence continuation across
clip boundaries. Hallucinated annotations like `*whistling*` and
`[undecipherable]` are excluded from the context to avoid priming the model to
repeat them.

---

## All Options Reference

| Flag | Env var | Default | Group |
|------|---------|---------|-------|
| `-m, --model` | `VOX_CLIP_MODEL` | largest in `~/models/` | Model |
| `-o, --record-to` | `VOX_CLIP_RECORD_TO` | off | Recording |
| `-q, --record-quality` | `VOX_CLIP_RECORD_QUALITY` | `high` | Recording |
| `-V, --record-raw` | `VOX_CLIP_RECORD_RAW` | off | Recording |
| `-s, --silence-threshold` | `VOX_CLIP_SILENCE_THRESHOLD` | `0.01` | Voice Detection |
| `-e, --end-pause-ms` | `VOX_CLIP_END_PAUSE_MS` | `400` | Audio Flow |
| `-c, --min-clip-secs` | `VOX_CLIP_MIN_CLIP_SECS` | `5` | Audio Flow |
| `-p, --park-timeout-secs` | `VOX_CLIP_PARK_TIMEOUT_SECS` | `3.0` | Audio Flow |
| `-x, --max-clip-secs` | `VOX_CLIP_MAX_CLIP_SECS` | `30` | Audio Flow |
| `-T, --silence-cap-ms` | `VOX_CLIP_SILENCE_CAP_MS` | `300` | Audio Flow |
| `-N, --no-speech-threshold` | `VOX_CLIP_NO_SPEECH_THRESHOLD` | `0.6` | Inference |
| `-l, --logprob-threshold` | `VOX_CLIP_LOGPROB_THRESHOLD` | `-1.0` | Inference |

---

## Common Use Cases

### 1. Default dictation — balanced accuracy and latency

No special flags needed. The defaults are tuned for general-purpose dictation
in a quiet-to-moderate environment.

```bash
vox-clip
```

What happens: speech is accumulated until there's at least 5 seconds of audio
or 3 seconds of silence with a shorter clip. Silence within clips is trimmed
to 300 ms. Transcripts appear with a small delay but with good context quality.

---

### 2. Low-latency live transcription

You want every sentence transcribed as quickly as possible and don't mind
slightly lower accuracy on short utterances.

```bash
vox-clip --min-clip-secs 0 --end-pause-ms 200
```

- `--min-clip-secs 0`: no parking — every utterance goes immediately.
- `--end-pause-ms 200`: clips cut 200 ms after speech ends (vs. 400 ms default).

Trade-off: very short utterances (under ~2s) may have lower accuracy than
they would with the default accumulation. Park timeout becomes irrelevant.

---

### 3. Noisy environment

Background noise keeps triggering the VAD and producing garbage transcripts.

```bash
vox-clip --silence-threshold 0.03 --no-speech-threshold 0.5
```

- `--silence-threshold 0.03`: frames must be 3× louder than default to count
  as speech. Background noise that doesn't reach this level is ignored entirely.
- `--no-speech-threshold 0.5`: stricter Whisper filter — suppresses more
  uncertain segments.

If noise is very loud and continuous, also try `--end-pause-ms 600` so the
VAD isn't constantly toggling between speech and silence states.

---

### 4. Quiet speaker or distant microphone

Speech is soft and the VAD keeps missing it.

```bash
vox-clip --silence-threshold 0.005
```

Lowering the threshold means quieter frames are classified as speech. The
trade-off is that very quiet room noise may also start triggering; you may
need to tune this by ear alongside `--no-speech-threshold`.

---

### 5. Long-form dictation — maximize Whisper context

You're dictating long documents and want the best possible contextual accuracy,
accepting more latency before each transcript appears.

```bash
vox-clip --min-clip-secs 10 --park-timeout-secs 8 --end-pause-ms 600
```

- `--min-clip-secs 10`: clips are held until 10 seconds of speech accumulate.
- `--park-timeout-secs 8`: allow 8 seconds of silence before force-flushing
  a short parked clip.
- `--end-pause-ms 600`: longer hangover so brief pauses mid-paragraph don't
  cut a clip early.

Transcripts appear less frequently but with higher accuracy and more complete
sentence context.

---

### 6. Recording + transcription audit

You want a permanent audio record of everything that was transcribed, and you
want to be able to replay the exact audio Whisper heard.

```bash
vox-clip -o session.ogg
```

By default this records only VAD-classified speech (no silence), which is the
same audio sent to Whisper. Useful for verifying why a particular phrase was
or wasn't transcribed correctly.

---

### 7. Full session archive

You want a complete, unedited recording of everything including silence —
e.g. for a meeting recording alongside the transcript.

```bash
vox-clip -o meeting.ogg --record-raw -q medium
```

- `--record-raw`: routes recording from the raw cpal stream, before VAD
  processing. Silence is included.
- `-q medium`: 32 kbps is plenty for speech intelligibility over long sessions.

---

### 8. Sensitive transcription — accept uncertain output

You need to capture even uncertain or partially-audible speech and would
rather get a rough transcription than silence.

```bash
vox-clip --no-speech-threshold 0.85 --logprob-threshold -2.0
```

- `--no-speech-threshold 0.85`: only suppresses segments where Whisper is
  85%+ confident there is no speech.
- `--logprob-threshold -2.0`: accepts even low-confidence token sequences.

Expect more occasional hallucinations with this configuration.

---

## Building

Requires Rust stable, ALSA development headers (`libalsa2-dev` or equivalent),
a C++ compiler (for whisper.cpp), and `libclang`.

```bash
cargo build --release
```

The binary is at `target/release/vox-clip`.

## Model

vox-clip uses [whisper.cpp](https://github.com/ggerganov/whisper.cpp) GGML
models. Download pre-converted models from the whisper.cpp releases or convert
your own. Place them in `~/models/`; vox-clip auto-selects the largest file.

Recommended: `ggml-large-v3-turbo.bin` — best accuracy/speed trade-off for
real-time use on a modern CPU.
