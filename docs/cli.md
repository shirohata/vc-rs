# vc-rs CLI reference (`vc-rs.exe`)

> [日本語](cli_ja.md) | English

`vc-rs.exe` is the CLI bundled with the GUI + CLI package. Everyday voice
conversion is fully covered by [`vc-gui.exe`](../README.md); the CLI adds the
things the **GUI does not do**:

- **Batch WAV-file conversion** (`wav`) — the GUI is real-time only.
- **Diagnostics and model inspection** (`doctor` / `devices` / `inspect`).
- **Listing and installing Windows ML execution providers (EPs)**
  (`windowsml-eps`).
- **Engine-cache management** (`engine-cache`).
- **Automation/scripting** and the finer DSP/audio parameters the GUI keeps
  pinned (WASAPI exclusive, `psola`, `--rms-mix-rate`, and more).

The GUI and CLI share the same inference pipeline, so settings you dial in from
the CLI reproduce identically in the GUI.

## Setup

1. Extract the GUI + CLI package zip (**keep the DLLs in the same folder as
   `vc-gui.exe` / `vc-rs.exe`**).
2. Open PowerShell in that folder.
3. Fetch the embedder + F0 models (below). Supply your own RVC voice-conversion
   model (`.onnx`) separately (`.pth` is not supported).

```powershell
pwsh .\download-models.ps1
```

This downloads `.\assets\content_vec_500.onnx` and `.\assets\rmvpe.onnx`.

> For requirements (Windows App SDK Runtime / NVIDIA driver) and how to pick a
> package, see [`README.md`](../README.md).

## Commands

```powershell
.\vc-rs.exe --help
```

| Command | Purpose |
| --- | --- |
| `doctor` | Diagnose runtime dependencies and device visibility needed to run |
| `devices` | List audio input/output devices |
| `inspect` | Show ONNX model inputs, outputs, and metadata (backend-independent) |
| `run` | Real-time microphone-to-speaker conversion |
| `wav` | WAV-file to WAV-file conversion (same pipeline, deterministic testing) |
| `windowsml-eps` | List/install Windows ML catalog EPs (windowsml package only) |
| `engine-cache` | Inspect/clear the GPU engine cache |
| `embedders` | List, import, fetch, or verify fixed embedder packages |

### Embedder packages

`embedders list` lists the fixed packages from
[rvc-embedders-onnx v0.1.0](https://github.com/shirohata/rvc-embedders-onnx/releases/tag/v0.1.0)
and [Japanese HuBERT v0.1.1](https://github.com/shirohata/rvc-embedders-onnx/releases/tag/v0.1.1).
Use `fetch` to download an exact package, or import its matching local ZIP.
Japanese HuBERT requires `--version 0.1.1`; the other five listed packages and the
CLI's default version remain `0.1.0`.

The list shows one **ContentVec** entry (`rvc-hubert-base`). Saved selections
keep their original paths. For existing scripts, `fetch`, `import` and `verify`
still accept `rvc-fairseq-base` and `applio-contentvec` at version `0.1.0`.

```powershell
.\vc-rs.exe embedders list
.\vc-rs.exe embedders fetch applio-spin --version 0.1.0
.\vc-rs.exe embedders import applio-spin --version 0.1.0 --zip .\vc-embedders-0.1.0-applio-spin.zip
.\vc-rs.exe embedders verify applio-spin --version 0.1.0
.\vc-rs.exe embedders fetch applio-japanese-hubert-base --version 0.1.1
.\vc-rs.exe embedders import applio-japanese-hubert-base --version 0.1.1 --zip .\vc-embedders-0.1.1-applio-japanese-hubert-base.zip
.\vc-rs.exe embedders verify applio-japanese-hubert-base --version 0.1.1
```

The command prints the installed `model.onnx` path; pass it through `--embedder`
to `run`/`wav`, or select it in the GUI/VST3. `--cache-dir` overrides the shared
model-cache root (normally `%LOCALAPPDATA%\vc-rs\models`, falling back to
`%APPDATA%`). Each ID/version/ONNX hash has a separate directory containing the
ONNX, English/Japanese READMEs, and LICENSE, plus `MODEL_CARD.md` for Japanese
HuBERT. Acquisition verifies the ZIP and every member against the built-in catalog,
reuses verified entries, and preserves
existing files on failure or cancellation. Interrupted transfers restart when
retried. Ctrl+C requests cancellation. `embedders fetch` uses the pinned Release
URL. There is no startup acquisition,
latest-version lookup, or automatic replacement of an existing selection.

Select the weights, feature layer, projection, and waveform preprocessing used
to train the voice model. ContentVec, language-specific HuBERT, SPIN and SPIN v2
are distinct; matching output dimensions do not establish compatibility.
The shared **ContentVec** package (`rvc-hubert-base`) supplies `unit9` for RVC v1
(layer 9 with trained projection, 256 channels) and `unit12` for RVC v2 and
Applio v2 (layer 12, 768 channels). Legacy Applio v1 uses a custom ONNX with the
projected layer 12 output. The other Applio packages supply only `unit12`.
Input is float32 mono at 16 kHz, scaled to approximately `[-1,1]`, without
mean/variance normalization. Generator/vocoder support is a separate condition.
Japanese HuBERT is for Applio voice models trained with that embedder; Japanese
audio alone is not a reason to select it. It supplies `unit12` only (layer 12,
768 channels, without final projection) under Apache-2.0.

### Diagnostics

```powershell
.\vc-rs.exe doctor
```

### List devices

```powershell
.\vc-rs.exe devices                      # all hosts available on this platform
.\vc-rs.exe devices --audio-backend wasapi # WASAPI devices only
.\vc-rs.exe devices --audio-backend asio # ASIO drivers (asio build only)
```

`--audio-backend` accepts `all` (default) or a host token
(`wasapi`/`asio`/`coreaudio`/`alsa`/`jack`). ASIO is only listed on a build made
with `--features asio` and with an ASIO driver installed; hosts not available on
the running platform/build are reported as such.

### Inspect a model

```powershell
.\vc-rs.exe inspect --model <your-rvc-model>.onnx
```

`inspect` is backend-independent and prints the ONNX model's inputs, outputs,
and metadata.

### Real-time conversion

```powershell
.\vc-rs.exe run --model <your-rvc-model>.onnx `
    --embedder .\assets\content_vec_500.onnx `
    --f0-model .\assets\rmvpe.onnx `
    --input "Microphone" --output "Speakers" `
    --chunk-ms 500 --extra-convert-ms 100 `
    --provider windowsml --speaker-id 0
```

Pass a substring of the names shown by `devices` to `--input`/`--output`. On the
tensorrt package use `--provider tensorrt`.

### WAV-file conversion

Not available in the GUI. Useful for batch processing and for deterministic
verification of setting changes.

```powershell
.\vc-rs.exe wav --model <your-rvc-model>.onnx `
    --embedder .\assets\content_vec_500.onnx `
    --f0-model .\assets\rmvpe.onnx `
    --input input.wav --output out.wav `
    --provider windowsml --speaker-id 0
```

## Tuning real-time settings

Balance dropouts, latency, and CPU/GPU load with `--chunk-ms` and
`--extra-convert-ms`.

- `--chunk-ms`: how much audio is processed per pass. Increase it
  (`500` → `750` → `1000`) when you hear dropouts or load spikes. Larger is more
  stable but adds input-to-output latency. GPU execution can often use smaller
  values.
- `--extra-convert-ms`: extra leading/trailing context handed to the conversion.
  Larger can be more stable but costs more. Start around `100` ms.

When tuning, the safe order is to **first find a value with no dropouts, then
lower `--chunk-ms`** to reduce latency.

## Key conversion parameters

- `--speaker-id 0`: speaker ID for multi-speaker models (default: 0).
- `--pitch-shift 0.0`: shift F0 in semitones (default: 0.0). `12.0` is one octave
  up, `-12.0` one octave down.
- `--input-gain 1.0` / `--output-gain 1.0`: input/output gain (default: 1.0).
  Raise when too quiet; raising too far clips.
- `--denoiser off|noise-gate|rnnoise|gtcrn`: exclusive input denoiser selection.
  RNNoise uses an embedded model. GTCRN requires `--gtcrn-model <dir>` pointing
  at a directory containing `gtcrn_stream.onnx` (download with
  `download-models.ps1 -Gtcrn`). The old `--noise-gate` flag remains as an alias.
- `--silence-threshold 0.0001`: threshold below which input is treated as
  silence.
- `--rms-mix-rate <0.0-1.0>`: closer to 0.0 follows the input's loudness
  dynamics, closer to 1.0 keeps the model output's loudness (default: 0.0).

`--smoother sola|psola|phase-vocoder` selects the shared chunk joiner for `run`
and `wav` (default: `phase-vocoder`), including quality comparisons and diagnostics.
GUI and VST3 keep this advanced selection in configuration files. They default
to `phase-vocoder` when `smoother` is absent and honor explicit saved settings,
including selections saved in v0.5.4. For the GUI, close the app, edit `smoother`
in `%APPDATA%/vc-rs/gui.toml`, then reopen it. VST3 configuration seeds fresh
instances; saved project/preset state takes precedence (see the
[plugin configuration guide](../crates/vc-vst3/README.md#optional-headless-config-seed)).
Phase vocoder uses
SOLA alignment followed by phase-interpolated crossfading and may increase
processing time.

Other options the GUI keeps pinned are also available from the CLI:
`--sola-search-ms`, `--crossfade-ms`,
`--rvc-output-tail-discard-ms`, `--gpu-priority normal|high`,
`--gpu-device-id <ID>` (CUDA/native TensorRT only), and the WASAPI exclusive
controls (`--wasapi-exclusive*`, `--wasapi-buffer-ms`).
See `--help` for the full list and defaults.

### Compare smoother quality and processing time

From a repository checkout, run all three joiners with the same model and
timing settings. Paths below are examples; supply your compatible voice model:

```powershell
just compare-smoothers -InputWav clip.wav -Model voice.onnx `
    -Embedder assets/content_vec_500.onnx -F0Model assets/rmvpe.onnx `
    -ChunkMs 100 -CrossfadeMs 50 -SolaSearchMs 12 `
    -OutDir target/smoother-comparison -KeepArtifacts
```

The output directory must be new. This builds the self-contained CPU CLI once
and retains one WAV, join CSV, and timing JSON per configuration, plus
`summary.csv`. Use a clip long enough to leave steady-state chunks after the
default three warmup chunks. `-Smoother sola,phase-vocoder` selects a subset.

Listen to consonants, sustained vowels, silence transitions and the full
overlap, alongside the CSV seam metrics. Compare `steady.smoothing_ms` for
join cost and `steady.processing_ms` for the full model/join/resample cost
(mean, p95, p99, maximum and budget misses). These offline times exclude audio
devices/queues and do not measure microphone-to-speaker latency. The report's
existing `configuration` field records the selected smoother and timings.

For a different backend, use the matching CLI's `wav --smoother phase-vocoder`
with `--join-report` and `--performance-report`, or run
`scripts/benchmark-wav.ps1` separately for each smoother using
`-ExtraArgs @('--smoother', 'phase-vocoder')`. Keep all other settings fixed.
`just bench sola_bench::prepare_model_output_chunk` compares pure joining cost
and steady-state allocations without model inference.
`just bench-phase-vocoder` isolates phase-vocoder crossfading
itself, including both analysis FFTs and synthesis but excluding SOLA alignment,
model inference, resampling and initial FFT planning. It covers 10–200 ms
overlaps at 48 kHz; use it without concurrent builds for optimization comparisons.

## Audio backends

`--audio-backend` selects the OS audio host for both directions (tokens match
cpal's host names); it defaults to the platform's native host (WASAPI on Windows,
CoreAudio on macOS, ALSA on Linux):

- `wasapi`: Windows WASAPI. Shared mode by default; add `--wasapi-exclusive*` for
  exclusive mode (with `--wasapi-buffer-ms` tuning), which routes through the
  bespoke low-latency path.
- `asio`: ASIO (low-latency audio interfaces). Only on a build made with
  `--features asio`; see [`scripts/README.md`](../scripts/README.md) for the ASIO
  SDK + LLVM build setup.
- `coreaudio` / `alsa` / `jack`: macOS / Linux hosts (for future cross-platform
  builds; `jack` needs `--features jack`). Selecting a host not available on the
  running platform/build errors with a hint.

Input and output can use **different** hosts with `--input-backend` /
`--output-backend`, which override `--audio-backend` for that direction:

```powershell
# Capture via WASAPI, play out through an ASIO interface.
.\vc-rs.exe run ... --input-backend wasapi --output-backend asio --output "<ASIO driver>"
```

ASIO loads a single driver globally, so when **both** directions are ASIO they
must name the same driver. ASIO buffer size is set in the driver's own control
panel, not by `--wasapi-buffer-ms`.

`wav --denoiser rnnoise` and `wav --denoiser gtcrn` compensate the denoiser's
fixed streaming delay and keep the output WAV at the original sample count.
RNNoise and GTCRN are available only in the standalone CLI/GUI packages, not
VST3. GTCRN uses ORT CPU in Windows ML packages and native TensorRT in TensorRT
packages.

## Windows ML execution providers (windowsml package)

With `--provider windowsml`, the windowsml package prefers a Windows ML catalog
EP, falling back to DirectML and finally CPU. To force a specific EP use
`windowsml-nvtrtx` / `windowsml-qnn` / `windowsml-openvino` / `windowsml-migraphx`
/ `windowsml-vitisai` (no automatic retry with another EP; it errors if the EP is
not installed/ready). This is separate from ORT CPU fallback for unsupported operators.
Auto retries during model loading; it does not recover from every failure during
first or subsequent inference.

For OpenVINO, `windowsml-openvino-cpu` / `windowsml-openvino-gpu` /
`windowsml-openvino-npu` restrict the device type and error if that type is unavailable.
MIGraphX remains unverified on target hardware. OpenVINO has limited Intel hardware
validation; GPU selection runs RMVPE on OpenVINO CPU. NPU remains unverified.
See the [backend guide](backends.md) for selection and support boundaries.

Check and install catalog EPs from the CLI:

```powershell
.\vc-rs.exe windowsml-eps list
.\vc-rs.exe windowsml-eps install            # auto-select the best EP
.\vc-rs.exe windowsml-eps install --provider nvtrtx --yes
```

## TensorRT execution (tensorrt package)

The tensorrt package runs on the **bundled TensorRT runtime**, so nothing beyond
the NVIDIA driver needs installing.

> ⚠️ TensorRT builds an engine **on first run and whenever the model or input
> shape changes**, which can make startup very slow. Subsequent runs reuse the
> cached engine and start faster.

See the [backend guide](backends.md) for requirements and initial builds.
For detailed performance characteristics see
[`tensorrt_performance_ja.md`](tensorrt_performance_ja.md).

## Engine-cache management

Engines built by TensorRT (tensorrt package) and by Windows ML TensorRT-RTX
(`windowsml-nvtrtx`) are stored under `%LOCALAPPDATA%\vc-rs\tensorrt-cache` and
share that root, not interchangeable engines (override the location with
`VC_RS_TENSORRT_CACHE_DIR`). Native
TensorRT uses a `native-trt-<major.minor.patch.build>` subdirectory so SDK upgrades
rebuild engines and timings once without reusing incompatible caches. Old SDK
caches remain available for rollback. Windows ML TensorRT-RTX keeps its existing
cache layout.
Inspect the location/size and clear the cache from the CLI:

```powershell
.\vc-rs.exe engine-cache info          # location, total size, per-model breakdown
.\vc-rs.exe engine-cache clear         # delete all (with confirmation)
.\vc-rs.exe engine-cache clear --yes   # delete all without confirmation
```

The cache is regenerable derived data — deleting it just rebuilds on the next
model load (only that run is slow again).
