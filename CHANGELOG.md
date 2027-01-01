# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
with versioned release entries only, and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Version numbers come from `[workspace.package].version` in the root
[`Cargo.toml`](Cargo.toml); the packaging scripts read the same field to name the
release archives. See [`docs/distribution.md`](docs/distribution.md) for the full
versioning and publishing procedure.

## [0.5.6] - 2026-12-27

### Added

- Japanese HuBERT (Applio) is available in the GUI, CLI, and VST3 editor for
  voice models trained with this embedder. The CLI command is
  `vc-rs embedders fetch applio-japanese-hubert-base --version 0.1.1`.
  The download includes the contributor's model card.

### Changed

- The GUI, VST3 editor, and `embedders list` now show one standard ContentVec
  choice for RVC v1/v2 and Applio v2. Saved selections keep their original
  model paths. The CLI still accepts `rvc-fairseq-base` and `applio-contentvec`.

### Fixed

- VST3 now handles host resets that arrive during offline preroll at startup
  or reload, so the next render starts with the correct stream state.
- VST3 waits for offline preroll to finish before showing **Running**.
- Native TensorRT keeps the engine build status visible while building a
  missing engine and shows the loading status for cached engines.

### Security

- Updated `serde_json` to 1.0.157 and `url` to 2.5.9 to address four RustSec
  advisories affecting JSON deserialization and URL handling.

### Distribution notes

- Windows binaries are not code-signed. Windows may display a security warning
  when downloading or running them.

## [0.5.5] - 2026-11-06

### Added

- Built-in PTH-to-ONNX conversion for Applio MRF HiFi-GAN and RefineGAN
  checkpoints, with shared streaming inference support.
- Verified embedder profile downloads in the GUI, CLI, and VST3 editor. The
  frontends share a cache, check pinned archive/member hashes, and retain each
  model package's documentation and license. Custom embedder paths and output
  overrides remain available and are preserved in saved settings.
- Audio device and input-denoiser switching during standalone conversion,
  including recovery when the selected output device becomes unavailable.

### Changed

- Kept advanced smoother selection in configuration files and the CLI, and
  removed its controls from the GUI and VST3 editor. Existing saved choices,
  including those selected in v0.5.4, are preserved. Missing settings continue
  to default to phase vocoder.
- Clarified backend names and device requirements in the GUI and VST3 editor.

### Fixed

- Preserved quiet RMS tails and clamped the final converted output after
  chunk joining and resampling.
- Supported long Unicode paths for native TensorRT engine and timing caches.
- Loaded Windows ML runtime DLLs from the resolved Windows App SDK package
  graph instead of relying on the host's DLL search path.
- Preserved audio device selections when devices are temporarily unavailable.
- Recovered VST3 conversion failures through Load / Reload and preserved
  restored project settings, including settings restored during model picking
  or embedder preparation.

### Security

- Updated vulnerable and yanked transitive dependencies.

### Distribution notes

- A retained TensorRT plan was observed to omit its auxiliary phase output.
  The existing CPU phase-carry fallback handles a discarded trace; the SDK/plan
  cause remains unresolved. Passing fallback tests does not establish correct
  auxiliary outputs for every engine.
- Windows binaries are not code-signed; Windows may display a security warning
  when downloading or running them.

## [0.5.4] - 2026-10-20

### Added

- Phase-vocoder chunk joining in the shared conversion pipeline, selectable
  in the GUI and VST3 settings or with `--smoother phase-vocoder` in the CLI.
- Smoother timing in WAV performance reports and a comparison workflow for
  listening to and measuring SOLA, PSOLA, and phase-vocoder output.

### Changed

- Phase-vocoder joining is now the default for CLI realtime/WAV conversion
  and for GUI/VST3 settings without a saved `smoother` value. Existing SOLA,
  PSOLA, and phase-vocoder settings are preserved; all three methods remain
  selectable.
- Optimized phase-vocoder crossfades with FFT-based synthesis while retaining
  the same nominal content latency for matched timing settings.

### Fixed

- Identified custom feature-extractor models as Embedder in setup and load
  progress instead of calling them ContentVec. Standard ContentVec downloads
  retain their model name.
- Interpolated RMS envelopes on their actual sample grid so overlapping model
  candidates use consistent gain timing.
- Clamped RVC output after RMS mixing and passthrough output after resampling
  even at unity output gain, preventing full-scale overshoot.
- Measured output RMS after chunk joining and resampling, including standalone
  output gain, so the output meter reflects the samples sent for playback.

### Security

- Updated WASAPI and ZIP dependencies to address RUSTSEC-2026-0332 and
  RUSTSEC-2026-0367 / 0368 / 0369.

### Distribution notes

- Phase-vocoder joining can increase worker processing time; check processing
  headroom with the models and chunk settings used for realtime conversion.
- Windows binaries are not code-signed; Windows may display a security warning
  when downloading or running them.

## [0.5.3] - 2026-10-04

### Changed

- Default source builds of the standalone CLI, GUI, and shared runtime now use
  Windows ML without enabling native TensorRT. TensorRT remains an explicit
  build feature; RNNoise and GTCRN remain enabled by default.

### Fixed

- Stabilized SOLA and PSOLA sliding-window energy calculations to avoid
  rounding errors affecting overlap alignment.
- Normalized integer WAV input using its original PCM bit depth.
- Preserved loaded VST3 models across host resets, processing-mode changes, and
  block-size changes. Offline export/freeze preserves the initial input and final
  partial chunk through latency compensation and tail processing.
- Corrected native TensorRT buffer initialization, engine-build serialization,
  and compatibility with supported RVC export conventions.
- Corrected streaming denoiser priming delay and RVC output candidate lengths,
  including the matching fixed GPU input profiles.
- Recovered from transient exclusive WASAPI capture errors and stopped sessions
  on fatal audio-stream errors while preserving diagnostics.
- Preserved still-voiced output tails after silent input chunks and compensated
  independent capture/render device clock drift with continuous output resampling.
- Delay-loaded native TensorRT DLLs in the GUI so an explicitly enabled combined
  build can start before those DLLs are needed.
- Included packaged `.vst3` module binaries in the release path-leak scan and
  retained explicit TensorRT coverage in the release Clippy gate.

### Distribution notes

- Prefer release builds for realtime use. The device-clock resampler has
  substantially higher CPU cost in unoptimized debug builds.
- Windows binaries are not code-signed; Windows may display a security warning
  when downloading or running them.

## [0.5.2] - 2026-09-19

### Added

- Explicit OpenVINO CPU, GPU, and NPU selection in the CLI, GUI, and VST3,
  with device discovery and guided first-time setup in the graphical interfaces.
- Optional CLI inference performance reports and WAV benchmarking tooling.

### Changed

- Improved VST3 control layout and displayed decibel parameters to two decimal
  places, preserving parameter IDs and saved settings.
- Made English the default README and expanded English/Japanese backend and
  hardware support documentation.
- Optimized OpenVINO GPU ContentVec loading with fixed input dimensions while
  keeping RVC input shapes dynamic.

### Fixed

- Corrected Windows ML automatic session fallback.
- Routed RMVPE to OpenVINO CPU when using OpenVINO GPU or the unrestricted
  OpenVINO provider to avoid incorrect pitch inference on the GPU.
- Corrected local VST3 bundle naming for side-by-side backend variants.

### Distribution notes

- OpenVINO NPU selection is available but has not been validated on NPU hardware.
  GPU selection does not guarantee that every operation runs on the GPU.
- Windows binaries are not code-signed; Windows may display a security warning
  when downloading or running them.

## [0.5.1] - 2026-09-13

### Added

- Guided GUI setup for models, execution providers, and audio device testing.
- Recently selected audio devices are prioritized in device pickers.
- GUI interaction tests for both isolated distribution backend variants.

### Changed

- Redesigned the main GUI controls, simplified status display, and moved setup
  and language controls into scrollable settings.
- Added clearer error highlighting and colored audio level meters.

### Fixed

- Preserved model export metadata during built-in PTH-to-ONNX conversion.
- Cleared stale GUI errors after a successful stop.

### Distribution notes

- Windows binaries are not code-signed; Windows may display a security warning
  when downloading or running them.

## [0.5.0] - 2026-09-07

### Added

- Built-in RVC PTH-to-ONNX conversion with GUI integration.
- Support for rvc-onnx-web streaming exports, including NSF phase and noise
  inputs, on native TensorRT and Windows ML TensorRT RTX.
- Realtime worker stop causes in engine status and usable execution providers
  from the live Windows ML catalog in provider pickers.

### Changed

- Windows ML packages now require Windows App SDK Runtime 2.1 or newer and use
  ONNX Runtime API 24 through ort 2.0.0-rc.13.
- Upgraded native TensorRT to 11.2.1 with CUDA 13.3 Update 1 and isolated native
  caches by SDK version. Existing engines rebuild on first use after upgrading.
- Consolidated provider abstraction in the shared core and updated dependencies.
- Release publishing now requires the CI formatting and Clippy checks to pass.

### Fixed

- Resolved the Windows ML bootstrapper beside the VST3 plugin instead of
  depending on the DAW's DLL search policy.
- Corrected resampling timelines and preserved final WAV tails.
- Corrected NSF phase carry across overlapping windows and kept RVC latent
  noise on an absolute frame timeline.
- Bounded PTH ZIP parsing with the zip crate and updated dependencies for
  security fixes.
- Deferred audio stream error logging away from the realtime callback.

### Performance

- Reduced fixed-hop resampler latency and reused RMS scratch buffers.

### Distribution notes

- Windows binaries are not code-signed; Windows may display a security warning
  when downloading or running them.

## [0.4.0] - 2026-06-25

### Added

- Standalone GTCRN input denoising across the shared runtime, CLI, GUI,
  Windows ML packages, and native TensorRT path.
- Optional ASIO support for standalone CLI and GUI builds, with per-direction
  audio host selection and RT-priority CPAL handling.
- Microsoft Store GUI-only MSIX packaging via the Windows App Development CLI.
- Offline chunk-join sweep tooling, model-free pipeline benchmarks, and
  validation shared across frontends.

### Changed

- Reworked the standalone audio host layer to support separate input and output
  backends.
- Optimized mono channel mixing, RMS mix-gain processing, output level
  postprocessing, and shared waveform handling.
- Expanded distribution packaging and release checks for GTCRN, Store MSIX, and
  version-specific GitHub release notes.

### Fixed

- Supported Applio-style RVC exports and models with the optional `rnd`
  latent-noise input.
- Accepted `f0: true` metadata and sized model windows at the exported model's
  sample rate.
- Failed fast when the Windows ML bootstrap DLL is missing and handled catalog
  execution-provider preparation consistently.
- Fixed TensorRT-only RVC profile builds.
- Validated conversion settings consistently across frontends.

## [0.3.0] - 2026-06-15

### Added

- Live passthrough switching for standalone sessions with a complete model set.
- Named GPU device selection for supported CUDA and TensorRT providers.
- Staged model-loading progress in the GUI.
- Chunk-join diagnostics for measuring output-boundary artifacts.
- Shared conversion-pipeline architecture guidance, CI checks, cargo-deny
  policy, a check-only pre-commit rustfmt hook, and CPU hot-path benchmarks.

### Changed

- GPU Priority now applies to every backend, not just native TensorRT: it sets a
  process-wide Windows GPU scheduling priority class (in addition to the
  TensorRT CUDA stream priority on that path), so the control is shown in the GUI
  for Windows ML / CPU builds as well. High additionally opts the process out of
  CPU power throttling (EcoQoS) so inference keeps full clock when the window is
  in the background, removing the large foreground/background timing difference.
- CLI, GUI, VST3, and WAV conversion now reuse shared chunk-conversion,
  smoothing, and output-assembly components.
- Standalone realtime processing now wakes the input worker when audio arrives
  instead of polling every 2 ms.
- The GUI chunk-size control now supports values down to 40 ms.
- Updated CPAL, nice-plug, egui, rfd, toml, rubato, and compatible transitive
  dependencies.

### Fixed

- Reduced audible chunk-join artifacts at small chunk sizes.
- Restored VST3 processing correctly after plugin reload.
- Opened CPAL streams using the device's native channel count.
- Surfaced Windows ML catalog execution-provider preparation failures.
- Ensured VST3 installation stages the required runtime DLLs.

### Performance

- Removed repeated allocation and redundant work from inference, DSP, and
  SOLA/PSOLA hot paths.
- Vectorized SOLA/PSOLA offset search and reused input-side inference buffers.

## [0.2.1] - 2026-06-10

### Added

- Standalone RNNoise input denoising in the GUI and CLI.
- Configurable input noise gate before RVC feature and F0 extraction, available
  in the standalone apps and VST3 plugin.
- Optional F0 post-processing support in the core RVC pipeline.
- On-demand download of explicitly selected Windows ML catalog execution
  providers during standalone GUI and CLI model loading.
- Deterministic CPU-only A/B audio comparison tooling for regression analysis.

### Changed

- Release publishing now relies on GitHub's asset digests instead of generating
  separate SHA-256 sidecar files.

## [0.2.0] - 2026-06-07

### Added

- Standalone GUI app (`vc-gui.exe`) backed by a shared realtime runtime, shipped
  alongside the CLI in the standalone packages.
- `doctor` CLI command for runtime diagnostics.
- TensorRT GPU priority control.

### Changed

- Standalone packages now bundle the GUI together with the CLI.
- Refined GUI runtime controls and diagnostics.
- Capped the TensorRT builder at 4 max threads.
- Distribution packaging now generates exact per-binary Rust license notices.
- TensorRT packages always bundle every GPU builder resource for full
  compatibility (removed the `-BuilderSm` packaging option).

### Fixed

- Preserved silent output buffering in the realtime worker.

### Docs

- Added distribution safety guidance, versioning, and publishing procedure
  ([`docs/distribution.md`](docs/distribution.md)).
- Added a release verification/publish script (`scripts/release.ps1`) and this
  changelog.

## [0.1.0] - 2026-06-05

Initial release.

### Added

- Rust RVC (Retrieval-based Voice Conversion) voice changer with two front-ends
  sharing one inference pipeline: the `vc-rs` CLI (real-time mic→speaker and
  WAV→WAV) and the `vc-vst3` VST3 plugin.
- Two distributed inference backends: Windows ML (broad GPU support incl.
  DirectML, via the Windows App SDK Runtime) and native TensorRT (NVIDIA-only,
  self-contained runtime).
- Side-by-side VST3 variants with isolated per-variant packaging.
- One-shot distribution packaging scripts for all four Windows x64 variants.
- Auto-generated bundled third-party license notices during packaging.

[0.5.6]: https://github.com/shirohata/vc-rs/compare/v0.5.5...v0.5.6
[0.5.5]: https://github.com/shirohata/vc-rs/compare/v0.5.4...v0.5.5
[0.5.4]: https://github.com/shirohata/vc-rs/compare/v0.5.3...v0.5.4
[0.5.3]: https://github.com/shirohata/vc-rs/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/shirohata/vc-rs/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/shirohata/vc-rs/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/shirohata/vc-rs/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/shirohata/vc-rs/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/shirohata/vc-rs/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/shirohata/vc-rs/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/shirohata/vc-rs/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/shirohata/vc-rs/releases/tag/v0.1.0
