use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering};

use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use rtrb::RingBuffer;
use thread_priority::{set_current_thread_priority, ThreadPriority};
use vc_core::dsp;
use vc_core::model_rvc::{
    set_process_gpu_priority, set_process_power_throttling, ChunkConverter, ChunkOutputConfig,
    ChunkStats, F0Config, GpuPriority, LiveParams, LoadProgress, NoiseGateShaping,
    OutputDynamicsConfig, RvcPipeline, RvcPipelineConfig,
};
use vc_core::sola::SmoothingKind;
use vc_core::validation::{
    validate_conversion_timing, validate_non_negative_f32, validate_rvc_chunk_ms,
    validate_unit_interval, ConversionTiming, RvcChunkTiming, CONVERSION_TIMING_LIMITS,
};
use vc_core::Provider;

use crate::audio::{self, AudioStream, RealtimeAudio};

const INPUT_QUEUE_CHUNKS: usize = 4;
const OUTPUT_QUEUE_CHUNKS: usize = 4;
const COMMAND_CAPACITY: usize = 8;

#[cfg(test)]
thread_local! { static MODEL_LOADS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
#[cfg(test)]
thread_local! { static FAIL_NEXT_PLAY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

#[cfg(test)]
#[path = "realtime/clock_tests.rs"]
mod clock_tests;
mod device_test;
mod reconfigure;
use device_test::DeviceTestSession;
pub use device_test::{DeviceTestConfig, DeviceTestSnapshot, TestOutput};
use reconfigure::{DenoiserChange, DeviceChange, ReconfigureMailbox, RetainedModel};

/// OS audio host / API. Modelled on cpal's `HostId` (the canonical serialized
/// tokens match: `wasapi`/`asio`/`coreaudio`/`alsa`/`jack`), so the same enum
/// works across platforms. Every variant is always defined — selecting one that
/// is unsupported on the running platform or build (e.g. ASIO without the `asio`
/// feature, or CoreAudio on Windows) errors at open/enumeration time rather than
/// being conditionally compiled away, which keeps frontend match arms and
/// value-enums stable across targets.
///
/// "Backend" in user-facing surfaces (CLI flags, GUI labels) maps onto these. The
/// shared-vs-exclusive choice is a separate option (`wasapi_*_exclusive`), not a
/// host: WASAPI shared routes through cpal, WASAPI exclusive through the bespoke
/// `wasapi_audio` path until cpal gains exclusive mode. See [`audio::cpal_host`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AudioHost {
    Wasapi,
    Asio,
    CoreAudio,
    Alsa,
    Jack,
}

// Not derivable: the default is platform-conditional (mirrors cpal::default_host),
// even though on any single target the active cfg branch collapses to one variant
// — which is what makes clippy think a derive would do.
#[allow(clippy::derivable_impls)]
impl Default for AudioHost {
    fn default() -> Self {
        // Mirror cpal::default_host() per platform so an unset/migrated value lands
        // on the native default.
        #[cfg(windows)]
        {
            AudioHost::Wasapi
        }
        #[cfg(target_os = "macos")]
        {
            AudioHost::CoreAudio
        }
        #[cfg(not(any(windows, target_os = "macos")))]
        {
            AudioHost::Alsa
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Smoother {
    Sola,
    Psola,
    #[default]
    PhaseVocoder,
}

impl Smoother {
    fn kind(self) -> SmoothingKind {
        match self {
            Self::Sola => SmoothingKind::Sola,
            Self::Psola => SmoothingKind::Psola,
            Self::PhaseVocoder => SmoothingKind::PhaseVocoder,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum DenoiserMode {
    #[default]
    Off,
    NoiseGate,
    Rnnoise,
    Gtcrn,
}

#[derive(Clone, Debug)]
pub struct RealtimeConfig {
    pub model: Option<PathBuf>,
    pub embedder: Option<PathBuf>,
    pub embedder_output: Option<String>,
    pub f0_model: Option<PathBuf>,
    pub provider: Provider,
    pub gpu_priority: GpuPriority,
    pub gpu_device_id: u32,
    // Host is per direction: input and output are independent streams (and
    // independent clock domains, already resampled between by the engine), so
    // e.g. input WASAPI + output ASIO is a valid combination.
    pub input_host: AudioHost,
    pub output_host: AudioHost,
    pub input_device: Option<String>,
    pub output_device: Option<String>,
    pub wasapi_input_exclusive: bool,
    pub wasapi_output_exclusive: bool,
    pub wasapi_buffer_ms: u32,
    pub chunk_ms: u32,
    pub crossfade_ms: u32,
    pub sola_search_ms: u32,
    pub smoother: Smoother,
    pub rvc_output_tail_discard_ms: u32,
    pub extra_convert_ms: u32,
    pub f0: F0Config,
    pub denoiser_mode: DenoiserMode,
    // GTCRN model directory (holds gtcrn_stream.onnx). Required only when
    // `denoiser_mode == Gtcrn`; ignored otherwise.
    pub gtcrn_model_dir: Option<PathBuf>,
    // Gate shaping remains load-scoped; standalone method changes use the
    // prepared-denoiser control path, and threshold uses LiveParams.
    pub noise_gate_shaping: NoiseGateShaping,
    pub output_dynamics: OutputDynamicsConfig,
    pub passthrough: bool,
    pub debug_input_wav: Option<PathBuf>,
    pub debug_output_wav: Option<PathBuf>,
}

impl Default for RealtimeConfig {
    fn default() -> Self {
        Self {
            model: None,
            embedder: None,
            embedder_output: None,
            f0_model: None,
            provider: Provider::Cpu,
            gpu_priority: GpuPriority::default(),
            gpu_device_id: 0,
            input_host: AudioHost::default(),
            output_host: AudioHost::default(),
            input_device: None,
            output_device: None,
            wasapi_input_exclusive: false,
            wasapi_output_exclusive: false,
            wasapi_buffer_ms: 0,
            chunk_ms: 500,
            crossfade_ms: 85,
            sola_search_ms: 12,
            smoother: Smoother::default(),
            rvc_output_tail_discard_ms: 10,
            extra_convert_ms: 100,
            f0: F0Config::default(),
            denoiser_mode: DenoiserMode::Off,
            gtcrn_model_dir: None,
            noise_gate_shaping: NoiseGateShaping::default(),
            output_dynamics: OutputDynamicsConfig::default(),
            passthrough: false,
            debug_input_wav: None,
            debug_output_wav: None,
        }
    }
}

impl RealtimeConfig {
    fn has_complete_model_set(&self) -> bool {
        self.model.is_some() && self.embedder.is_some()
    }

    pub fn validate(&self) -> Result<()> {
        if self.wasapi_input_exclusive && self.input_host != AudioHost::Wasapi {
            bail!("WASAPI exclusive input requires the WASAPI input host");
        }
        if self.wasapi_output_exclusive && self.output_host != AudioHost::Wasapi {
            bail!("WASAPI exclusive output requires the WASAPI output host");
        }
        validate_conversion_timing(
            ConversionTiming {
                chunk_ms: self.chunk_ms,
                crossfade_ms: self.crossfade_ms,
                sola_search_ms: self.sola_search_ms,
                tail_discard_ms: self.rvc_output_tail_discard_ms,
                extra_convert_ms: self.extra_convert_ms,
            },
            CONVERSION_TIMING_LIMITS,
        )?;
        // A complete model set is loaded even if the session starts in
        // passthrough, because live switching can activate RVC later.
        if self.has_complete_model_set() || !self.passthrough {
            validate_rvc_chunk_ms(self.chunk_ms)?;
        }
        validate_unit_interval("RMS mix rate", self.output_dynamics.rms_mix_rate)?;
        validate_non_negative_f32("F0 threshold", self.f0.f0_threshold)?;
        validate_non_negative_f32("silence threshold", self.f0.silence_threshold)?;
        validate_non_negative_f32("noise gate attack (ms)", self.noise_gate_shaping.attack_ms)?;
        validate_non_negative_f32(
            "noise gate release (ms)",
            self.noise_gate_shaping.release_ms,
        )?;
        validate_unit_interval("noise gate floor", self.noise_gate_shaping.floor)?;
        validate_non_negative_f32("target output RMS", self.output_dynamics.target_output_rms)?;
        validate_non_negative_f32("max output gain", self.output_dynamics.max_output_gain)?;
        if !self.passthrough && (self.model.is_none() || self.embedder.is_none()) {
            bail!("model and embedder are required");
        }
        if self.denoiser_mode == DenoiserMode::Gtcrn && self.gtcrn_model_dir.is_none() {
            bail!("GTCRN denoiser requires a model directory (gtcrn_model_dir)");
        }
        Ok(())
    }

    fn chunk_samples(&self, input_rate: u32, output_rate: u32) -> Result<(usize, usize)> {
        if self.has_complete_model_set() {
            let timing = RvcChunkTiming::from_ms(self.chunk_ms, input_rate)?;
            Ok((
                timing.input_chunk_samples,
                timing.samples_at_rate(output_rate)?,
            ))
        } else {
            Ok((
                dsp::chunk_samples_for_rate(input_rate, self.chunk_ms),
                dsp::chunk_samples_for_rate(output_rate, self.chunk_ms),
            ))
        }
    }

    /// Builds the borrowed `RvcPipelineConfig` for the realtime worker, mapping
    /// the static engine config plus a live snapshot into the engine's load-time
    /// shape. Centralizing this here keeps the static→pipeline field copy in one
    /// place; `output_extra_ms` / `volume_excluded_ms` are derived from the
    /// crossfade/SOLA/tail knobs, not stored, so they live with the mapping.
    ///
    /// Only valid when all model paths are present. This includes switchable
    /// sessions whose initial route is passthrough; their RVC pipeline is still
    /// loaded for later live activation. The live snapshot seeds the load-time
    /// params; per-block updates still flow through `RvcPipeline::apply_live`.
    fn pipeline_config<'a>(
        &'a self,
        sample_rate: u32,
        chunk_samples: usize,
        live: &LiveParams,
        progress: Option<&'a dyn Fn(LoadProgress)>,
    ) -> RvcPipelineConfig<'a> {
        let output_extra_ms = self
            .crossfade_ms
            .saturating_add(self.sola_search_ms)
            .saturating_add(self.rvc_output_tail_discard_ms);
        RvcPipelineConfig {
            model: self.model.as_ref().expect("validated"),
            embedder: self.embedder.as_ref().expect("validated"),
            embedder_output: self.embedder_output.as_deref(),
            f0_model: self.f0_model.as_deref(),
            provider: self.provider,
            gpu_priority: self.gpu_priority,
            gpu_device_id: self.gpu_device_id,
            sample_rate,
            chunk_samples,
            speaker_id: live.speaker_id,
            pitch_shift: live.pitch_shift,
            f0: self.f0.clone(),
            input_gain: live.input_gain,
            noise_gate_enabled: self.denoiser_mode == DenoiserMode::NoiseGate,
            noise_gate_threshold: live.noise_gate_threshold,
            noise_gate_shaping: self.noise_gate_shaping,
            output_extra_ms,
            volume_excluded_ms: self.crossfade_ms,
            extra_convert_ms: self.extra_convert_ms,
            output_gain: live.output_gain,
            output_dynamics: self.output_dynamics,
            progress,
        }
    }
}

/// Last successfully applied GUI-editable runtime settings, independent of the
/// most recent request's success/failure. Keep device selection intent separate
/// from the resolved endpoint: `None` means the user selected Default.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct AppliedRuntimeConfig {
    pub input_host: AudioHost,
    pub input_device: Option<String>,
    pub output_host: AudioHost,
    pub output_device: Option<String>,
    pub denoiser_mode: DenoiserMode,
    pub gtcrn_model_dir: Option<PathBuf>,
}

impl AppliedRuntimeConfig {
    fn from_config(config: &RealtimeConfig) -> Self {
        Self {
            input_host: config.input_host,
            input_device: config.input_device.clone(),
            output_host: config.output_host,
            output_device: config.output_device.clone(),
            denoiser_mode: config.denoiser_mode,
            gtcrn_model_dir: config.gtcrn_model_dir.clone(),
        }
    }
}

// `LiveParams` itself now lives in vc-core (re-exported via `lib.rs`) so the
// per-chunk live-update path is shared with the VST3 host callback; this is the
// lock-free worker-facing mirror that the audio side never touches.
#[derive(Default)]
struct AtomicLiveParams {
    pitch_shift: AtomicU32,
    speaker_id: AtomicI64,
    input_gain: AtomicU32,
    output_gain: AtomicU32,
    noise_gate_enabled: AtomicBool,
    noise_gate_threshold: AtomicU32,
}

impl AtomicLiveParams {
    fn new(value: LiveParams) -> Self {
        let this = Self::default();
        this.store(value);
        this
    }

    fn store(&self, value: LiveParams) {
        self.store_controls(value);
        self.noise_gate_enabled
            .store(value.noise_gate_enabled, Ordering::Relaxed);
    }

    fn store_controls(&self, value: LiveParams) {
        self.pitch_shift
            .store(value.pitch_shift.to_bits(), Ordering::Relaxed);
        self.speaker_id.store(value.speaker_id, Ordering::Relaxed);
        self.input_gain
            .store(value.input_gain.to_bits(), Ordering::Relaxed);
        self.output_gain
            .store(value.output_gain.to_bits(), Ordering::Relaxed);
        self.noise_gate_threshold
            .store(value.noise_gate_threshold.to_bits(), Ordering::Relaxed);
    }

    fn load(&self) -> LiveParams {
        LiveParams {
            pitch_shift: f32::from_bits(self.pitch_shift.load(Ordering::Relaxed)),
            speaker_id: self.speaker_id.load(Ordering::Relaxed),
            input_gain: f32::from_bits(self.input_gain.load(Ordering::Relaxed)),
            output_gain: f32::from_bits(self.output_gain.load(Ordering::Relaxed)),
            noise_gate_enabled: self.noise_gate_enabled.load(Ordering::Relaxed),
            noise_gate_threshold: f32::from_bits(self.noise_gate_threshold.load(Ordering::Relaxed)),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum EngineState {
    #[default]
    Stopped,
    Starting,
    Running,
    Stopping,
    Error,
}

#[derive(Clone, Debug, Default)]
pub struct EngineStatusSnapshot {
    /// Changes only after a newly requested conversion session starts. Frontends
    /// must not confirm a preview using a stale Running snapshot from its predecessor.
    pub session_revision: u64,
    pub reconfiguration_revision: u64,
    pub reconfiguration_error: Option<String>,
    /// Audio reconfiguration can resume a retained model after either endpoint
    /// fails. The original input-era name is retained for API compatibility.
    pub input_recoverable: bool,
    /// Authoritative applied state, also present after a later request fails.
    pub applied_runtime: Option<AppliedRuntimeConfig>,
    pub state: EngineState,
    pub message: String,
    pub detail: Option<String>,
    pub input_device: String,
    pub output_device: String,
    pub input_sample_rate: u32,
    pub output_sample_rate: u32,
    /// Negotiated endpoint formats, captured off the audio callback path.
    pub input_format: String,
    pub output_format: String,
    pub passthrough_live_switchable: bool,
}

#[derive(Clone, Debug, Default)]
pub struct DeviceList {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub error: Option<String>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TelemetrySnapshot {
    pub chunks: u64,
    pub inference_us: u64,
    pub processing_us: u64,
    /// Nominal content hold in output samples; not device-to-device latency.
    /// None before the first RVC chunk and while passthrough is active.
    pub content_delay_samples: Option<u64>,
    pub input_rms: f32,
    pub output_rms: f32,
    /// Device input peak after live gain, before clipping and denoising.
    pub input_peak: f32,
    /// Peak of the assembled output chunk sent to the device queue.
    pub output_peak: f32,
    pub input_overruns: u64,
    pub output_underruns: u64,
    pub output_dropped_samples: u64,
    pub output_buffer_samples: u64,
    /// Device ASRC correction; positive means more output samples per input hop.
    pub output_clock_correction_ppm: f32,
    /// Learned queue phase at the pre-inference hop boundary (not total latency).
    pub output_clock_target_samples: u64,
    pub output_reserve_samples: u64,
    pub output_resample_delay_samples: Option<u64>,
}

#[derive(Default)]
struct Telemetry {
    chunks: AtomicU64,
    inference_us: AtomicU64,
    processing_us: AtomicU64,
    // Zero encodes unknown; sample count + 1 encodes a known value, including
    // zero. One atomic avoids racing a validity flag against the sample count.
    content_delay_encoded: AtomicU64,
    input_rms_bits: AtomicU32,
    output_rms_bits: AtomicU32,
    input_peak_bits: AtomicU32,
    output_peak_bits: AtomicU32,
    input_overruns: AtomicU64,
    output_underruns: AtomicU64,
    output_dropped_samples: AtomicU64,
    output_buffer_samples: AtomicU64,
    output_clock_ppm_bits: AtomicU32,
    output_clock_target_samples: AtomicU64,
    output_reserve_samples: AtomicU64,
    output_resample_delay_encoded: AtomicU64,
    output_callback_frames: AtomicU64,
    output_ready: AtomicBool,
}

impl Telemetry {
    fn reset(&self) {
        self.chunks.store(0, Ordering::Relaxed);
        self.inference_us.store(0, Ordering::Relaxed);
        self.processing_us.store(0, Ordering::Relaxed);
        self.content_delay_encoded.store(0, Ordering::Relaxed);
        self.input_rms_bits.store(0, Ordering::Relaxed);
        self.output_rms_bits.store(0, Ordering::Relaxed);
        self.input_peak_bits.store(0, Ordering::Relaxed);
        self.output_peak_bits.store(0, Ordering::Relaxed);
        self.input_overruns.store(0, Ordering::Relaxed);
        self.output_underruns.store(0, Ordering::Relaxed);
        self.output_dropped_samples.store(0, Ordering::Relaxed);
        self.output_buffer_samples.store(0, Ordering::Relaxed);
        self.output_clock_ppm_bits.store(0, Ordering::Relaxed);
        self.output_clock_target_samples.store(0, Ordering::Relaxed);
        self.output_reserve_samples.store(0, Ordering::Relaxed);
        self.output_resample_delay_encoded
            .store(0, Ordering::Relaxed);
        self.output_callback_frames.store(0, Ordering::Relaxed);
        self.output_ready.store(false, Ordering::Relaxed);
    }

    fn snapshot(&self) -> TelemetrySnapshot {
        TelemetrySnapshot {
            chunks: self.chunks.load(Ordering::Relaxed),
            inference_us: self.inference_us.load(Ordering::Relaxed),
            processing_us: self.processing_us.load(Ordering::Relaxed),
            content_delay_samples: self
                .content_delay_encoded
                .load(Ordering::Relaxed)
                .checked_sub(1),
            input_rms: f32::from_bits(self.input_rms_bits.load(Ordering::Relaxed)),
            output_rms: f32::from_bits(self.output_rms_bits.load(Ordering::Relaxed)),
            input_peak: f32::from_bits(self.input_peak_bits.load(Ordering::Relaxed)),
            output_peak: f32::from_bits(self.output_peak_bits.load(Ordering::Relaxed)),
            input_overruns: self.input_overruns.load(Ordering::Relaxed),
            output_underruns: self.output_underruns.load(Ordering::Relaxed),
            output_dropped_samples: self.output_dropped_samples.load(Ordering::Relaxed),
            output_buffer_samples: self.output_buffer_samples.load(Ordering::Relaxed),
            output_clock_correction_ppm: f32::from_bits(
                self.output_clock_ppm_bits.load(Ordering::Relaxed),
            ),
            output_clock_target_samples: self.output_clock_target_samples.load(Ordering::Relaxed),
            output_reserve_samples: self.output_reserve_samples.load(Ordering::Relaxed),
            output_resample_delay_samples: self
                .output_resample_delay_encoded
                .load(Ordering::Relaxed)
                .checked_sub(1),
        }
    }
}

// Boxing the large `Apply` payload is intentionally declined: these commands
// flow at control-message cadence (model/config changes), not per audio block,
// so the size disparity costs nothing worth an extra heap allocation + indirection
// on every push. Kept inline so the worker's command path stays allocation-free.
#[allow(clippy::large_enum_variant)]
enum Command {
    DeviceTest(DeviceTestConfig),
    Apply(RealtimeConfig),
    Stop,
    // (input_host, output_host): inputs are enumerated from the input host and
    // outputs from the output host.
    RefreshDevices(AudioHost, AudioHost),
    Shutdown,
}

pub struct EngineController {
    test_snapshot: Arc<Mutex<DeviceTestSnapshot>>,
    tx: SyncSender<Command>,
    status: Arc<Mutex<EngineStatusSnapshot>>,
    devices: Arc<Mutex<DeviceList>>,
    telemetry: Arc<Telemetry>,
    live: Arc<AtomicLiveParams>,
    passthrough: Arc<AtomicBool>,
    control: Option<JoinHandle<()>>,
    reconfigure: Arc<ReconfigureMailbox>,
}

impl EngineController {
    pub fn new(initial_live: LiveParams) -> Self {
        let (tx, rx) = mpsc::sync_channel(COMMAND_CAPACITY);
        let reconfigure = Arc::new(ReconfigureMailbox::default());
        let status = Arc::new(Mutex::new(EngineStatusSnapshot::default()));
        let devices = Arc::new(Mutex::new(DeviceList::default()));
        let telemetry = Arc::new(Telemetry::default());
        let live = Arc::new(AtomicLiveParams::new(initial_live));
        let passthrough = Arc::new(AtomicBool::new(false));
        let test_snapshot = Arc::new(Mutex::new(DeviceTestSnapshot::default()));
        let control = {
            let status = Arc::clone(&status);
            let devices = Arc::clone(&devices);
            let telemetry = Arc::clone(&telemetry);
            let live = Arc::clone(&live);
            let passthrough = Arc::clone(&passthrough);
            let test_snapshot = Arc::clone(&test_snapshot);
            let reconfigure = Arc::clone(&reconfigure);
            thread::Builder::new()
                .name("vc-app-control".to_string())
                .stack_size(64 * 1024 * 1024)
                .spawn(move || {
                    control_loop(
                        rx,
                        status,
                        devices,
                        telemetry,
                        live,
                        passthrough,
                        test_snapshot,
                        reconfigure,
                    )
                })
                .expect("failed to spawn vc-app control thread")
        };
        Self {
            test_snapshot,
            tx,
            status,
            devices,
            telemetry,
            live,
            passthrough,
            control: Some(control),
            reconfigure,
        }
    }

    pub fn apply_config(&self, config: RealtimeConfig) -> Result<()> {
        config.validate()?;
        self.reconfigure.cancel();
        self.try_command(Command::Apply(config))
    }

    /// Starts/reconfigures model-free diagnostics, replacing any prior session.
    pub fn start_device_test(&self, config: DeviceTestConfig) -> Result<()> {
        self.reconfigure.cancel();
        self.try_command(Command::DeviceTest(config))
    }

    pub fn device_test_snapshot(&self) -> DeviceTestSnapshot {
        self.test_snapshot
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default()
    }

    /// Change only input selection, retaining applied model/output settings.
    pub fn change_input(&self, host: AudioHost, device: Option<String>) -> Result<u64> {
        self.reconfigure.request(DeviceChange { host, device })
    }

    /// Change only output selection, retaining applied model/input settings.
    /// Matching device rates reuse inference sessions; a rate change reloads
    /// through the shared pipeline. Device opening happens on the control thread.
    pub fn change_output(&self, host: AudioHost, device: Option<String>) -> Result<u64> {
        self.reconfigure.request_output(host, device)
    }

    pub fn change_denoiser(&self, mode: DenoiserMode, model_dir: Option<PathBuf>) -> Result<u64> {
        self.reconfigure
            .request_denoiser(DenoiserChange { mode, model_dir })
    }

    pub fn stop(&self) -> Result<()> {
        self.reconfigure.cancel();
        self.try_command(Command::Stop)
    }

    pub fn refresh_devices(&self, input_host: AudioHost, output_host: AudioHost) -> Result<()> {
        self.try_command(Command::RefreshDevices(input_host, output_host))
    }

    pub fn set_live_params(&self, params: LiveParams) {
        self.live.store(params);
    }

    /// GUI method selection belongs to the reconfiguration control path. Other
    /// live edits must not echo an unobserved/stale gate ACK back into the DSP.
    pub fn set_live_controls(&self, params: LiveParams) {
        self.live.store_controls(params);
    }

    pub fn set_passthrough(&self, enabled: bool) {
        self.passthrough.store(enabled, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> (EngineStatusSnapshot, TelemetrySnapshot, DeviceList) {
        let status = self.status.lock().map(|s| s.clone()).unwrap_or_default();
        let devices = self.devices.lock().map(|d| d.clone()).unwrap_or_default();
        (status, self.telemetry.snapshot(), devices)
    }

    fn try_command(&self, command: Command) -> Result<()> {
        self.tx.try_send(command).map_err(|err| match err {
            TrySendError::Full(_) => anyhow!("engine command queue is full"),
            TrySendError::Disconnected(_) => anyhow!("engine control thread has stopped"),
        })
    }
}

impl Drop for EngineController {
    fn drop(&mut self) {
        self.reconfigure.cancel();
        let _ = self.tx.send(Command::Shutdown);
        if let Some(control) = self.control.take() {
            let _ = control.join();
        }
    }
}

// These are the controller's independent shared handles, never callback state.
#[allow(clippy::too_many_arguments)]
fn control_loop(
    rx: Receiver<Command>,
    status: Arc<Mutex<EngineStatusSnapshot>>,
    devices: Arc<Mutex<DeviceList>>,
    telemetry: Arc<Telemetry>,
    live: Arc<AtomicLiveParams>,
    passthrough: Arc<AtomicBool>,
    test_snapshot: Arc<Mutex<DeviceTestSnapshot>>,
    reconfigure: Arc<ReconfigureMailbox>,
) {
    let mut session: Option<RealtimeSession> = None;
    let mut test_session: Option<DeviceTestSession> = None;
    let mut session_revision = 0_u64;
    let mut recovery: Option<(RealtimeConfig, Option<RetainedModel>)> = None;
    loop {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(Command::DeviceTest(config)) => {
                recovery = None;
                drop(session.take());
                drop(test_session.take());
                telemetry.reset();
                set_status(&status, EngineState::Stopped, "Stopped");
                match DeviceTestSession::start(config, live.clone(), test_snapshot.clone()) {
                    Ok(new_session) => test_session = Some(new_session),
                    Err(error) => {
                        *test_snapshot.lock().unwrap() = DeviceTestSnapshot {
                            output_error: Some(format!("{error:#}")),
                            ..Default::default()
                        };
                    }
                }
            }
            Ok(Command::Apply(config)) => {
                recovery = None;
                drop(test_session.take());
                *test_snapshot.lock().unwrap() = DeviceTestSnapshot::default();
                passthrough.store(config.passthrough, Ordering::Relaxed);
                set_status(&status, EngineState::Stopping, "Stopping previous session");
                drop(session.take());
                set_status(&status, EngineState::Starting, "Validating configuration");
                telemetry.reset();
                match RealtimeSession::start(
                    config,
                    Arc::clone(&telemetry),
                    Arc::clone(&live),
                    Arc::clone(&passthrough),
                    &status,
                ) {
                    Ok(new_session) => {
                        session_revision += 1;
                        if let Ok(mut current) = status.lock() {
                            *current = new_session.status();
                            current.session_revision = session_revision;
                        }
                        session = Some(new_session);
                    }
                    Err(err) => set_error(&status, &err),
                }
            }
            Ok(Command::Stop) => {
                recovery = None;
                drop(test_session.take());
                *test_snapshot.lock().unwrap() = DeviceTestSnapshot::default();
                set_status(&status, EngineState::Stopping, "Stopping");
                drop(session.take());
                set_status(&status, EngineState::Stopped, "Stopped");
            }
            Ok(Command::RefreshDevices(input_host, output_host)) => {
                let result = device_list(input_host, output_host);
                if let Ok(mut current) = devices.lock() {
                    *current = result;
                }
            }
            Ok(Command::Shutdown) | Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) => {}
        }
        if test_session.as_ref().is_some_and(DeviceTestSession::failed) {
            drop(test_session.take());
            let mut state = test_snapshot.lock().unwrap();
            state.active = false;
            state.output = TestOutput::Silent;
            state.rms = 0.0;
            state.peak = 0.0;
            state.output_error.get_or_insert_with(|| {
                "Audio device disconnected or test worker stopped. Retry the device test.".into()
            });
        }
        reconfigure::apply_pending(
            &reconfigure,
            &mut session,
            &mut recovery,
            &telemetry,
            &live,
            &passthrough,
            &status,
            session_revision,
        );
        let mut audio_failure = None;
        if let Some(session) = session.as_mut() {
            for (message, stream) in [
                ("Input audio stream stopped", &mut session.input_stream),
                ("Output audio stream stopped", &mut session.output_stream),
            ] {
                if let Some(stream) = stream {
                    if stream.report_errors() {
                        audio_failure.get_or_insert(message);
                    }
                }
            }
        }
        if let Some(message) = audio_failure {
            if let Some(failed) = session.take() {
                handle_audio_failure(failed, &mut recovery, &status, message);
            }
        } else if session
            .as_ref()
            .is_some_and(|s| !s.running.load(Ordering::Relaxed))
        {
            // Carry the worker's real failure (e.g. a backend that cannot run the
            // model) into the status detail, not just the generic message.
            let detail = session.as_ref().and_then(|s| s.last_error());
            drop(session.take());
            set_error_message(&status, "Realtime worker stopped", detail);
        }
    }
    drop(session);
}

fn handle_audio_failure(
    mut failed: RealtimeSession,
    recovery: &mut Option<(RealtimeConfig, Option<RetainedModel>)>,
    status: &Mutex<EngineStatusSnapshot>,
    message: &str,
) {
    let detail = failed.last_error();
    // Either endpoint can disappear while inference is healthy. Join before
    // retaining its model, just as for an explicit device switch. An inference
    // failure must still release its unusable model instead of offering reuse.
    *recovery = if failed.running.load(Ordering::Relaxed) {
        Some((failed.config.clone(), failed.suspend()))
    } else {
        None
    };
    set_error_message(status, message, detail);
    status.lock().unwrap().input_recoverable = recovery.is_some();
}

fn set_status(
    status: &Mutex<EngineStatusSnapshot>,
    state: EngineState,
    message: impl Into<String>,
) {
    if let Ok(mut status) = status.lock() {
        status.state = state;
        status.message = message.into();
        status.detail = None;
        if state != EngineState::Running {
            status.input_format.clear();
            status.output_format.clear();
            status.input_device.clear();
            status.output_device.clear();
            status.input_sample_rate = 0;
            status.output_sample_rate = 0;
            status.passthrough_live_switchable = false;
        }
        if matches!(state, EngineState::Stopped | EngineState::Stopping) {
            status.input_recoverable = false;
            status.reconfiguration_error = None;
            status.applied_runtime = None;
        }
    }
}

/// Set an error status with an explicit message and optional detail (e.g. the
/// worker's captured failure). Mirrors `set_error` but for a message that is not
/// itself an `anyhow::Error`.
fn set_error_message(
    status: &Mutex<EngineStatusSnapshot>,
    message: impl Into<String>,
    detail: Option<String>,
) {
    if let Ok(mut status) = status.lock() {
        status.state = EngineState::Error;
        status.input_recoverable = false;
        status.message = message.into();
        status.detail = detail;
        status.input_format.clear();
        status.output_format.clear();
        status.input_device.clear();
        status.output_device.clear();
        status.input_sample_rate = 0;
        status.output_sample_rate = 0;
        status.passthrough_live_switchable = false;
    }
}

fn set_error(status: &Mutex<EngineStatusSnapshot>, error: &anyhow::Error) {
    if let Ok(mut status) = status.lock() {
        status.state = EngineState::Error;
        status.input_recoverable = false;
        status.message = error.to_string();
        status.detail = Some(format!("{error:#}"));
        status.input_format.clear();
        status.output_format.clear();
        status.input_device.clear();
        status.output_device.clear();
        status.input_sample_rate = 0;
        status.output_sample_rate = 0;
        status.passthrough_live_switchable = false;
    }
}

fn load_progress_message(progress: LoadProgress) -> String {
    match progress {
        LoadProgress::Idle => "Idle".to_string(),
        LoadProgress::ValidatingConfig => "Validating configuration".to_string(),
        LoadProgress::PreparingProvider => "Preparing execution provider".to_string(),
        LoadProgress::DownloadingProvider => "Downloading execution provider".to_string(),
        LoadProgress::BuildingEngine { role } => {
            format!("Building {} TensorRT engine", role.label())
        }
        LoadProgress::LoadingModel { role } => format!("Loading {} model", role.label()),
        LoadProgress::OpeningAudioDevices => "Opening audio devices".to_string(),
        LoadProgress::Running => "Running".to_string(),
        LoadProgress::Failed => "Failed".to_string(),
    }
}

fn device_list(input_host: AudioHost, output_host: AudioHost) -> DeviceList {
    // Inputs and outputs can come from different hosts, so enumerate each
    // direction from its own host and surface the first error if either fails.
    // Enumeration always goes through cpal (it lists every host's devices,
    // including WASAPI shared — the bespoke WASAPI path is only the exclusive-mode
    // opener, not a separate device list).
    let inputs = audio::cpal_input_names(input_host);
    let outputs = audio::cpal_output_names(output_host);
    let error = inputs
        .as_ref()
        .err()
        .or(outputs.as_ref().err())
        .map(|err| format!("{err:#}"));
    DeviceList {
        inputs: inputs.unwrap_or_default(),
        outputs: outputs.unwrap_or_default(),
        error,
    }
}

enum PassthroughDenoiser {
    Off,
    Gate(dsp::NoiseGate),
    #[cfg(feature = "rnnoise")]
    Rnnoise(Box<vc_core::denoise::RnnoiseDenoiser>),
    // Device-rate GTCRN instance, independent of the RVC-path 16 kHz one; its
    // adapter resamplers engage (device <-> 16 kHz). Boxed like the others.
    #[cfg(feature = "gtcrn")]
    Gtcrn(Box<vc_core::denoise::GtcrnDenoiser>),
}

struct PassthroughProcessor {
    mode: DenoiserMode,
    shaping: NoiseGateShaping,
    input_rate: u32,
    output_rate: u32,
    // GTCRN model dir, used only when `mode == Gtcrn` to (re)build the denoiser.
    // Read only on the `gtcrn`-gated reset arm; inert without that feature.
    #[cfg_attr(not(feature = "gtcrn"), allow(dead_code))]
    gtcrn_model_dir: Option<PathBuf>,
    #[cfg(feature = "gtcrn")]
    gtcrn_backend: vc_core::denoise::GtcrnBackend,
    denoiser: PassthroughDenoiser,
    resampler: dsp::StreamingResampleMono,
    adaptive_enabled: bool,
    adaptive_resampler: Option<dsp::AdaptiveOutputResampler>,
    correction_ppm: f64,
    input_scratch: Vec<f32>,
}

impl PassthroughProcessor {
    fn new(
        mode: DenoiserMode,
        shaping: NoiseGateShaping,
        input_rate: u32,
        output_rate: u32,
        gtcrn_model_dir: Option<PathBuf>,
        #[cfg(feature = "gtcrn")] gtcrn_backend: vc_core::denoise::GtcrnBackend,
        live: &LiveParams,
    ) -> Result<Self> {
        let mut processor = Self {
            mode,
            shaping,
            input_rate,
            output_rate,
            gtcrn_model_dir,
            #[cfg(feature = "gtcrn")]
            gtcrn_backend,
            denoiser: PassthroughDenoiser::Off,
            resampler: dsp::StreamingResampleMono::new(input_rate as usize, output_rate as usize)?,
            adaptive_enabled: false,
            adaptive_resampler: None,
            correction_ppm: 0.0,
            input_scratch: Vec::new(),
        };
        processor.reset(live)?;
        Ok(processor)
    }

    fn reset(&mut self, live: &LiveParams) -> Result<()> {
        self.adaptive_resampler = None;
        self.resampler =
            dsp::StreamingResampleMono::new(self.input_rate as usize, self.output_rate as usize)?;
        #[cfg(feature = "gtcrn")]
        if let PassthroughDenoiser::Gtcrn(denoiser) = &mut self.denoiser {
            denoiser.reset()?;
            return Ok(());
        }
        self.denoiser = match self.mode {
            DenoiserMode::Rnnoise => {
                #[cfg(feature = "rnnoise")]
                {
                    PassthroughDenoiser::Rnnoise(Box::new(vc_core::denoise::RnnoiseDenoiser::new(
                        self.input_rate,
                    )?))
                }
                #[cfg(not(feature = "rnnoise"))]
                {
                    bail!("RNNoise support is not enabled in this build")
                }
            }
            DenoiserMode::Gtcrn => {
                #[cfg(feature = "gtcrn")]
                {
                    let model_dir = self.gtcrn_model_dir.as_deref().ok_or_else(|| {
                        anyhow!("GTCRN denoiser requires a model directory (gtcrn_model_dir)")
                    })?;
                    PassthroughDenoiser::Gtcrn(Box::new(vc_core::denoise::GtcrnDenoiser::new(
                        vc_core::denoise::GtcrnConfig {
                            model_dir,
                            backend: self.gtcrn_backend,
                        },
                        self.input_rate,
                    )?))
                }
                #[cfg(not(feature = "gtcrn"))]
                {
                    bail!("GTCRN support is not enabled in this build")
                }
            }
            DenoiserMode::Off | DenoiserMode::NoiseGate => PassthroughDenoiser::Off,
        };
        self.update_live_denoiser(live);
        Ok(())
    }

    fn enable_adaptive_output(&mut self) {
        self.adaptive_enabled = true;
    }

    fn update_live_denoiser(&mut self, live: &LiveParams) {
        // Stateful denoisers change through the prepared-pair control path;
        // ordinary live gate updates must never tear them down.
        if self.mode == DenoiserMode::Rnnoise || self.mode == DenoiserMode::Gtcrn {
            return;
        }
        if !live.noise_gate_enabled {
            self.denoiser = PassthroughDenoiser::Off;
            return;
        }
        match &mut self.denoiser {
            PassthroughDenoiser::Gate(gate) => gate.set_threshold(live.noise_gate_threshold),
            _ => {
                self.denoiser = PassthroughDenoiser::Gate(dsp::NoiseGate::new(
                    self.input_rate as f32,
                    live.noise_gate_threshold,
                    self.shaping.attack_ms,
                    self.shaping.release_ms,
                    self.shaping.floor,
                ));
            }
        }
    }

    fn process_chunk(
        &mut self,
        audio: &[f32],
        live: &LiveParams,
        prepared: &mut Vec<f32>,
    ) -> Result<ChunkStats> {
        let started = Instant::now();
        self.update_live_denoiser(live);
        self.input_scratch.clear();
        self.input_scratch.extend(
            audio
                .iter()
                .map(|sample| (*sample * live.input_gain.max(0.0)).clamp(-1.0, 1.0)),
        );
        match &mut self.denoiser {
            PassthroughDenoiser::Off => {}
            PassthroughDenoiser::Gate(gate) => gate.process_in_place(&mut self.input_scratch),
            #[cfg(feature = "rnnoise")]
            PassthroughDenoiser::Rnnoise(denoiser) => {
                denoiser.process_in_place(&mut self.input_scratch)?
            }
            #[cfg(feature = "gtcrn")]
            PassthroughDenoiser::Gtcrn(denoiser) => {
                denoiser.process_in_place(&mut self.input_scratch)?
            }
        }
        let input_rms = dsp::rms(&self.input_scratch);
        prepared.clear();
        if self.adaptive_enabled {
            if self.adaptive_resampler.is_none() {
                self.adaptive_resampler = Some(dsp::AdaptiveOutputResampler::new(
                    self.input_rate as usize,
                    self.output_rate as usize,
                    audio.len(),
                )?);
            }
            let resampler = self.adaptive_resampler.as_mut().expect("initialized above");
            resampler.set_correction_ppm(self.correction_ppm)?;
            resampler.process_into(&self.input_scratch, prepared)?;
        } else {
            self.resampler.process_into(&self.input_scratch, prepared)?;
        }
        let output_gain = live.output_gain.max(0.0);
        // Resampling can overshoot even with bounded input. Unity output gain
        // must use the same clipping policy as every other gain setting.
        let output_rms = dsp::apply_gain_and_rms(prepared, output_gain);
        Ok(ChunkStats {
            silent: false,
            inference_time: Duration::ZERO,
            embedder_time: Duration::ZERO,
            pitch_time: Duration::ZERO,
            rvc_time: Duration::ZERO,
            smoothing_time: Duration::ZERO,
            processing_time: started.elapsed(),
            content_delay_samples: None,
            input_rms,
            output_rms,
            model_output_samples: prepared.len(),
        })
    }
}

// Stateful processing remains on the inference worker. Passthrough-only
// sessions preserve the model-free diagnostic path; switchable sessions retain
// loaded RVC sessions but stop invoking them while passthrough is active.
#[allow(clippy::large_enum_variant)]
enum RuntimeModel {
    PassthroughOnly(PassthroughProcessor),
    Switchable {
        passthrough: PassthroughProcessor,
        rvc: ChunkConverter<RvcPipeline>,
        passthrough_active: bool,
    },
}

impl RuntimeModel {
    fn reset(&mut self, live: &LiveParams) -> Result<()> {
        match self {
            Self::PassthroughOnly(passthrough) => {
                passthrough.correction_ppm = 0.0;
                passthrough.reset(live)?;
            }
            Self::Switchable {
                passthrough, rvc, ..
            } => {
                passthrough.correction_ppm = 0.0;
                passthrough.reset(live)?;
                rvc.model_mut().reset_streaming_state()?;
                rvc.reset_streaming_state();
                rvc.set_output_clock_correction(0.0)?;
            }
        }
        Ok(())
    }

    fn output_resample_delay_samples(&self, passthrough_requested: bool) -> Option<usize> {
        match self {
            Self::PassthroughOnly(passthrough) => passthrough
                .adaptive_resampler
                .as_ref()
                .map(dsp::AdaptiveOutputResampler::delay_samples),
            Self::Switchable {
                passthrough, rvc, ..
            } => {
                if passthrough_requested {
                    passthrough
                        .adaptive_resampler
                        .as_ref()
                        .map(dsp::AdaptiveOutputResampler::delay_samples)
                } else {
                    rvc.output_resample_delay_samples()
                }
            }
        }
    }
    fn set_clock_correction(&mut self, ppm: f64, passthrough_requested: bool) -> Result<()> {
        match self {
            Self::PassthroughOnly(passthrough) => passthrough.correction_ppm = ppm,
            Self::Switchable {
                passthrough, rvc, ..
            } => {
                if passthrough_requested {
                    passthrough.correction_ppm = ppm;
                } else {
                    rvc.set_output_clock_correction(ppm)?;
                }
            }
        }
        Ok(())
    }

    fn process_chunk(
        &mut self,
        audio: &[f32],
        sample_rate: u32,
        live: &LiveParams,
        passthrough_requested: bool,
        prepared: &mut Vec<f32>,
    ) -> Result<ChunkStats> {
        match self {
            Self::PassthroughOnly(passthrough) => passthrough.process_chunk(audio, live, prepared),
            Self::Switchable {
                passthrough,
                rvc,
                passthrough_active,
            } => {
                if passthrough_requested {
                    if !*passthrough_active {
                        passthrough.reset(live)?;
                        *passthrough_active = true;
                    }
                    return passthrough.process_chunk(audio, live, prepared);
                }
                if *passthrough_active {
                    // RVC was intentionally idle, so neither its rolling model
                    // context nor its output smoother may be joined to new input.
                    rvc.model_mut().reset_streaming_state()?;
                    rvc.reset_streaming_state();
                    *passthrough_active = false;
                }
                rvc.model_mut().apply_live(live);
                // Write the converted chunk straight into the worker-owned
                // `prepared` buffer (reused across chunks) instead of moving a
                // freshly allocated Vec out of the converter.
                rvc.process_chunk(audio, sample_rate, prepared)
            }
        }
    }
}

/// Minimal worker-wakeup channel: the audio input callback calls [`wake`] after
/// queuing samples so the inference worker can `park`/`unpark` instead of
/// polling on a fixed sleep. `OnceLock` defers capturing the worker `Thread`
/// until the worker spawns and registers itself, preserving the
/// build-streams-then-spawn-then-play startup order (a stream-build failure must
/// not have started the worker). A fresh `WorkerWake` is created per session, so
/// the one-shot registration is never reused across worker restarts.
///
/// [`wake`]: WorkerWake::wake
#[derive(Default)]
struct WorkerWake {
    thread: OnceLock<Thread>,
}

impl WorkerWake {
    /// Called once by the worker on spawn. First registration wins; the worker
    /// is the only registrant.
    fn register_current(&self) {
        let _ = self.thread.set(thread::current());
    }

    /// Unpark the worker if it has registered. Wait-free: `unpark` only stores a
    /// token (or performs one OS wakeup when the worker is actually parked), so
    /// it is safe to call from the realtime audio callback.
    fn wake(&self) {
        if let Some(thread) = self.thread.get() {
            thread.unpark();
        }
    }
}

/// Pull from the input ring into `input_acc` until it holds one inference chunk
/// or the ring is drained, returning whether a full chunk is ready.
///
/// Kept free of model/telemetry/IO so the accumulation logic is unit testable
/// and the frame-grid/alignment-sensitive work stays in the worker. Only the
/// chunk-sized deficit is read, so a callback block larger than `input_chunk`
/// leaves its remainder in the ring for the next chunk, and sub-chunk blocks
/// coalesce across calls.
fn accumulate_input_chunk(
    consumer: &mut rtrb::Consumer<f32>,
    input_acc: &mut Vec<f32>,
    input_chunk: usize,
) -> bool {
    let available = consumer
        .slots()
        .min(input_chunk.saturating_sub(input_acc.len()));
    if available > 0 {
        let old = input_acc.len();
        input_acc.resize(old + available, 0.0);
        if consumer.pop_entire_slice(&mut input_acc[old..]).is_err() {
            input_acc.truncate(old);
        }
    }
    input_acc.len() >= input_chunk
}

struct RealtimeSession {
    config: RealtimeConfig,
    telemetry: Arc<Telemetry>,
    running: Arc<AtomicBool>,
    // The error that stopped the inference worker, if any. The worker writes it
    // before clearing `running`; the controller surfaces it in the engine status
    // instead of the bare "Realtime worker stopped" message.
    last_error: Arc<Mutex<Option<String>>>,
    wake: Arc<WorkerWake>,
    worker: Option<JoinHandle<RuntimeModel>>,
    input_stream: Option<AudioStream>,
    output_stream: Option<AudioStream>,
    status: EngineStatusSnapshot,
    debug_input_wav: Option<PathBuf>,
    debug_output_wav: Option<PathBuf>,
    debug_input: Arc<Mutex<Vec<f32>>>,
    debug_output: Arc<Mutex<Vec<f32>>>,
    input_rate: u32,
    output_rate: u32,
}

impl RealtimeSession {
    fn start(
        config: RealtimeConfig,
        telemetry: Arc<Telemetry>,
        live: Arc<AtomicLiveParams>,
        passthrough_live: Arc<AtomicBool>,
        status: &Arc<Mutex<EngineStatusSnapshot>>,
    ) -> Result<Self> {
        // Process-wide GPU scheduling priority (all backends). Applied here on
        // the controller thread, off the audio callback, and re-applied on every
        // reconfigure so a changed setting takes effect on the next session.
        set_process_gpu_priority(config.gpu_priority);
        // Disable CPU power throttling (EcoQoS) under High so inference stays on
        // performance cores at full clock even when the window loses focus,
        // removing the large foreground/background timing gap. Covers every
        // thread (ORT intra-op pool, TensorRT CUDA orchestration, worker), which
        // a per-thread override on the worker alone would not.
        set_process_power_throttling(config.gpu_priority == GpuPriority::High);
        set_status(status, EngineState::Starting, "Opening audio devices");
        let audio = RealtimeAudio::open(
            config.input_host,
            config.output_host,
            config.wasapi_input_exclusive,
            config.wasapi_output_exclusive,
            config.input_device.as_deref(),
            config.output_device.as_deref(),
            config.wasapi_buffer_ms,
        )?;
        Self::start_opened(
            config,
            audio,
            telemetry,
            live,
            passthrough_live,
            status,
            &mut None,
            None,
        )
    }

    // Keep the applied config, opened endpoints and transferable model explicit:
    // a restart must not accidentally read the GUI's unrelated staged settings.
    #[allow(clippy::too_many_arguments)]
    fn start_opened(
        mut config: RealtimeConfig,
        audio: RealtimeAudio,
        telemetry: Arc<Telemetry>,
        live: Arc<AtomicLiveParams>,
        passthrough_live: Arc<AtomicBool>,
        status: &Arc<Mutex<EngineStatusSnapshot>>,
        retained: &mut Option<RetainedModel>,
        ticket: Option<(&ReconfigureMailbox, u64)>,
    ) -> Result<Self> {
        let applied_runtime = AppliedRuntimeConfig::from_config(&config);
        let input_rate = audio.input_sample_rate();
        let output_rate = audio.output_sample_rate();
        let (input_chunk, output_chunk) = config.chunk_samples(input_rate, output_rate)?;
        let debug_input = Arc::new(Mutex::new(Vec::new()));
        let debug_output = Arc::new(Mutex::new(Vec::new()));
        let passthrough_live_switchable = config.has_complete_model_set();
        let output_capacity = output_chunk * OUTPUT_QUEUE_CHUNKS;
        let running = Arc::new(AtomicBool::new(true));
        let wake = Arc::new(WorkerWake::default());
        // Build the device streams before spawning the inference worker: a
        // stream failure then returns without ever starting (and stopping) the
        // worker and its model/CUDA context. The streams stay paused until
        // play(), so the worker can attach afterwards.
        let (input_stream, output_stream, mut input_consumer, mut output_producer) = build_streams(
            &audio,
            input_chunk * INPUT_QUEUE_CHUNKS,
            output_capacity,
            &running,
            &wake,
            &telemetry,
        )?;
        let clock_ppm = retained
            .as_ref()
            .filter(|old| old.matches(input_rate, output_rate, input_chunk))
            .map_or(0.0, |old| old.clock_ppm);
        let mut model = reconfigure::reuse_or_load(
            retained,
            input_rate,
            output_rate,
            input_chunk,
            &live.load(),
            || {
                Self::load_model(
                    &config,
                    input_rate,
                    output_rate,
                    input_chunk,
                    output_chunk,
                    &live,
                    status,
                )
            },
        )?;
        model.set_clock_correction(clock_ppm, passthrough_live.load(Ordering::Relaxed))?;
        let last_error = Arc::new(Mutex::new(None));
        let worker_last_error = Arc::clone(&last_error);
        let worker_running = Arc::clone(&running);
        let worker_wake = Arc::clone(&wake);
        let worker_telemetry = Arc::clone(&telemetry);
        let worker_debug_input = Arc::clone(&debug_input);
        let worker_debug_output = Arc::clone(&debug_output);
        let capture_input = config.debug_input_wav.is_some();
        let capture_output = config.debug_output_wav.is_some();
        let mut worker = Some(
            thread::Builder::new()
                .name("vc-app-inference".to_string())
                .spawn(move || {
                    // Register before the first park so the input callback's
                    // wake() can reach this thread. A wake() that races ahead of
                    // registration is recovered by the self-wake below plus the
                    // park timeout; the ring is the source of truth either way.
                    worker_wake.register_current();
                    worker_wake.wake();
                    if let Err(err) = set_current_thread_priority(ThreadPriority::Max) {
                        tracing::warn!("failed to set inference worker thread priority: {err}");
                    }
                    let mut model = model;
                    let mut input_acc = Vec::<f32>::with_capacity(input_chunk * 2);
                    let mut prepared = Vec::<f32>::with_capacity(output_chunk * 2);
                    let mut clock = crate::clock_drift::ClockDriftController::new(output_rate);
                    clock.seed(clock_ppm);
                    let hop_seconds = input_chunk as f64 / input_rate as f64;
                    let mut previous_faults = (0, 0, 0);
                    let mut previous_route = None;
                    let mut previous_overload = false;
                    let mut primed = false;
                    while worker_running.load(Ordering::SeqCst) {
                        if !accumulate_input_chunk(&mut input_consumer, &mut input_acc, input_chunk)
                        {
                            // Re-check the stop flag before parking so a stop
                            // requested between the loop head and here exits
                            // without waiting for the timeout or a final wake().
                            if !worker_running.load(Ordering::SeqCst) {
                                break;
                            }
                            // Wait for the input callback's wake() (sent after it
                            // queues samples) or the safety timeout. Replaces the
                            // fixed 2 ms poll: no wasted tail latency when input
                            // arrives, no idle spin when the input stream stops.
                            thread::park_timeout(Duration::from_millis(100));
                            continue;
                        }
                        if capture_input {
                            if let Ok(mut samples) = worker_debug_input.lock() {
                                samples.extend_from_slice(&input_acc[..input_chunk]);
                            }
                        }
                        let process_start = Instant::now();
                        let live_params = live.load();
                        let passthrough_requested = passthrough_live.load(Ordering::Relaxed);
                        let faults = (
                            worker_telemetry.input_overruns.load(Ordering::Relaxed),
                            worker_telemetry.output_underruns.load(Ordering::Relaxed),
                            worker_telemetry
                                .output_dropped_samples
                                .load(Ordering::Relaxed),
                        );
                        if previous_route != Some(passthrough_requested) {
                            clock.rebase();
                            previous_route = Some(passthrough_requested);
                        }
                        let ppm = clock.update(
                            output_capacity - output_producer.slots(),
                            hop_seconds,
                            primed
                                && faults == previous_faults
                                && !previous_overload
                                && input_consumer.slots() < input_chunk,
                        );
                        previous_faults = faults;
                        // Meter on the worker, using the same gain snapshot as
                        // conversion. Never clip the input measurement: the GUI
                        // must still warn when denoising hides an overloaded mic.
                        let input_peak = sample_peak(&input_acc[..input_chunk])
                            * live_params.input_gain.max(0.0);
                        let stats = model
                            .set_clock_correction(ppm, passthrough_requested)
                            .and_then(|()| {
                                model.process_chunk(
                                    &input_acc[..input_chunk],
                                    input_rate,
                                    &live_params,
                                    passthrough_requested,
                                    &mut prepared,
                                )
                            });
                        let processing_time = process_start.elapsed();
                        previous_overload = processing_time.as_secs_f64() >= hop_seconds;
                        input_acc.clear();
                        let stats = match stats {
                            Ok(stats) => stats,
                            Err(err) => {
                                // Surface the real cause: a backend that cannot run
                                // the model (e.g. DirectML rejecting a ConvTranspose
                                // node) otherwise only showed "Realtime worker
                                // stopped". Log it and stash it for the status.
                                tracing::error!("realtime inference worker stopped: {err:#}");
                                if let Ok(mut slot) = worker_last_error.lock() {
                                    *slot = Some(format!("{err:#}"));
                                }
                                worker_running.store(false, Ordering::SeqCst);
                                break;
                            }
                        };
                        worker_telemetry.chunks.fetch_add(1, Ordering::Relaxed);
                        worker_telemetry.output_resample_delay_encoded.store(
                            model
                                .output_resample_delay_samples(passthrough_requested)
                                .map_or(0, |samples| samples as u64 + 1),
                            Ordering::Relaxed,
                        );
                        worker_telemetry
                            .inference_us
                            .store(stats.inference_time.as_micros() as u64, Ordering::Relaxed);
                        worker_telemetry
                            .processing_us
                            .store(processing_time.as_micros() as u64, Ordering::Relaxed);
                        worker_telemetry.content_delay_encoded.store(
                            stats
                                .content_delay_samples
                                .map_or(0, |samples| (samples as u64).saturating_add(1)),
                            Ordering::Relaxed,
                        );
                        worker_telemetry
                            .input_rms_bits
                            .store(stats.input_rms.to_bits(), Ordering::Relaxed);
                        worker_telemetry
                            .output_rms_bits
                            .store(stats.output_rms.to_bits(), Ordering::Relaxed);
                        worker_telemetry
                            .input_peak_bits
                            .store(input_peak.to_bits(), Ordering::Relaxed);
                        worker_telemetry
                            .output_peak_bits
                            .store(sample_peak(&prepared).to_bits(), Ordering::Relaxed);
                        if capture_output {
                            if let Ok(mut samples) = worker_debug_output.lock() {
                                samples.extend_from_slice(&prepared);
                            }
                        }
                        if !primed {
                            let reserve = crate::clock_drift::startup_reserve(
                                output_rate,
                                worker_telemetry
                                    .output_callback_frames
                                    .load(Ordering::Relaxed)
                                    as usize,
                                output_chunk,
                            );
                            for _ in 0..reserve {
                                let _ = output_producer.push(0.0);
                            }
                            worker_telemetry
                                .output_reserve_samples
                                .store(reserve as u64, Ordering::Relaxed);
                            primed = true;
                        }
                        // Input silence can precede voiced output tails.
                        // Moreover, omitting even truly quiet hops would fool
                        // the clock servo. Queue the entire output timeline.
                        queue_output(&mut output_producer, &prepared, &worker_telemetry);
                        worker_telemetry.output_ready.store(true, Ordering::Release);
                        worker_telemetry
                            .output_clock_ppm_bits
                            .store((ppm as f32).to_bits(), Ordering::Relaxed);
                        worker_telemetry
                            .output_clock_target_samples
                            .store(clock.target_samples() as u64, Ordering::Relaxed);
                        worker_telemetry.output_buffer_samples.store(
                            (output_capacity - output_producer.slots()) as u64,
                            Ordering::Relaxed,
                        );
                    }
                    model
                })?,
        );

        if ticket.is_some_and(|(mailbox, revision)| !mailbox.is_current(revision)) {
            drop(input_stream);
            drop(output_stream);
            *retained =
                stop_startup_worker(&running, &wake, &mut worker).map(|model| RetainedModel {
                    model,
                    input_rate,
                    output_rate,
                    input_chunk,
                    clock_ppm,
                });
            bail!("Input change was superseded");
        }
        #[cfg(test)]
        let fail_play = FAIL_NEXT_PLAY.with(|fail| fail.replace(false));
        #[cfg(not(test))]
        let fail_play = false;
        let play_result = if fail_play {
            Err(anyhow!("injected stream playback failure"))
        } else {
            output_stream.play().and_then(|_| input_stream.play())
        };
        if let Err(err) = play_result {
            drop(input_stream);
            drop(output_stream);
            *retained =
                stop_startup_worker(&running, &wake, &mut worker).map(|model| RetainedModel {
                    model,
                    input_rate,
                    output_rate,
                    input_chunk,
                    clock_ppm,
                });
            return Err(err);
        }

        config.input_device = Some(audio.input_name().to_string());
        config.output_device = Some(audio.output_name().to_string());
        Ok(Self {
            config: config.clone(),
            telemetry,
            running,
            last_error,
            wake,
            worker: worker.take(),
            input_stream: Some(input_stream),
            output_stream: Some(output_stream),
            status: EngineStatusSnapshot {
                session_revision: 0,
                reconfiguration_revision: 0,
                reconfiguration_error: None,
                input_recoverable: true,
                applied_runtime: Some(applied_runtime),
                state: EngineState::Running,
                message: format!(
                    "Running (in: {} / out: {})",
                    audio.input_host_label(),
                    audio.output_host_label()
                ),
                detail: None,
                input_device: audio.input_name().to_string(),
                output_device: audio.output_name().to_string(),
                input_sample_rate: input_rate,
                output_sample_rate: output_rate,
                input_format: audio.input_format(),
                output_format: audio.output_format(),
                passthrough_live_switchable,
            },
            debug_input_wav: config.debug_input_wav,
            debug_output_wav: config.debug_output_wav,
            debug_input,
            debug_output,
            input_rate,
            output_rate,
        })
    }

    fn load_model(
        config: &RealtimeConfig,
        input_rate: u32,
        output_rate: u32,
        input_chunk: usize,
        output_chunk: usize,
        live: &AtomicLiveParams,
        status: &Arc<Mutex<EngineStatusSnapshot>>,
    ) -> Result<RuntimeModel> {
        #[cfg(test)]
        MODEL_LOADS.with(|count| count.set(count.get() + 1));
        let current_live = live.load();
        #[cfg(feature = "gtcrn")]
        let gtcrn_backend = vc_core::denoise::GtcrnBackend::for_provider(
            config.provider,
            config.gpu_priority,
            config.gpu_device_id,
        );
        let mut passthrough_processor = PassthroughProcessor::new(
            config.denoiser_mode,
            config.noise_gate_shaping,
            input_rate,
            output_rate,
            config.gtcrn_model_dir.clone(),
            #[cfg(feature = "gtcrn")]
            gtcrn_backend,
            &current_live,
        )?;
        passthrough_processor.enable_adaptive_output();
        let model = if config.has_complete_model_set() {
            let report_progress = |progress| {
                set_status(
                    status,
                    EngineState::Starting,
                    load_progress_message(progress),
                );
            };
            let pipeline_config = config.pipeline_config(
                input_rate,
                input_chunk,
                &current_live,
                Some(&report_progress),
            );
            let pipeline = match config.denoiser_mode {
                DenoiserMode::Off | DenoiserMode::NoiseGate => RvcPipeline::load(pipeline_config)?,
                DenoiserMode::Rnnoise => {
                    #[cfg(feature = "rnnoise")]
                    {
                        RvcPipeline::load_with_rnnoise(pipeline_config)?
                    }
                    #[cfg(not(feature = "rnnoise"))]
                    {
                        bail!("RNNoise support is not enabled in this build")
                    }
                }
                DenoiserMode::Gtcrn => {
                    #[cfg(feature = "gtcrn")]
                    {
                        let model_dir = config.gtcrn_model_dir.as_deref().ok_or_else(|| {
                            anyhow!("GTCRN denoiser requires a model directory (gtcrn_model_dir)")
                        })?;
                        RvcPipeline::load_with_gtcrn(
                            pipeline_config,
                            vc_core::denoise::GtcrnConfig {
                                model_dir,
                                backend: gtcrn_backend,
                            },
                        )?
                    }
                    #[cfg(not(feature = "gtcrn"))]
                    {
                        bail!("GTCRN support is not enabled in this build")
                    }
                }
            };
            RuntimeModel::Switchable {
                passthrough: passthrough_processor,
                rvc: ChunkConverter::new_adaptive(
                    pipeline,
                    ChunkOutputConfig {
                        kind: config.smoother.kind(),
                        output_sample_rate: output_rate,
                        output_chunk_samples: output_chunk,
                        crossfade_ms: config.crossfade_ms,
                        sola_search_ms: config.sola_search_ms,
                        tail_discard_ms: config.rvc_output_tail_discard_ms,
                    },
                ),
                passthrough_active: config.passthrough,
            }
        } else {
            RuntimeModel::PassthroughOnly(passthrough_processor)
        };
        Ok(model)
    }

    // Join before handing inference sessions to another worker. New rings and
    // clock servo discard device-timeline state without touching callbacks.
    fn suspend(&mut self) -> Option<RetainedModel> {
        self.running.store(false, Ordering::SeqCst);
        self.wake.wake();
        drop(self.input_stream.take());
        drop(self.output_stream.take());
        self.worker.take()?.join().ok().map(|model| RetainedModel {
            model,
            input_rate: self.input_rate,
            output_rate: self.output_rate,
            input_chunk: self
                .config
                .chunk_samples(self.input_rate, self.output_rate)
                .expect("active timing")
                .0,
            clock_ppm: f64::from(f32::from_bits(
                self.telemetry.output_clock_ppm_bits.load(Ordering::Relaxed),
            )),
        })
    }

    fn status(&self) -> EngineStatusSnapshot {
        self.status.clone()
    }

    /// The error that stopped the worker, if it stopped because of one.
    fn last_error(&self) -> Option<String> {
        self.last_error.lock().ok().and_then(|slot| slot.clone())
    }
}

impl Drop for RealtimeSession {
    fn drop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        // Wake a parked worker so it observes the cleared running flag and exits
        // even when the input stream has already stopped delivering wake()s.
        self.wake.wake();
        drop(self.input_stream.take());
        drop(self.output_stream.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        if let Some(path) = &self.debug_input_wav {
            if let Ok(samples) = self.debug_input.lock() {
                let _ = write_wav_mono(path, &samples, self.input_rate);
            }
        }
        if let Some(path) = &self.debug_output_wav {
            if let Ok(samples) = self.debug_output.lock() {
                let _ = write_wav_mono(path, &samples, self.output_rate);
            }
        }
    }
}

fn queue_output(producer: &mut rtrb::Producer<f32>, prepared: &[f32], telemetry: &Telemetry) {
    let (_, remainder) = producer.push_partial_slice(prepared);
    telemetry
        .output_dropped_samples
        .fetch_add(remainder.len() as u64, Ordering::Relaxed);
}

/// Streams plus the worker-side ring-buffer ends created in the same attempt.
type StreamEndpoints = (
    AudioStream,
    AudioStream,
    rtrb::Consumer<f32>,
    rtrb::Producer<f32>,
);

fn build_streams(
    audio: &RealtimeAudio,
    input_capacity: usize,
    output_capacity: usize,
    running: &Arc<AtomicBool>,
    wake: &Arc<WorkerWake>,
    telemetry: &Arc<Telemetry>,
) -> Result<StreamEndpoints> {
    let (mut input_producer, input_consumer) = RingBuffer::<f32>::new(input_capacity);
    let (output_producer, mut output_consumer) = RingBuffer::<f32>::new(output_capacity);
    let input_running = Arc::clone(running);
    let input_wake = Arc::clone(wake);
    let input_telemetry = Arc::clone(telemetry);
    let input_stream = audio.build_input_stream(move |samples| {
        if !input_running.load(Ordering::Relaxed) {
            return;
        }
        let (pushed, remainder) = input_producer.push_partial_slice(samples);
        if !pushed.is_empty() {
            // Notify the worker that input is queued instead of letting it find
            // the data on a fixed poll. Only the input callback wakes the worker;
            // the output callback (consuming the output ring) is not a reason to
            // run inference.
            input_wake.wake();
        }
        if !remainder.is_empty() {
            input_telemetry
                .input_overruns
                .fetch_add(1, Ordering::Relaxed);
        }
    })?;
    let output_running = Arc::clone(running);
    let output_telemetry = Arc::clone(telemetry);
    let output_stream = audio.build_output_stream(move |out| {
        output_telemetry
            .output_callback_frames
            .fetch_max(out.len() as u64, Ordering::Relaxed);
        if !output_running.load(Ordering::Relaxed) {
            out.fill(0.0);
            return;
        }
        if !output_telemetry.output_ready.load(Ordering::Acquire) {
            out.fill(0.0);
            return;
        }
        let (_, remainder) = output_consumer.pop_partial_slice(out);
        if !remainder.is_empty() {
            remainder.fill(0.0);
            output_telemetry
                .output_underruns
                .fetch_add(1, Ordering::Relaxed);
        }
        output_telemetry
            .output_buffer_samples
            .store(output_consumer.cached_slots() as u64, Ordering::Relaxed);
    })?;
    Ok((input_stream, output_stream, input_consumer, output_producer))
}

fn stop_startup_worker<T>(
    running: &AtomicBool,
    wake: &WorkerWake,
    worker: &mut Option<JoinHandle<T>>,
) -> Option<T> {
    // Stream playback can still fail after the inference worker starts. Always
    // stop and join it before returning so failed Apply attempts cannot leave a
    // model/CUDA context alive behind the next session. Wake it first: with no
    // playing input stream it may already be parked waiting for input.
    running.store(false, Ordering::SeqCst);
    wake.wake();
    worker.take().and_then(|worker| worker.join().ok())
}

/// Write mono `f32` samples to a 16-bit PCM WAV file. Shared by the realtime
/// debug capture here and the CLI's WAV-conversion output so both produce an
/// identical file format.
pub fn write_wav_mono(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let mut writer = hound::WavWriter::create(
        path,
        hound::WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for sample in dsp::f32_to_i16(samples) {
        writer.write_sample(sample)?;
    }
    writer.finalize()?;
    Ok(())
}

// Allocation-free scan of worker-owned buffers; audio samples are unchanged.
fn sample_peak(samples: &[f32]) -> f32 {
    samples
        .iter()
        .fold(0.0_f32, |peak, sample| peak.max(sample.abs()))
}

#[cfg(test)]
mod tests {
    #[test]
    fn peak_meter_detects_short_overloads_and_resets() {
        let mut samples = [0.0; 100];
        samples[42] = -1.2;
        assert!(dsp::rms(&samples) < 0.2);
        assert_eq!(sample_peak(&samples), 1.2);
        assert_eq!(sample_peak(&[]), 0.0);
        let telemetry = Telemetry::default();
        telemetry
            .input_peak_bits
            .store(sample_peak(&samples).to_bits(), Ordering::Relaxed);
        telemetry
            .output_peak_bits
            .store(0.75_f32.to_bits(), Ordering::Relaxed);
        assert_eq!(telemetry.snapshot().input_peak, 1.2);
        assert_eq!(telemetry.snapshot().output_peak, 0.75);
        telemetry.reset();
        assert_eq!(telemetry.snapshot().input_peak, 0.0);
        assert_eq!(telemetry.snapshot().output_peak, 0.0);
    }
    #[test]
    fn telemetry_distinguishes_unknown_and_zero_content_delay_and_resets() {
        let telemetry = super::Telemetry::default();
        assert_eq!(telemetry.snapshot().content_delay_samples, None);
        telemetry
            .content_delay_encoded
            .store(1, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(telemetry.snapshot().content_delay_samples, Some(0));
        telemetry
            .content_delay_encoded
            .store(5377, std::sync::atomic::Ordering::Relaxed);
        telemetry
            .processing_us
            .store(12345, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(telemetry.snapshot().content_delay_samples, Some(5376));
        assert_eq!(telemetry.snapshot().processing_us, 12345);
        telemetry.reset();
        assert_eq!(telemetry.snapshot().content_delay_samples, None);
        assert_eq!(telemetry.snapshot().processing_us, 0);
    }

    use super::*;

    #[test]
    fn live_params_round_trip_through_atomics() {
        let params = LiveParams {
            pitch_shift: -3.5,
            speaker_id: 7,
            input_gain: 0.5,
            output_gain: 2.0,
            noise_gate_enabled: true,
            noise_gate_threshold: 0.025,
        };
        let atomic = AtomicLiveParams::new(params);
        let out = atomic.load();
        assert_eq!(out.pitch_shift, params.pitch_shift);
        assert_eq!(out.speaker_id, params.speaker_id);
        assert_eq!(out.input_gain, params.input_gain);
        assert_eq!(out.output_gain, params.output_gain);
        assert_eq!(out.noise_gate_enabled, params.noise_gate_enabled);
        assert_eq!(out.noise_gate_threshold, params.noise_gate_threshold);
    }

    #[test]
    fn gui_live_controls_cannot_overwrite_an_unobserved_gate_success() {
        let live = AtomicLiveParams::new(LiveParams::default());
        // Control has accepted Off -> Gate, but GUI still has its old Off state.
        live.noise_gate_enabled.store(true, Ordering::Relaxed);
        live.store_controls(LiveParams {
            input_gain: 2.0,
            pitch_shift: 3.0,
            noise_gate_enabled: false,
            ..Default::default()
        });
        let current = live.load();
        assert!(current.noise_gate_enabled);
        assert_eq!(current.input_gain, 2.0);
        assert_eq!(current.pitch_shift, 3.0);
        // The full-snapshot API remains compatible for non-GUI callers.
        live.store(LiveParams::default());
        assert!(!live.load().noise_gate_enabled);
    }

    #[test]
    fn validation_requires_models_unless_passthrough() {
        assert!(RealtimeConfig::default().validate().is_err());
        assert!(RealtimeConfig {
            passthrough: true,
            ..Default::default()
        }
        .validate()
        .is_ok());
    }

    #[test]
    fn validation_allows_missing_f0_model_when_voice_and_embedder_are_set() {
        let config = RealtimeConfig {
            model: Some(PathBuf::from("non-f0.onnx")),
            embedder: Some(PathBuf::from("embedder.onnx")),
            f0_model: None,
            ..Default::default()
        };
        assert!(config.validate().is_ok());
        assert!(config.has_complete_model_set());
    }

    #[test]
    fn rvc_chunk_timing_is_validated_for_live_switching_and_device_rates() {
        let mut config = RealtimeConfig {
            model: Some(PathBuf::from("rvc.onnx")),
            embedder: Some(PathBuf::from("embedder.onnx")),
            f0_model: Some(PathBuf::from("f0.onnx")),
            passthrough: true,
            chunk_ms: 25,
            ..Default::default()
        };
        assert!(config
            .validate()
            .unwrap_err()
            .to_string()
            .contains("multiple of 10"));
        config.chunk_ms = 30;
        config.validate().unwrap();
        assert_eq!(config.chunk_samples(44_100, 48_000).unwrap(), (1323, 1440));
        assert!(config.chunk_samples(22_050, 48_000).is_err());
        assert!(config.chunk_samples(48_000, 22_050).is_err());
        config.chunk_ms = 20;
        assert_eq!(config.chunk_samples(22_050, 48_000).unwrap(), (441, 960));
    }

    #[test]
    fn model_free_passthrough_keeps_arbitrary_chunk_duration() {
        let config = RealtimeConfig {
            passthrough: true,
            chunk_ms: 25,
            ..Default::default()
        };
        config.validate().unwrap();
        assert_eq!(config.chunk_samples(16_000, 48_000).unwrap(), (400, 1200));
    }

    #[test]
    fn validation_rejects_out_of_range_conversion_timing() {
        assert!(RealtimeConfig {
            passthrough: true,
            chunk_ms: 0,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(RealtimeConfig {
            passthrough: true,
            chunk_ms: CONVERSION_TIMING_LIMITS.min_chunk_ms - 1,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(RealtimeConfig {
            passthrough: true,
            chunk_ms: CONVERSION_TIMING_LIMITS.max_chunk_ms + 1,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(RealtimeConfig {
            passthrough: true,
            extra_convert_ms: CONVERSION_TIMING_LIMITS.min_extra_convert_ms - 1,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(RealtimeConfig {
            passthrough: true,
            extra_convert_ms: CONVERSION_TIMING_LIMITS.max_extra_convert_ms + 1,
            ..Default::default()
        }
        .validate()
        .is_err());
    }

    #[test]
    fn complete_model_set_controls_live_passthrough_capability() {
        let model = PathBuf::from("model.onnx");
        let complete = RealtimeConfig {
            model: Some(model.clone()),
            embedder: Some(model.clone()),
            f0_model: Some(model),
            ..Default::default()
        };
        assert!(complete.has_complete_model_set());
        assert!(!RealtimeConfig {
            passthrough: true,
            model: Some(PathBuf::from("model.onnx")),
            ..Default::default()
        }
        .has_complete_model_set());
    }

    #[test]
    fn passthrough_processor_applies_input_and_output_gain() {
        let live = LiveParams {
            input_gain: 2.0,
            output_gain: 2.0,
            ..Default::default()
        };
        let mut processor = PassthroughProcessor::new(
            DenoiserMode::Off,
            NoiseGateShaping::default(),
            48_000,
            48_000,
            None,
            #[cfg(feature = "gtcrn")]
            vc_core::denoise::GtcrnBackend::OrtCpu,
            &live,
        )
        .unwrap();
        let mut prepared = Vec::new();

        let stats = processor
            .process_chunk(&[0.25; 480], &live, &mut prepared)
            .unwrap();

        assert!(prepared.iter().all(|sample| (*sample - 1.0).abs() < 1e-6));
        assert!((stats.input_rms - 0.5).abs() < 1e-6);
        assert!((stats.output_rms - 1.0).abs() < 1e-6);
    }

    #[test]
    fn passthrough_clips_resampling_overshoot_at_unity_gain() {
        for output_gain in [1.0, 0.99] {
            let live = LiveParams {
                output_gain,
                ..Default::default()
            };
            let mut processor = PassthroughProcessor::new(
                DenoiserMode::Off,
                NoiseGateShaping::default(),
                32_000,
                48_000,
                None,
                #[cfg(feature = "gtcrn")]
                vc_core::denoise::GtcrnBackend::OrtCpu,
                &live,
            )
            .unwrap();
            let audio: Vec<_> = (0..3200)
                .map(|i| if (i / 32) % 2 == 0 { 1.0 } else { -1.0 })
                .collect();
            let mut prepared = Vec::new();
            for _ in 0..3 {
                let stats = processor
                    .process_chunk(&audio, &live, &mut prepared)
                    .unwrap();
                assert!(prepared.iter().all(|v| v.abs() <= 1.0));
                assert_eq!(stats.output_rms, dsp::rms(&prepared));
            }
            assert!(prepared.iter().any(|v| v.abs() == 1.0));
        }
    }

    #[test]
    fn passthrough_processor_applies_live_noise_gate() {
        let live = LiveParams {
            noise_gate_enabled: true,
            noise_gate_threshold: 0.5,
            ..Default::default()
        };
        let mut processor = PassthroughProcessor::new(
            DenoiserMode::NoiseGate,
            NoiseGateShaping {
                attack_ms: 0.0,
                release_ms: 0.0,
                floor: 0.0,
            },
            48_000,
            48_000,
            None,
            #[cfg(feature = "gtcrn")]
            vc_core::denoise::GtcrnBackend::OrtCpu,
            &live,
        )
        .unwrap();
        let mut prepared = Vec::new();

        processor
            .process_chunk(&[0.01; 480], &live, &mut prepared)
            .unwrap();

        assert!(dsp::rms(&prepared) < 1e-6);
    }

    #[cfg(feature = "rnnoise")]
    #[test]
    fn passthrough_processor_runs_rnnoise_and_preserves_chunk_length() {
        let live = LiveParams::default();
        let mut processor = PassthroughProcessor::new(
            DenoiserMode::Rnnoise,
            NoiseGateShaping::default(),
            48_000,
            48_000,
            None,
            #[cfg(feature = "gtcrn")]
            vc_core::denoise::GtcrnBackend::OrtCpu,
            &live,
        )
        .unwrap();
        let mut prepared = Vec::new();

        processor
            .process_chunk(&[0.0; 960], &live, &mut prepared)
            .unwrap();

        assert_eq!(prepared.len(), 960);
        assert!(prepared.iter().all(|sample| sample.is_finite()));
    }

    #[test]
    fn quiet_and_weak_output_are_queued_and_only_overflow_is_counted() {
        let (mut tx, mut rx) = RingBuffer::new(16);
        let telemetry = Telemetry::default();
        tx.push_entire_slice(&[0.5; 8]).unwrap();
        let output = [0.0, 1e-12, 0.5, -0.0];
        queue_output(&mut tx, &output, &telemetry);
        assert_eq!(telemetry.snapshot().output_dropped_samples, 0);
        let mut result = [0.0; 12];
        rx.pop_entire_slice(&mut result).unwrap();
        assert_eq!(&result[8..], &output);
        queue_output(&mut tx, &[0.0; 20], &telemetry);
        assert_eq!(telemetry.snapshot().output_dropped_samples, 4);
    }

    #[test]
    fn worker_wake_token_persists_when_unpark_precedes_park() {
        // A wake() that lands before the worker parks must not be lost: the next
        // park returns immediately on the stored token.
        let wake = WorkerWake::default();
        wake.register_current();
        wake.wake();
        let start = std::time::Instant::now();
        thread::park_timeout(Duration::from_secs(5));
        assert!(start.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn accumulate_input_chunk_coalesces_subchunk_blocks() {
        let (mut producer, mut consumer) = RingBuffer::<f32>::new(16);
        let mut acc = Vec::new();
        let _ = producer.push_partial_slice(&[1.0, 2.0]);
        assert!(!accumulate_input_chunk(&mut consumer, &mut acc, 4));
        assert_eq!(acc, vec![1.0, 2.0]);
        let _ = producer.push_partial_slice(&[3.0, 4.0]);
        assert!(accumulate_input_chunk(&mut consumer, &mut acc, 4));
        assert_eq!(acc, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn accumulate_input_chunk_carries_oversized_block_remainder() {
        // A callback block larger than one chunk must not lose its tail: only the
        // chunk-sized deficit is read, the rest stays in the ring for next time.
        let (mut producer, mut consumer) = RingBuffer::<f32>::new(16);
        let mut acc = Vec::new();
        let _ = producer.push_partial_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert!(accumulate_input_chunk(&mut consumer, &mut acc, 4));
        assert_eq!(acc, vec![1.0, 2.0, 3.0, 4.0]);
        acc.clear();
        assert!(!accumulate_input_chunk(&mut consumer, &mut acc, 4));
        assert_eq!(acc, vec![5.0, 6.0]);
    }

    #[test]
    fn accumulate_input_chunk_processes_backlog_without_waiting() {
        // Two chunks queued at once must both complete on back-to-back calls so
        // the worker drains a backlog instead of parking between chunks.
        let (mut producer, mut consumer) = RingBuffer::<f32>::new(16);
        let mut acc = Vec::new();
        let _ = producer.push_partial_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        assert!(accumulate_input_chunk(&mut consumer, &mut acc, 4));
        acc.clear();
        assert!(accumulate_input_chunk(&mut consumer, &mut acc, 4));
        assert_eq!(acc, vec![5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn stop_wakes_a_parked_worker_within_bounded_time() {
        // With no input arriving, a stop request must still terminate the worker:
        // running=false + wake() releases the park.
        let running = Arc::new(AtomicBool::new(true));
        let wake = Arc::new(WorkerWake::default());
        let worker_running = Arc::clone(&running);
        let worker_wake = Arc::clone(&wake);
        let mut worker = Some(thread::spawn(move || {
            worker_wake.register_current();
            worker_wake.wake();
            while worker_running.load(Ordering::SeqCst) {
                // No ring here: emulate the "no full chunk" branch directly.
                if !worker_running.load(Ordering::SeqCst) {
                    break;
                }
                thread::park_timeout(Duration::from_secs(5));
            }
        }));
        let start = std::time::Instant::now();
        stop_startup_worker(&running, &wake, &mut worker);
        assert!(start.elapsed() < Duration::from_secs(4));
    }
}
