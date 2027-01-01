#[cfg(any(native_tensorrt, test))]
use std::ffi::CString;
use std::num::NonZeroUsize;
#[cfg(native_tensorrt)]
use std::os::raw::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
#[cfg(native_tensorrt)]
use std::process::Command;

use anyhow::Context;
use anyhow::{anyhow, bail, Result};
use tracing::info;

use super::feature::FeatureTensor;
use super::onnx_meta::RvcIoNames;
use super::tensorrt::{
    format_usize_shape, tensor_rt_cache_root, tensor_rt_model_cache_key, ModelRole,
    TensorRtInputShape, TensorRtSessionProfile,
};

#[cfg(native_tensorrt)]
mod ffi {
    use super::*;

    unsafe extern "C" {
        pub(super) fn vc_rs_trt_engine_create(
            engine_path: *const c_char,
            profile_shapes: *const c_char,
            output_name: *const c_char,
            high_priority: i32,
            gpu_device_id: i32,
            message: *mut c_char,
            message_len: usize,
        ) -> *mut c_void;
        pub(super) fn vc_rs_trt_engine_destroy(native: *mut c_void);
        pub(super) fn vc_rs_trt_engine_output_len(native: *const c_void) -> usize;
        pub(super) fn vc_rs_trt_contentvec_infer(
            native: *mut c_void,
            input_name: *const c_char,
            audio: *const f32,
            audio_len: usize,
            output: *mut f32,
            output_len: usize,
            message: *mut c_char,
            message_len: usize,
        ) -> c_int;
        pub(super) fn vc_rs_trt_rmvpe_infer(
            native: *mut c_void,
            waveform: *const f32,
            waveform_len: usize,
            threshold: f32,
            output: *mut f32,
            output_len: usize,
            message: *mut c_char,
            message_len: usize,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub(super) fn vc_rs_trt_rvc_infer(
            native: *mut c_void,
            feats_name: *const c_char,
            p_len_name: *const c_char,
            pitch_name: *const c_char,
            pitchf_name: *const c_char,
            sid_name: *const c_char,
            // Optional latent-noise input. `rnd_name`/`rnd` are null and `rnd_len`
            // is 0 for exports that sample their own noise; non-null binds the
            // caller-supplied N(0,1) tensor under the model's `rnd` input name.
            rnd_name: *const c_char,
            rnd: *const f32,
            rnd_len: usize,
            // Optional streaming NSF inputs. `nsf_name`/`nsf` are null and `nsf_len`
            // is 0 (and `phase_name`/`phase` null) for conventional exports; for a
            // streaming export they bind the per-sample source noise and the
            // per-harmonic window-start phase under the model's input names.
            nsf_name: *const c_char,
            nsf: *const f32,
            nsf_len: usize,
            phase_name: *const c_char,
            phase: *const f32,
            phase_len: usize,
            // Optional per-sample phase output copied back to the host
            // (`streaming_nsf_phase`). Null/0 to skip the copy.
            phase_out_name: *const c_char,
            phase_out: *mut f32,
            phase_out_len: usize,
            feats: *const f32,
            feats_len: usize,
            feature_len: usize,
            pitch: *const i64,
            pitch_len: usize,
            pitchf: *const f32,
            pitchf_len: usize,
            speaker_id: i64,
            output: *mut f32,
            output_len: usize,
            message: *mut c_char,
            message_len: usize,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub(super) fn vc_rs_trt_gtcrn_infer(
            native: *mut c_void,
            mix: *const f32,
            mix_len: usize,
            conv: *mut f32,
            conv_len: usize,
            tra: *mut f32,
            tra_len: usize,
            inter: *mut f32,
            inter_len: usize,
            enh: *mut f32,
            enh_len: usize,
            message: *mut c_char,
            message_len: usize,
        ) -> c_int;
    }
}

#[cfg_attr(not(native_tensorrt), allow(dead_code))]
pub(super) struct NativeContentVecEngine {
    #[cfg(native_tensorrt)]
    handle: std::ptr::NonNull<c_void>,
    input_name: String,
    input_len: NonZeroUsize,
    expected_channels: NonZeroUsize,
    output_len: NonZeroUsize,
}

pub(super) struct NativeRmvpeEngine {
    #[cfg(native_tensorrt)]
    handle: std::ptr::NonNull<c_void>,
    waveform_len: NonZeroUsize,
    output_len: NonZeroUsize,
}

#[cfg_attr(not(native_tensorrt), allow(dead_code))]
pub(crate) struct NativeGtcrnEngine {
    #[cfg(native_tensorrt)]
    handle: std::ptr::NonNull<c_void>,
    mix_len: NonZeroUsize,
    conv_len: NonZeroUsize,
    tra_len: NonZeroUsize,
    inter_len: NonZeroUsize,
    enh_len: NonZeroUsize,
}

// The model's RVC input tensor names as NUL-terminated C strings, resolved once
// at load so per-chunk inference passes pointers without re-allocating CStrings.
// The native engine binds device tensors by name, so these must be the model's
// actual exported names (RVC WebUI / rvc-onnx-web: phone/phone_lengths/...), not
// the canonical vcclient literals the shim previously hard-coded.
#[cfg(native_tensorrt)]
struct NativeRvcInputNames {
    feats: CString,
    p_len: CString,
    pitch: Option<CString>,
    pitchf: Option<CString>,
    sid: CString,
}

// Resolved `rnd` input metadata for RVC exports that take the latent noise as a
// graph input. The noise itself is produced backend-neutrally by the rolling CPU
// state (see `time_state`) and passed into `infer`; the engine only keeps the
// resolved input name (for the FFI bind) and channel count (to validate length).
#[cfg(native_tensorrt)]
struct NativeRvcRnd {
    name: CString,
    channels: NonZeroUsize,
}

// Resolved streaming-export I/O for the native path. The per-sample NSF source
// noise and the window-start NSF phase are produced backend-neutrally by the
// rolling CPU state and bound by name here; `audio_len` (== frames * frame_hop)
// validates `nsf_noise`. Inputs remain required when legacy exports omit the
// per-sample output; those exports use the shared CPU phase fallback.
#[cfg(any(native_tensorrt, test))]
struct NativeRvcStream {
    nsf_name: CString,
    phase_name: CString,
    // Per-sample NSF phase output (`streaming_nsf_phase`, `[1, audio_len, 1]`),
    // copied back so the host can pick the next window's `phase_in`.
    phase_out_name: Option<CString>,
    audio_len: NonZeroUsize,
    noise_len: NonZeroUsize,
    phase_channels: usize,
}

#[cfg_attr(not(native_tensorrt), allow(dead_code))]
pub(super) struct NativeRvcEngine {
    #[cfg(native_tensorrt)]
    handle: std::ptr::NonNull<c_void>,
    frames: NonZeroUsize,
    channels: NonZeroUsize,
    output_len: NonZeroUsize,
    #[cfg(native_tensorrt)]
    input_names: NativeRvcInputNames,
    // `None` when the export samples its own noise (no `rnd` input).
    #[cfg(native_tensorrt)]
    rnd: Option<NativeRvcRnd>,
    // `Some` only for streaming exports (NSF noise + phase inputs).
    #[cfg(native_tensorrt)]
    stream: Option<NativeRvcStream>,
    #[cfg(native_tensorrt)]
    phase_fallback_warned: bool,
}

// Native TensorRT handles own CUDA streams, execution contexts, and fixed device
// buffers. They move with the model worker but are never shared; inference takes
// &mut self so concurrent enqueue on one context is not exposed.
unsafe impl Send for NativeContentVecEngine {}
unsafe impl Send for NativeRmvpeEngine {}
unsafe impl Send for NativeRvcEngine {}
unsafe impl Send for NativeGtcrnEngine {}

impl NativeContentVecEngine {
    pub(super) fn load(
        model_path: &Path,
        profile: &TensorRtSessionProfile,
        input_name: &str,
        output_name: &str,
        expected_channels: i64,
    ) -> Result<Self> {
        let input_shape = profile.fixed_input_dims(input_name)?;
        let input_len = shape_volume(input_shape, "ContentVec input")?;
        let expected_channels = usize::try_from(expected_channels)
            .ok()
            .and_then(NonZeroUsize::new)
            .ok_or_else(|| anyhow!("ContentVec expected channel count must be positive"))?;
        let path = ensure_native_engine(model_path, profile, profile.profile_shapes.as_str())?;
        // `handle` is a real engine handle under cfg(native_tensorrt) (consumed
        // by the struct field below) but `()` in the no-TensorRT stub build,
        // where load_engine returns unit. One binding serves both configs, so
        // silence the unit-value lint in the stub only.
        #[cfg_attr(not(native_tensorrt), allow(clippy::let_unit_value))]
        let handle = load_engine(
            &path,
            profile.profile_shapes.as_str(),
            output_name,
            profile.gpu_priority,
            profile.gpu_device_id,
        )?;
        let output_len = engine_output_len(handle)?;
        info!(
            "loaded native TensorRT ContentVec engine model={} engine={} input={} input_shape={} output={} output_len={}",
            model_path.display(),
            path.display(),
            input_name,
            format_usize_shape(input_shape),
            output_name,
            output_len.get()
        );
        Ok(Self {
            #[cfg(native_tensorrt)]
            handle,
            input_name: input_name.to_string(),
            input_len,
            expected_channels,
            output_len,
        })
    }

    /// ContentVec frame count derived from the engine's self-reported output
    /// length. The engine knows its fixed output shape after deserialize, so the
    /// frame count needs no warmup inference.
    pub(super) fn output_frames(&self) -> Result<usize> {
        if !self
            .output_len
            .get()
            .is_multiple_of(self.expected_channels.get())
        {
            bail!(
                "native TensorRT ContentVec output length {} is not divisible by expected channels {}",
                self.output_len.get(),
                self.expected_channels.get()
            );
        }
        Ok(self.output_len.get() / self.expected_channels.get())
    }

    pub(super) fn extract(&mut self, audio_16k: &[f32]) -> Result<FeatureTensor> {
        if audio_16k.len() != self.input_len.get() {
            bail!(
                "native TensorRT ContentVec input length mismatch: got {}, expected {}",
                audio_16k.len(),
                self.input_len.get()
            );
        }
        let output = infer_contentvec(self, audio_16k)?;
        if output.len() % self.expected_channels.get() != 0 {
            bail!(
                "native TensorRT ContentVec output length {} is not divisible by expected channels {}",
                output.len(),
                self.expected_channels.get()
            );
        }
        let frames = output.len() / self.expected_channels.get();
        Ok(FeatureTensor {
            data: output,
            shape: vec![1, frames as i64, self.expected_channels.get() as i64],
        })
    }
}

impl NativeRmvpeEngine {
    pub(super) fn load(model_path: &Path, profile: &TensorRtSessionProfile) -> Result<Self> {
        let waveform_shape = profile.fixed_input_dims("waveform")?;
        let waveform_len = shape_volume(waveform_shape, "RMVPE waveform")?;
        let load_profile = profile_with_scalars(profile, &[("threshold", &[1usize])]);
        let path = ensure_native_engine(model_path, profile, profile.profile_shapes.as_str())?;
        // `handle` is unit in the no-TensorRT stub build; see the equivalent
        // binding in NativeContentVecEngine::load for the cfg rationale.
        #[cfg_attr(not(native_tensorrt), allow(clippy::let_unit_value))]
        let handle = load_engine(
            &path,
            load_profile.as_str(),
            "pitchf",
            profile.gpu_priority,
            profile.gpu_device_id,
        )?;
        let output_len = engine_output_len(handle)?;
        info!(
            "loaded native TensorRT RMVPE engine model={} engine={} waveform_shape={} output_len={}",
            model_path.display(),
            path.display(),
            format_usize_shape(waveform_shape),
            output_len.get()
        );
        Ok(Self {
            #[cfg(native_tensorrt)]
            handle,
            waveform_len,
            output_len,
        })
    }

    pub(super) fn warmup_output_shape(&self) -> Vec<i64> {
        vec![1, self.output_len.get() as i64]
    }

    pub(super) fn extract(
        &mut self,
        audio_16k: &[f32],
        pitch_shift: f32,
        threshold: f32,
    ) -> Result<Vec<f32>> {
        if audio_16k.len() != self.waveform_len.get() {
            bail!(
                "native TensorRT RMVPE waveform length mismatch: got {}, expected {}",
                audio_16k.len(),
                self.waveform_len.get()
            );
        }
        let mut output = infer_rmvpe(self, audio_16k, threshold)?;
        let factor = 2.0f32.powf(pitch_shift / 12.0);
        for value in &mut output {
            *value *= factor;
        }
        Ok(output)
    }
}

impl NativeGtcrnEngine {
    pub(crate) fn load(
        model_path: &Path,
        gpu_priority: super::GpuPriority,
        gpu_device_id: u32,
    ) -> Result<Self> {
        let profile = native_gtcrn_profile(model_path, gpu_priority, gpu_device_id)?;
        let mix_len = shape_volume(profile.fixed_input_dims("mix")?, "GTCRN mix input")?;
        let conv_len = shape_volume(profile.fixed_input_dims("conv_cache")?, "GTCRN conv cache")?;
        let tra_len = shape_volume(profile.fixed_input_dims("tra_cache")?, "GTCRN tra cache")?;
        let inter_len = shape_volume(
            profile.fixed_input_dims("inter_cache")?,
            "GTCRN inter cache",
        )?;
        let path = ensure_native_engine(model_path, &profile, profile.profile_shapes.as_str())?;
        #[cfg_attr(not(native_tensorrt), allow(clippy::let_unit_value))]
        let handle = load_engine(
            &path,
            profile.profile_shapes.as_str(),
            "enh",
            profile.gpu_priority,
            profile.gpu_device_id,
        )?;
        let enh_len = engine_output_len(handle)?;
        if enh_len != mix_len {
            bail!(
                "native TensorRT GTCRN enh output length {} does not match mix length {}",
                enh_len.get(),
                mix_len.get()
            );
        }
        info!(
            "loaded native TensorRT GTCRN engine model={} engine={} profile={} output_len={}",
            model_path.display(),
            path.display(),
            profile.profile_shapes,
            enh_len.get()
        );
        Ok(Self {
            #[cfg(native_tensorrt)]
            handle,
            mix_len,
            conv_len,
            tra_len,
            inter_len,
            enh_len,
        })
    }

    pub(crate) fn infer(
        &mut self,
        mix: &[f32],
        conv: &mut [f32],
        tra: &mut [f32],
        inter: &mut [f32],
        enh: &mut [f32],
    ) -> Result<()> {
        if mix.len() != self.mix_len.get() {
            bail!(
                "native TensorRT GTCRN mix length mismatch: got {}, expected {}",
                mix.len(),
                self.mix_len.get()
            );
        }
        if conv.len() != self.conv_len.get()
            || tra.len() != self.tra_len.get()
            || inter.len() != self.inter_len.get()
            || enh.len() != self.enh_len.get()
        {
            bail!(
                "native TensorRT GTCRN buffer length mismatch: conv={}/{} tra={}/{} inter={}/{} enh={}/{}",
                conv.len(),
                self.conv_len.get(),
                tra.len(),
                self.tra_len.get(),
                inter.len(),
                self.inter_len.get(),
                enh.len(),
                self.enh_len.get()
            );
        }
        infer_gtcrn(self, mix, conv, tra, inter, enh)
    }
}

impl NativeRvcEngine {
    pub(super) fn load(
        model_path: &Path,
        profile: &TensorRtSessionProfile,
        channels: usize,
        names: &RvcIoNames,
    ) -> Result<Self> {
        let feats_shape = profile.fixed_input_dims(&names.feats)?;
        let frames = feats_shape
            .get(1)
            .copied()
            .and_then(NonZeroUsize::new)
            .ok_or_else(|| {
                anyhow!("RVC feats profile must be [1, frames, channels] with frames > 0")
            })?;
        if let (Some(pitch_name), Some(pitchf_name)) =
            (names.pitch.as_deref(), names.pitchf.as_deref())
        {
            let pitch_shape = profile.fixed_input_dims(pitch_name)?;
            if pitch_shape.get(1).copied() != Some(frames.get()) {
                bail!(
                    "RVC pitch profile '{pitch_name}' frame count {:?} does not match feats frames {}",
                    pitch_shape.get(1),
                    frames.get()
                );
            }
            let pitchf_shape = profile.fixed_input_dims(pitchf_name)?;
            if pitchf_shape.get(1).copied() != Some(frames.get()) {
                bail!(
                    "RVC pitchf profile '{pitchf_name}' frame count {:?} does not match feats frames {}",
                    pitchf_shape.get(1),
                    frames.get()
                );
            }
        }
        let channels =
            NonZeroUsize::new(channels).ok_or_else(|| anyhow!("RVC channels is zero"))?;
        // The scalar inputs (p_len/sid, and a streaming export's static phase_in
        // [1,1,1]) are not in the dynamic shape profile; add them under the model's
        // resolved names so the builder's optimization profile and the shim's
        // per-input check / device-buffer allocation see every input. `nsf_noise`
        // is already in `profile` (it has a dynamic axis; added by `rvc()`).
        let mut scalars: Vec<(&str, &[usize])> = vec![
            (names.p_len.as_str(), &[1usize][..]),
            (names.sid.as_str(), &[1usize][..]),
        ];
        let phase_shape = [1usize, 1, names.phase_channels()];
        if let Some(phase_in) = names.phase_in.as_deref() {
            scalars.push((phase_in, &phase_shape[..]));
        }
        let load_profile = profile_with_scalars(profile, &scalars);
        // Build with the full input profile (including p_len/sid, and phase_in for
        // streaming): the rvc-onnx-web streaming export makes phone_lengths/sid
        // dynamic ([-1]), so the builder needs an optimization profile for them,
        // not just the dynamic feats/pitch/pitchf/rnd/nsf_noise. The engine cache
        // key stays the dynamic `profile.profile_shapes`, so existing engines are
        // reused and the extra static scalars do not force rebuilds.
        let path = ensure_native_engine(model_path, profile, load_profile.as_str())?;
        // `handle` is unit in the no-TensorRT stub build; see the equivalent
        // binding in NativeContentVecEngine::load for the cfg rationale.
        #[cfg_attr(not(native_tensorrt), allow(clippy::let_unit_value))]
        let handle = load_engine(
            &path,
            load_profile.as_str(),
            names.audio.as_str(),
            profile.gpu_priority,
            profile.gpu_device_id,
        )?;
        let output_len = engine_output_len(handle)?;
        let pitch_desc = if names.has_pitch {
            format!(
                "pitch={},pitchf={}",
                names.pitch.as_deref().unwrap_or("none"),
                names.pitchf.as_deref().unwrap_or("none")
            )
        } else {
            "disabled".to_string()
        };
        info!(
            "loaded native TensorRT RVC engine model={} engine={} frames={} channels={} inputs=[{},{},{}] pitch={} output={} output_len={}",
            model_path.display(),
            path.display(),
            frames.get(),
            channels.get(),
            names.feats,
            names.p_len,
            names.sid,
            pitch_desc,
            names.audio,
            output_len.get()
        );
        Ok(Self {
            #[cfg(native_tensorrt)]
            handle,
            frames,
            channels,
            output_len,
            #[cfg(native_tensorrt)]
            input_names: native_rvc_input_names(names)?,
            #[cfg(native_tensorrt)]
            rnd: native_rvc_rnd(names)?,
            #[cfg(native_tensorrt)]
            stream: native_rvc_stream(names, profile)?,
            #[cfg(native_tensorrt)]
            phase_fallback_warned: false,
        })
    }

    // Inputs mirror the ONNX RVC contract (feats/pitch/pitchf/sid/rnd plus the
    // optional streaming nsf_noise/phase_in); an ad-hoc struct would only obscure
    // it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn infer(
        &mut self,
        feats: &[f32],
        pitch: Option<&[i64]>,
        pitchf: Option<&[f32]>,
        speaker_id: i64,
        // Caller-supplied latent noise for `rnd`-input models (produced by the
        // rolling CPU state); `None` for models that sample their own noise.
        rnd: Option<&[f32]>,
        // Streaming exports: per-output-sample NSF source noise `[1, audio_len, 1]`
        // and the window-start NSF phase. `None` for conventional exports.
        nsf_noise: Option<&[f32]>,
        phase_in: Option<&[f32]>,
        // Filled (when streaming) with the model's per-sample `streaming_nsf_phase`
        // output so the caller can pick the next window's `phase_in`.
        phase_out: Option<&mut Vec<f32>>,
    ) -> Result<Vec<f32>> {
        if feats.len() != self.frames.get() * self.channels.get() {
            bail!(
                "native TensorRT RVC feats length mismatch: got {}, expected {}",
                feats.len(),
                self.frames.get() * self.channels.get()
            );
        }
        if let (Some(pitch), Some(pitchf)) = (pitch, pitchf) {
            if pitch.len() != self.frames.get() || pitchf.len() != self.frames.get() {
                bail!(
                    "native TensorRT RVC pitch length mismatch: pitch={} pitchf={} expected={}",
                    pitch.len(),
                    pitchf.len(),
                    self.frames.get()
                );
            }
        } else if pitch.is_some() != pitchf.is_some() {
            bail!("native TensorRT RVC received a partial pitch/pitchf pair");
        }
        infer_rvc(
            self, feats, pitch, pitchf, speaker_id, rnd, nsf_noise, phase_in, phase_out,
        )
    }

    pub(super) fn frames(&self) -> usize {
        self.frames.get()
    }

    pub(super) fn channels(&self) -> usize {
        self.channels.get()
    }

    /// RVC `audio` output length self-reported by the engine after deserialize.
    /// Replaces the throwaway warmup inference previously used to learn it.
    pub(super) fn output_len(&self) -> usize {
        self.output_len.get()
    }
}

#[cfg(native_tensorrt)]
impl Drop for NativeContentVecEngine {
    fn drop(&mut self) {
        unsafe { ffi::vc_rs_trt_engine_destroy(self.handle.as_ptr()) };
    }
}

#[cfg(native_tensorrt)]
impl Drop for NativeRmvpeEngine {
    fn drop(&mut self) {
        unsafe { ffi::vc_rs_trt_engine_destroy(self.handle.as_ptr()) };
    }
}

#[cfg(native_tensorrt)]
impl Drop for NativeRvcEngine {
    fn drop(&mut self) {
        unsafe { ffi::vc_rs_trt_engine_destroy(self.handle.as_ptr()) };
    }
}

#[cfg(native_tensorrt)]
impl Drop for NativeGtcrnEngine {
    fn drop(&mut self) {
        unsafe { ffi::vc_rs_trt_engine_destroy(self.handle.as_ptr()) };
    }
}

pub(crate) fn native_gtcrn_engine_is_cached(model_path: &Path, gpu_device_id: u32) -> bool {
    native_gtcrn_profile(model_path, super::GpuPriority::default(), gpu_device_id)
        .ok()
        .and_then(|profile| native_engine_path(&profile).ok())
        .and_then(|path| path.metadata().ok())
        .is_some_and(|metadata| metadata.len() > 0)
}

fn native_gtcrn_profile(
    model_path: &Path,
    gpu_priority: super::GpuPriority,
    gpu_device_id: u32,
) -> Result<TensorRtSessionProfile> {
    Ok(TensorRtSessionProfile::new(
        ModelRole::Gtcrn,
        vec![
            TensorRtInputShape {
                name: "mix".to_string(),
                dims: vec![1, 257, 1, 2],
            },
            TensorRtInputShape {
                name: "conv_cache".to_string(),
                dims: vec![2, 1, 16, 16, 33],
            },
            TensorRtInputShape {
                name: "tra_cache".to_string(),
                dims: vec![2, 3, 1, 1, 16],
            },
            TensorRtInputShape {
                name: "inter_cache".to_string(),
                dims: vec![2, 1, 33, 16],
            },
        ],
    )
    .with_optional_model_cache_key(Some(tensor_rt_model_cache_key(model_path)?))
    .with_gpu_priority(gpu_priority)
    .with_gpu_device_id(gpu_device_id))
}

fn native_engine_path(profile: &TensorRtSessionProfile) -> Result<PathBuf> {
    Ok(profile
        .cache_dir_from_root(&native_cache_root()?)?
        .join("native.engine"))
}

// Serialized engines are not interchangeable between TensorRT minor/build
// versions. Keep this native-only namespace above the existing device/model/
// shape hierarchy: Windows ML's TensorRT RTX cache must retain its own layout.
// The numeric build metadata avoids loading GPU DLLs merely to show cache status.
// Old unversioned caches stay available for rollback and the cache-management UI.
// Revision 2 excludes plans built before per-device serialization; concurrent
// SDK builds reproduced plans that never wrote their declared phase output.
const NATIVE_BUILD_REVISION: &str = "build-v2";

fn native_cache_root_for_version(root: &Path, version: &str) -> PathBuf {
    root.join(format!("native-trt-{version}"))
        .join(NATIVE_BUILD_REVISION)
}

fn native_cache_root() -> Result<PathBuf> {
    Ok(native_cache_root_for_version(
        &tensor_rt_cache_root()?,
        option_env!("VC_RS_TENSORRT_VERSION").unwrap_or("unavailable"),
    ))
}

pub(super) fn native_engine_is_cached(profile: &TensorRtSessionProfile) -> bool {
    native_engine_path(profile)
        .ok()
        .and_then(|path| path.metadata().ok())
        .is_some_and(|metadata| metadata.len() > 0)
}

fn ensure_native_engine(
    model_path: &Path,
    profile: &TensorRtSessionProfile,
    build_profile_shapes: &str,
) -> Result<PathBuf> {
    let engine_path = native_engine_path(profile)?;
    let device_root = tensor_rt_cache_root()?.join(format!("device-{}", profile.gpu_device_id));
    ensure_native_engine_with_builder(&engine_path, &device_root, |engine_path| {
        build_engine(
            model_path,
            engine_path,
            build_profile_shapes,
            profile.gpu_device_id,
        )
    })?;
    Ok(engine_path)
}

fn ensure_native_engine_with_builder(
    engine_path: &Path,
    device_root: &Path,
    build: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    if engine_path
        .metadata()
        .is_ok_and(|metadata| metadata.len() > 0)
    {
        return Ok(());
    }
    let _build_lock = lock_native_device_build(device_root)?;
    // Another process/worker may have completed this exact profile while we
    // waited. The lock also protects the device's shared timing cache.
    if engine_path
        .metadata()
        .is_ok_and(|metadata| metadata.len() > 0)
    {
        return Ok(());
    }
    let parent = engine_path
        .parent()
        .ok_or_else(|| anyhow!("native TensorRT engine path has no parent"))?;
    std::fs::create_dir_all(parent)?;
    build(engine_path)
}

// Called only while loading models on a background worker. OS-backed file locks
// serialize GPU tactic profiling across workers/processes and release on crash;
// inference and the audio callback never acquire this lock.
fn lock_native_device_build(device_root: &Path) -> Result<std::fs::File> {
    std::fs::create_dir_all(device_root)?;
    let path = device_root.join("native-build.lock");
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .with_context(|| {
            format!(
                "failed to open native TensorRT build lock {}",
                path.display()
            )
        })?;
    file.lock().with_context(|| {
        format!(
            "failed to acquire native TensorRT build lock {}",
            path.display()
        )
    })?;
    Ok(file)
}

fn shape_volume(shape: &[usize], label: &str) -> Result<NonZeroUsize> {
    let len = shape
        .iter()
        .try_fold(1usize, |acc, dim| acc.checked_mul(*dim))
        .with_context(|| format!("{label} shape length overflow"))?;
    NonZeroUsize::new(len).ok_or_else(|| anyhow!("{label} shape is zero"))
}

fn profile_with_scalars(profile: &TensorRtSessionProfile, scalars: &[(&str, &[usize])]) -> String {
    let mut inputs = profile.fixed_inputs.clone();
    for (name, dims) in scalars {
        if !inputs.iter().any(|input| input.name == *name) {
            inputs.push(TensorRtInputShape {
                name: (*name).to_string(),
                dims: dims.to_vec(),
            });
        }
    }
    super::tensorrt::tensor_rt_profile_shapes(&inputs)
}

#[cfg(native_tensorrt)]
fn build_engine(
    model_path: &Path,
    engine_path: &Path,
    profile_shapes: &str,
    gpu_device_id: u32,
) -> Result<()> {
    let tmp_suffix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or_default();
    let tmp_engine =
        engine_path.with_extension(format!("engine.tmp-{}-{tmp_suffix}", std::process::id()));
    let _ = std::fs::remove_file(&tmp_engine);

    // Persistent timing cache shared by every engine build (all model roles and
    // shapes), so high builder optimization levels reuse measured tactic timings
    // instead of re-timing from scratch on each cache miss. Lives at the cache
    // versioned native root, so upgrading does not overwrite the old SDK's
    // timings. TensorRT still validates GPU compatibility within each version.
    let timing_cache = native_cache_root()?
        .join(format!("device-{gpu_device_id}"))
        .join("timing.cache");
    if let Some(parent) = timing_cache.parent() {
        std::fs::create_dir_all(parent)?;
    }

    // Keep engine construction out of this process. ORT-free trtexec and the
    // ORT-free helper both build the RVC graph successfully, while the same
    // Builder API fails after ORT has initialized in the main process.
    let output =
        match tensor_rt_builder_command(
            model_path,
            &tmp_engine,
            profile_shapes,
            &timing_cache,
            gpu_device_id,
        )? {
            BuilderCommand::Exe(mut command) | BuilderCommand::Cargo(mut command) => command
                .output()
                .with_context(|| "failed to launch native TensorRT builder helper")?,
        };
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        let _ = std::fs::remove_file(&tmp_engine);
        bail!(
            "native TensorRT builder helper failed with status {}:\nstdout:\n{}\nstderr:\n{}",
            output.status,
            stdout.trim_end(),
            stderr.trim_end()
        );
    }
    if !tmp_engine
        .metadata()
        .is_ok_and(|metadata| metadata.len() > 0)
    {
        bail!(
            "native TensorRT builder helper completed but did not create a non-empty engine: {}",
            tmp_engine.display()
        );
    }
    let _ = std::fs::remove_file(engine_path);
    std::fs::rename(&tmp_engine, engine_path).with_context(|| {
        format!(
            "failed to install native TensorRT engine {}",
            engine_path.display()
        )
    })?;
    let stdout = stdout.trim_end();
    if !stdout.is_empty() {
        info!("{}", stdout);
    }
    let stderr = stderr.trim_end();
    if !stderr.is_empty() {
        info!("{}", stderr);
    }
    Ok(())
}

#[cfg(native_tensorrt)]
enum BuilderCommand {
    Exe(Command),
    Cargo(Command),
}

#[cfg(native_tensorrt)]
fn tensor_rt_builder_command(
    model_path: &Path,
    engine_path: &Path,
    profile_shapes: &str,
    timing_cache: &Path,
    gpu_device_id: u32,
) -> Result<BuilderCommand> {
    if let Some(path) = std::env::var_os("VC_RS_TENSORRT_BUILDER_HELPER")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
    {
        let mut command = Command::new(&path);
        add_builder_args(
            &mut command,
            model_path,
            engine_path,
            profile_shapes,
            timing_cache,
            gpu_device_id,
        );
        return Ok(BuilderCommand::Exe(command));
    }

    for candidate in tensor_rt_builder_candidates()? {
        if candidate.is_file() {
            let mut command = Command::new(&candidate);
            add_builder_args(
                &mut command,
                model_path,
                engine_path,
                profile_shapes,
                timing_cache,
                gpu_device_id,
            );
            return Ok(BuilderCommand::Exe(command));
        }
    }

    if let Some(manifest) = tensor_rt_builder_manifest() {
        let mut command = Command::new("cargo");
        command
            .arg("run")
            .arg("--manifest-path")
            .arg(manifest)
            .arg("--");
        add_builder_args(
            &mut command,
            model_path,
            engine_path,
            profile_shapes,
            timing_cache,
            gpu_device_id,
        );
        return Ok(BuilderCommand::Cargo(command));
    }

    bail!(
        "native TensorRT engine cache miss requires an ORT-free builder helper. \
         Bundle vc-tensorrt-builder.exe next to the plugin/executable (package-tensorrt.ps1 \
         does this automatically), or set VC_RS_TENSORRT_BUILDER_HELPER to override its path"
    )
}

#[cfg(native_tensorrt)]
fn add_builder_args(
    command: &mut Command,
    model_path: &Path,
    engine_path: &Path,
    profile_shapes: &str,
    timing_cache: &Path,
    gpu_device_id: u32,
) {
    command
        .arg("--onnx")
        .arg(model_path)
        .arg("--save-engine")
        .arg(engine_path)
        .arg("--profile")
        .arg(profile_shapes)
        .arg("--timing-cache")
        .arg(timing_cache)
        .arg("--gpu-device-id")
        .arg(gpu_device_id.to_string());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW: the helper is a console-subsystem exe; without this a
        // console window flashes each time the plugin (a GUI DLL with no console
        // in the DAW process) spawns it for a first-run engine build. stdout/stderr
        // are still captured via Command::output(), so logs/errors are unaffected.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
}

#[cfg(native_tensorrt)]
fn tensor_rt_builder_candidates() -> Result<Vec<PathBuf>> {
    let mut candidates = Vec::new();
    // Highest priority: the directory holding *this* module's binary. For a VST3
    // plugin the host process is the DAW, so `current_exe()` is the DAW exe, not
    // the plugin — only the module directory points at the bundled helper that
    // `package-tensorrt.ps1` copies next to the plugin DLL (alongside the
    // nvonnxparser / builder-resource DLLs it loads at startup). This is what
    // makes a packaged TensorRT plugin self-contained without an env override.
    if let Some(module_dir) = current_module_dir() {
        candidates.push(module_dir.join("vc-tensorrt-builder.exe"));
    }
    // For the CLI the module dir equals the exe dir, but keep this fallback for
    // any front-end where `current_exe()` is the binary that links vc-core.
    if let Some(exe_dir) = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf))
    {
        candidates.push(exe_dir.join("vc-tensorrt-builder.exe"));
    }
    if let Some(root) = tensor_rt_workspace_root() {
        candidates.push(
            root.join("target")
                .join("debug")
                .join("vc-tensorrt-builder.exe"),
        );
        candidates.push(
            root.join("target")
                .join("release")
                .join("vc-tensorrt-builder.exe"),
        );
    }
    Ok(candidates)
}

// Directory of the binary that contains this code (the plugin DLL inside a DAW,
// or the CLI exe), found from the address of a function in this module rather
// than from `current_exe()` — the two differ for a DLL loaded into a host.
#[cfg(all(native_tensorrt, windows))]
fn current_module_dir() -> Option<PathBuf> {
    use std::os::windows::ffi::OsStringExt;

    // GetModuleHandleExW with FROM_ADDRESS treats `lpModuleName` as an address
    // and returns the module containing it; UNCHANGED_REFCOUNT avoids leaking a
    // reference (we don't own/free the handle). 0x4 | 0x2 per Win32 headers.
    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
    const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x0000_0002;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleExW(
            dwFlags: u32,
            lpModuleName: *const u16,
            phModule: *mut *mut c_void,
        ) -> i32;
        fn GetModuleFileNameW(hModule: *mut c_void, lpFilename: *mut u16, nSize: u32) -> u32;
    }

    let mut module: *mut c_void = std::ptr::null_mut();
    // Address of a local function: guaranteed to live in this module's image.
    let anchor = current_module_dir as *const c_void as *const u16;
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            anchor,
            &mut module,
        )
    };
    if ok == 0 {
        return None;
    }

    // Grow the buffer until the path fits (return value == capacity means the
    // name was truncated, per GetModuleFileNameW's contract).
    let mut buf = vec![0u16; 260];
    loop {
        let len = unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) };
        if len == 0 {
            return None;
        }
        if (len as usize) < buf.len() {
            buf.truncate(len as usize);
            break;
        }
        buf.resize(buf.len() * 2, 0);
    }

    let path = PathBuf::from(std::ffi::OsString::from_wide(&buf));
    path.parent().map(Path::to_path_buf)
}

#[cfg(all(native_tensorrt, not(windows)))]
fn current_module_dir() -> Option<PathBuf> {
    None
}

#[cfg(native_tensorrt)]
fn tensor_rt_builder_manifest() -> Option<PathBuf> {
    let manifest = tensor_rt_workspace_root()?
        .join("tools")
        .join("tensorrt_builder")
        .join("Cargo.toml");
    manifest.is_file().then_some(manifest)
}

// Dev-only fallback to the build-machine workspace path. Gated to debug builds:
// release (= distributed) binaries must NOT embed env!("CARGO_MANIFEST_DIR"),
// which is an absolute path containing the developer's user name. trim-paths does
// not cover env! values, so this must be cfg-gated (a runtime `if` would still
// bake the string literal in). A packaged build finds the bundled helper via
// current_module_dir() first, so this fallback is never needed in distribution.
#[cfg(all(native_tensorrt, debug_assertions))]
fn tensor_rt_workspace_root() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir.parent()?.parent().map(Path::to_path_buf)
}

#[cfg(all(native_tensorrt, not(debug_assertions)))]
fn tensor_rt_workspace_root() -> Option<PathBuf> {
    None
}

#[cfg(not(native_tensorrt))]
fn build_engine(
    model_path: &Path,
    _engine_path: &Path,
    _profile_shapes: &str,
    _gpu_device_id: u32,
) -> Result<()> {
    bail!(
        "native TensorRT engine build was requested for {}, but this binary was built without native_tensorrt support",
        model_path.display()
    )
}

#[cfg(native_tensorrt)]
fn load_engine(
    engine_path: &Path,
    profile_shapes: &str,
    output_name: &str,
    gpu_priority: super::GpuPriority,
    gpu_device_id: u32,
) -> Result<std::ptr::NonNull<c_void>> {
    let gpu_device_id = i32::try_from(gpu_device_id)
        .map_err(|_| anyhow!("GPU device ID {gpu_device_id} exceeds the supported i32 range"))?;
    let c_engine = path_cstring(engine_path, "TensorRT engine path")?;
    let c_profile = CString::new(profile_shapes)
        .context("TensorRT profile shape string contains an interior NUL byte")?;
    let c_output = CString::new(output_name).context("TensorRT output name contains NUL byte")?;
    let mut message = MessageBuffer::new();
    let handle = unsafe {
        ffi::vc_rs_trt_engine_create(
            c_engine.as_ptr(),
            c_profile.as_ptr(),
            c_output.as_ptr(),
            i32::from(gpu_priority == super::GpuPriority::High),
            gpu_device_id,
            message.as_mut_ptr(),
            message.len(),
        )
    };
    let handle = std::ptr::NonNull::new(handle)
        .ok_or_else(|| anyhow!("failed to load native TensorRT engine: {}", message.text()))?;
    info!("{}", message.text().trim_end());
    Ok(handle)
}

#[cfg(native_tensorrt)]
fn engine_output_len(handle: std::ptr::NonNull<c_void>) -> Result<NonZeroUsize> {
    let output_len = unsafe { ffi::vc_rs_trt_engine_output_len(handle.as_ptr()) };
    NonZeroUsize::new(output_len)
        .ok_or_else(|| anyhow!("native TensorRT engine reported zero output length"))
}

#[cfg(not(native_tensorrt))]
fn load_engine(
    _engine_path: &Path,
    _profile_shapes: &str,
    _output_name: &str,
    _gpu_priority: super::GpuPriority,
    _gpu_device_id: u32,
) -> Result<()> {
    bail!("native TensorRT engine loading is unavailable in this binary")
}

#[cfg(not(native_tensorrt))]
fn engine_output_len(_handle: ()) -> Result<NonZeroUsize> {
    bail!("native TensorRT engine loading is unavailable in this binary")
}

#[cfg(native_tensorrt)]
fn infer_contentvec(engine: &mut NativeContentVecEngine, audio: &[f32]) -> Result<Vec<f32>> {
    let mut output = vec![0.0f32; engine.output_len.get()];
    let input_name = CString::new(engine.input_name.as_str())
        .context("ContentVec input name contains an interior NUL byte")?;
    let mut message = MessageBuffer::new();
    let status = unsafe {
        ffi::vc_rs_trt_contentvec_infer(
            engine.handle.as_ptr(),
            input_name.as_ptr(),
            audio.as_ptr(),
            audio.len(),
            output.as_mut_ptr(),
            output.len(),
            message.as_mut_ptr(),
            message.len(),
        )
    };
    if status != 0 {
        bail!(
            "native TensorRT ContentVec inference failed: {}",
            message.text()
        );
    }
    Ok(output)
}

#[cfg(not(native_tensorrt))]
fn infer_contentvec(_engine: &mut NativeContentVecEngine, _audio: &[f32]) -> Result<Vec<f32>> {
    bail!("native TensorRT ContentVec inference is unavailable in this binary")
}

#[cfg(native_tensorrt)]
fn infer_rmvpe(
    engine: &mut NativeRmvpeEngine,
    waveform: &[f32],
    threshold: f32,
) -> Result<Vec<f32>> {
    let mut output = vec![0.0f32; engine.output_len.get()];
    let mut message = MessageBuffer::new();
    let status = unsafe {
        ffi::vc_rs_trt_rmvpe_infer(
            engine.handle.as_ptr(),
            waveform.as_ptr(),
            waveform.len(),
            threshold,
            output.as_mut_ptr(),
            output.len(),
            message.as_mut_ptr(),
            message.len(),
        )
    };
    if status != 0 {
        bail!("native TensorRT RMVPE inference failed: {}", message.text());
    }
    Ok(output)
}

#[cfg(not(native_tensorrt))]
fn infer_rmvpe(
    _engine: &mut NativeRmvpeEngine,
    _waveform: &[f32],
    _threshold: f32,
) -> Result<Vec<f32>> {
    bail!("native TensorRT RMVPE inference is unavailable in this binary")
}

#[cfg(native_tensorrt)]
fn native_rvc_input_names(names: &RvcIoNames) -> Result<NativeRvcInputNames> {
    let to_c = |name: &str, role: &str| {
        CString::new(name).with_context(|| {
            format!("RVC {role} input name '{name}' contains an interior NUL byte")
        })
    };
    Ok(NativeRvcInputNames {
        feats: to_c(&names.feats, "feats")?,
        p_len: to_c(&names.p_len, "p_len")?,
        pitch: names
            .pitch
            .as_deref()
            .map(|n| to_c(n, "pitch"))
            .transpose()?,
        pitchf: names
            .pitchf
            .as_deref()
            .map(|n| to_c(n, "pitchf"))
            .transpose()?,
        sid: to_c(&names.sid, "sid")?,
    })
}

#[cfg(native_tensorrt)]
fn native_rvc_rnd(names: &RvcIoNames) -> Result<Option<NativeRvcRnd>> {
    let Some(rnd) = names.rnd.as_ref() else {
        return Ok(None);
    };
    let channels = rnd.validate_channels()?;
    let name = CString::new(rnd.name.as_str()).with_context(|| {
        format!(
            "RVC rnd input name '{}' contains an interior NUL byte",
            rnd.name
        )
    })?;
    Ok(Some(NativeRvcRnd { name, channels }))
}

#[cfg(any(native_tensorrt, test))]
fn native_rvc_stream(
    names: &RvcIoNames,
    profile: &TensorRtSessionProfile,
) -> Result<Option<NativeRvcStream>> {
    let (nsf, phase) = match (names.nsf_noise.as_ref(), names.phase_in.as_ref()) {
        (Some(nsf), Some(phase)) => (nsf, phase),
        (None, None) => return Ok(None),
        _ => bail!("native TensorRT streaming RVC requires both nsf_noise and phase_in inputs"),
    };
    // V2 packs multiple noise domains per feature frame. Its phase trace uses
    // the audio grid instead; keep both lengths separate from profile creation.
    let audio_len = profile
        .fixed_input_dims(nsf)?
        .get(1)
        .copied()
        .and_then(NonZeroUsize::new)
        .ok_or_else(|| {
            anyhow!("RVC '{nsf}' profile must be [1, audio_len, 1] with audio_len > 0")
        })?;
    let nsf_name = CString::new(nsf.as_str()).with_context(|| {
        format!("RVC nsf_noise input name '{nsf}' contains an interior NUL byte")
    })?;
    let phase_name = CString::new(phase.as_str()).with_context(|| {
        format!("RVC phase_in input name '{phase}' contains an interior NUL byte")
    })?;
    let phase_out_name = names
        .per_sample_phase_out()
        .map(|name| {
            CString::new(name).with_context(|| {
                format!("RVC phase output name '{name}' contains an interior NUL byte")
            })
        })
        .transpose()?;
    Ok(Some(NativeRvcStream {
        nsf_name,
        phase_name,
        phase_out_name,
        noise_len: audio_len,
        audio_len: NonZeroUsize::new(names.stream_layout.as_deref().map_or(audio_len.get(), |s| {
            audio_len.get() / s.noise_frame_hop * s.frame_hop
        }))
        .context("empty phase trace")?,
        phase_channels: names.phase_channels(),
    }))
}

#[cfg(native_tensorrt)]
#[allow(clippy::too_many_arguments)]
fn infer_rvc(
    engine: &mut NativeRvcEngine,
    feats: &[f32],
    pitch: Option<&[i64]>,
    pitchf: Option<&[f32]>,
    speaker_id: i64,
    rnd: Option<&[f32]>,
    nsf_noise: Option<&[f32]>,
    phase_in: Option<&[f32]>,
    mut phase_out: Option<&mut Vec<f32>>,
) -> Result<Vec<f32>> {
    let mut output = vec![0.0f32; engine.output_len.get()];
    // Bind the caller-supplied latent noise (when this export takes it); pass null
    // pointers / zero length otherwise so the shim skips the input. The raw
    // pointers derived here stay valid through the FFI call below because neither
    // `engine.rnd` nor `rnd` is mutated until the call returns.
    let frames = engine.frames.get();
    let (rnd_name_ptr, rnd_ptr, rnd_len) = match engine.rnd.as_ref() {
        Some(state) => {
            let expected = state
                .channels
                .get()
                .checked_mul(frames)
                .context("native TensorRT RVC rnd length overflow")?;
            let data = rnd.ok_or_else(|| {
                anyhow!("native TensorRT RVC model has an 'rnd' input but no noise was provided")
            })?;
            if data.len() != expected {
                bail!(
                    "native TensorRT RVC rnd length {} does not match channels*frames {}",
                    data.len(),
                    expected
                );
            }
            (state.name.as_ptr(), data.as_ptr(), data.len())
        }
        None => (std::ptr::null(), std::ptr::null(), 0usize),
    };
    // Streaming NSF inputs, bound the same way: validate the caller's `nsf_noise`
    // length against its fixed packed-noise length; phases may have 1 or 9
    // elements. Preserve their actual length across the FFI as well.
    let phase_value = phase_in.unwrap_or(&[0.0]);
    let (nsf_name_ptr, nsf_ptr, nsf_len, phase_name_ptr, phase_ptr) = match engine.stream.as_ref() {
        Some(stream) => {
            let data = nsf_noise.ok_or_else(|| {
                anyhow!("native TensorRT RVC model is streaming but no nsf_noise was provided")
            })?;
            if data.len() != stream.noise_len.get() {
                bail!(
                    "native TensorRT RVC nsf_noise length {} does not match expected packed-noise length {}",
                    data.len(),
                    stream.noise_len.get()
                );
            }
            if phase_in.is_none() || phase_value.len() != stream.phase_channels {
                bail!("native TensorRT RVC model is streaming but no phase_in was provided");
            }
            (
                stream.nsf_name.as_ptr(),
                data.as_ptr(),
                data.len(),
                stream.phase_name.as_ptr(),
                phase_value.as_ptr(),
            )
        }
        None => (
            std::ptr::null(),
            std::ptr::null(),
            0usize,
            std::ptr::null(),
            std::ptr::null(),
        ),
    };
    // Per-sample phase output (`streaming_nsf_phase`, `[1, audio_len, 1]`): size the
    // caller's buffer to the engine's audio_len and let the shim copy it back. The
    // raw pointer stays valid through the FFI call (the buffer is not touched
    // again). Null when not streaming or the caller did not request it.
    let (phase_out_name_ptr, phase_out_ptr, phase_out_len) = match phase_out.as_deref_mut() {
        Some(buf) => {
            // Clear even when the model has only a scalar/no phase output, so
            // the caller cannot accidentally carry a stale per-sample trace.
            buf.clear();
            match engine
                .stream
                .as_ref()
                .and_then(|stream| stream.phase_out_name.as_ref().map(|name| (stream, name)))
            {
                Some((stream, name)) => {
                    buf.resize(stream.audio_len.get() * stream.phase_channels, 0.0);
                    (name.as_ptr(), buf.as_mut_ptr(), buf.len())
                }
                None => (std::ptr::null(), std::ptr::null_mut(), 0usize),
            }
        }
        None => (std::ptr::null(), std::ptr::null_mut(), 0usize),
    };
    let (pitch_name_ptr, pitch_ptr, pitch_len, pitchf_name_ptr, pitchf_ptr, pitchf_len) = match (
        engine.input_names.pitch.as_ref(),
        engine.input_names.pitchf.as_ref(),
        pitch,
        pitchf,
    ) {
        (Some(pitch_name), Some(pitchf_name), Some(pitch_data), Some(pitchf_data)) => (
            pitch_name.as_ptr(),
            pitch_data.as_ptr(),
            pitch_data.len(),
            pitchf_name.as_ptr(),
            pitchf_data.as_ptr(),
            pitchf_data.len(),
        ),
        (None, None, None, None) => (
            std::ptr::null(),
            std::ptr::null(),
            0usize,
            std::ptr::null(),
            std::ptr::null(),
            0usize,
        ),
        _ => bail!("native TensorRT RVC pitch input/engine mismatch"),
    };
    let mut message = MessageBuffer::new();
    let status = unsafe {
        ffi::vc_rs_trt_rvc_infer(
            engine.handle.as_ptr(),
            engine.input_names.feats.as_ptr(),
            engine.input_names.p_len.as_ptr(),
            pitch_name_ptr,
            pitchf_name_ptr,
            engine.input_names.sid.as_ptr(),
            rnd_name_ptr,
            rnd_ptr,
            rnd_len,
            nsf_name_ptr,
            nsf_ptr,
            nsf_len,
            phase_name_ptr,
            phase_ptr,
            phase_in.map_or(0, <[f32]>::len),
            phase_out_name_ptr,
            phase_out_ptr,
            phase_out_len,
            feats.as_ptr(),
            feats.len(),
            frames,
            pitch_ptr,
            pitch_len,
            pitchf_ptr,
            pitchf_len,
            speaker_id,
            output.as_mut_ptr(),
            output.len(),
            message.as_mut_ptr(),
            message.len(),
        )
    };
    if status != 0 {
        bail!("native TensorRT RVC inference failed: {}", message.text());
    }
    // Some TensorRT plans leave the declared phase output unwritten while their
    // audio output is valid. The shim poisons that device output before every
    // enqueue (also inside CUDA graphs); reject its sentinel/nonfinite trace so
    // the shared time state uses CPU carry instead of corrupting the next input.
    if phase_out.is_some_and(discard_nonfinite_phase_trace) && !engine.phase_fallback_warned {
        // Native inference runs on the model worker, never the audio callback.
        tracing::warn!("native TensorRT phase output is unwritten/nonfinite; using shared CPU phase carry for this model");
        engine.phase_fallback_warned = true;
    }
    Ok(output)
}

#[cfg(any(native_tensorrt, test))]
fn discard_nonfinite_phase_trace(phase: &mut Vec<f32>) -> bool {
    if phase.iter().all(|value| value.is_finite()) {
        return false;
    }
    phase.clear();
    true
}

#[cfg(not(native_tensorrt))]
#[allow(clippy::too_many_arguments)]
fn infer_rvc(
    _engine: &mut NativeRvcEngine,
    _feats: &[f32],
    _pitch: Option<&[i64]>,
    _pitchf: Option<&[f32]>,
    _speaker_id: i64,
    _rnd: Option<&[f32]>,
    _nsf_noise: Option<&[f32]>,
    _phase_in: Option<&[f32]>,
    _phase_out: Option<&mut Vec<f32>>,
) -> Result<Vec<f32>> {
    bail!("native TensorRT RVC inference is unavailable in this binary")
}

#[cfg(native_tensorrt)]
fn infer_gtcrn(
    engine: &mut NativeGtcrnEngine,
    mix: &[f32],
    conv: &mut [f32],
    tra: &mut [f32],
    inter: &mut [f32],
    enh: &mut [f32],
) -> Result<()> {
    let mut message = MessageBuffer::new();
    let status = unsafe {
        ffi::vc_rs_trt_gtcrn_infer(
            engine.handle.as_ptr(),
            mix.as_ptr(),
            mix.len(),
            conv.as_mut_ptr(),
            conv.len(),
            tra.as_mut_ptr(),
            tra.len(),
            inter.as_mut_ptr(),
            inter.len(),
            enh.as_mut_ptr(),
            enh.len(),
            message.as_mut_ptr(),
            message.len(),
        )
    };
    if status != 0 {
        bail!("native TensorRT GTCRN inference failed: {}", message.text());
    }
    Ok(())
}

#[cfg(not(native_tensorrt))]
fn infer_gtcrn(
    _engine: &mut NativeGtcrnEngine,
    _mix: &[f32],
    _conv: &mut [f32],
    _tra: &mut [f32],
    _inter: &mut [f32],
    _enh: &mut [f32],
) -> Result<()> {
    bail!("native TensorRT GTCRN inference is unavailable in this binary")
}

#[cfg(native_tensorrt)]
fn path_cstring(path: &Path, label: &str) -> Result<CString> {
    CString::new(path.to_string_lossy().as_bytes())
        .with_context(|| format!("{label} contains an interior NUL byte"))
}

#[cfg(native_tensorrt)]
struct MessageBuffer {
    data: Vec<c_char>,
}

#[cfg(native_tensorrt)]
impl MessageBuffer {
    fn new() -> Self {
        Self {
            data: vec![0; 64 * 1024],
        }
    }

    fn as_mut_ptr(&mut self) -> *mut c_char {
        self.data.as_mut_ptr()
    }

    fn len(&self) -> usize {
        self.data.len()
    }

    fn text(&self) -> String {
        let nul = self
            .data
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.data.len());
        let bytes = self.data[..nul]
            .iter()
            .map(|&b| b as u8)
            .collect::<Vec<_>>();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(all(test, native_tensorrt, windows))]
mod tests {
    use super::*;

    // The test binary statically links vc-core, so the module containing this
    // code IS the test exe — its module dir must equal the exe dir. This proves
    // the GetModuleHandleExW/GetModuleFileNameW FFI returns a real, correct path
    // (the property the packaged-plugin discovery relies on).
    #[test]
    fn module_dir_matches_exe_dir_for_static_binary() {
        let module_dir = current_module_dir().expect("module dir should resolve");
        let exe_dir = std::env::current_exe()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        assert_eq!(module_dir, exe_dir);
    }

    // The bundled helper must be the first candidate so a packaged plugin finds
    // its co-located builder before any workspace/dev fallback.
    #[test]
    fn builder_candidates_lead_with_module_dir() {
        let candidates = tensor_rt_builder_candidates().unwrap();
        let module_dir = current_module_dir().expect("module dir should resolve");
        assert_eq!(
            candidates.first(),
            Some(&module_dir.join("vc-tensorrt-builder.exe"))
        );
    }

    #[test]
    #[ignore = "requires NVIDIA CUDA/TensorRT SDK and vc-tensorrt-builder"]
    fn native_tensorrt_defers_capture_until_complete_inputs() {
        use crate::model_rvc::tests::{legacy_streaming_tiny, with_temp_model, TinyPhaseOutput};
        use crate::model_rvc::time_state::{RvcTimeState, StreamParams};

        let bytes = legacy_streaming_tiny(TinyPhaseOutput::PerSample);
        with_temp_model("native-staged-inputs", &bytes, |path| {
            const FRAMES: usize = 4;
            let names = super::super::inspect::inspect_rvc_model(path)
                .unwrap()
                .io_names;
            let profile = TensorRtSessionProfile::rvc(FRAMES, 768, &names, Some(400))
                .with_model_cache_key(tensor_rt_model_cache_key(path).unwrap());
            let scalars = [
                (names.p_len.as_str(), &[1usize][..]),
                (names.sid.as_str(), &[1usize][..]),
                (names.phase_in.as_deref().unwrap(), &[1usize, 1, 1][..]),
            ];
            let load_profile = profile_with_scalars(&profile, &scalars);
            let engine_path = ensure_native_engine(path, &profile, &load_profile).unwrap();
            let c_path = path_cstring(&engine_path, "test engine").unwrap();
            let c_profile = CString::new(load_profile).unwrap();
            let c_output = CString::new(names.audio.as_str()).unwrap();
            let mut message = MessageBuffer::new();
            let handle = unsafe {
                ffi::vc_rs_trt_engine_create(
                    c_path.as_ptr(),
                    c_profile.as_ptr(),
                    c_output.as_ptr(),
                    1,
                    0,
                    message.as_mut_ptr(),
                    message.len(),
                )
            };
            let handle = std::ptr::NonNull::new(handle).expect("tiny engine loads");
            assert!(message
                .text()
                .contains("CUDA graph capture deferred until first inference"));
            assert!(
                !message.text().contains("CUDA graph enabled"),
                "creation must not enqueue: {}",
                message.text()
            );
            let mut engine = NativeRvcEngine {
                handle,
                frames: NonZeroUsize::new(FRAMES).unwrap(),
                channels: NonZeroUsize::new(768).unwrap(),
                output_len: engine_output_len(handle).unwrap(),
                input_names: native_rvc_input_names(&names).unwrap(),
                rnd: native_rvc_rnd(&names).unwrap(),
                stream: native_rvc_stream(&names, &profile).unwrap(),
                phase_fallback_warned: false,
            };
            let phone = vec![0.25_f32; FRAMES * 768];
            let pitch = vec![100_i64; FRAMES];
            let pitchf = vec![113.0_f32; FRAMES];
            let rnd = vec![0.25_f32; FRAMES * 8];
            // Bypass Rust's required-input checks to exercise the FFI staging
            // guard itself. A rejected call must neither capture nor poison the
            // engine: the next complete inference must still work.
            let reject_missing_stream_inputs = |engine: &NativeRvcEngine| {
                let mut output = vec![0.0; engine.output_len.get()];
                let mut message = MessageBuffer::new();
                let status = unsafe {
                    ffi::vc_rs_trt_rvc_infer(
                        engine.handle.as_ptr(),
                        engine.input_names.feats.as_ptr(),
                        engine.input_names.p_len.as_ptr(),
                        engine.input_names.pitch.as_ref().unwrap().as_ptr(),
                        engine.input_names.pitchf.as_ref().unwrap().as_ptr(),
                        engine.input_names.sid.as_ptr(),
                        engine.rnd.as_ref().unwrap().name.as_ptr(),
                        rnd.as_ptr(),
                        rnd.len(),
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        phone.as_ptr(),
                        phone.len(),
                        FRAMES,
                        pitch.as_ptr(),
                        pitch.len(),
                        pitchf.as_ptr(),
                        pitchf.len(),
                        0,
                        output.as_mut_ptr(),
                        output.len(),
                        message.as_mut_ptr(),
                        message.len(),
                    )
                };
                assert_ne!(status, 0);
                assert!(
                    message.text().contains("was not supplied"),
                    "{}",
                    message.text()
                );
                assert!(!message.text().contains("CUDA graph enabled"));
            };
            reject_missing_stream_inputs(&engine);
            let mut state = RvcTimeState::new(
                None,
                Some(StreamParams {
                    frame_hop: 400,
                    sample_rate: 40_000,
                    ..StreamParams::default()
                }),
            );
            assert!(engine.stream.as_ref().unwrap().phase_out_name.is_some());
            let mut previous = None;
            for call in 0..3 {
                state.roll(2, FRAMES);
                let phase_in = state.phase_in().unwrap();
                let noise: Vec<f32> = (0..FRAMES * 400)
                    .map(|i| ((i + call * 37) as f32 * 0.13).sin() * 0.7)
                    .collect();
                let mut phase = vec![0.9; FRAMES * 400];
                let started = std::time::Instant::now();
                let audio = engine
                    .infer(
                        &phone,
                        Some(&pitch),
                        Some(&pitchf),
                        0,
                        Some(&rnd),
                        Some(&noise),
                        state.phase_inputs(),
                        Some(&mut phase),
                    )
                    .unwrap();
                eprintln!(
                    "native staged-input smoke call={call} elapsed_us={}",
                    started.elapsed().as_micros()
                );
                assert_eq!(audio.len(), FRAMES * 400);
                assert!(audio.iter().chain(&phase).all(|value| value.is_finite()));
                assert!(audio.iter().any(|value| *value != 0.0));
                // Some native plans leave the auxiliary trace unwritten. Keep
                // this staging/capture regression aligned with infer_rvc and
                // tests.rs's legacy-streaming check: a discarded trace must
                // select the shared CPU carry, never stale phase or no advance.
                if phase.is_empty() {
                    assert!(engine.phase_fallback_warned);
                    assert!(!state.set_phase_from_output(&phase));
                    state.advance_phase(&pitchf);
                    eprintln!("native staged-input CPU phase carry call={call}");
                } else {
                    assert_eq!(phase.len(), FRAMES * 400);
                    for index in [0, 799, 1599] {
                        let expected =
                            (phase_in + 113.0 * (index + 1) as f32 / 40_000.0).rem_euclid(1.0);
                        let delta = (phase[index] - expected).abs().rem_euclid(1.0);
                        assert!(
                            delta.min(1.0 - delta) < 1e-5,
                            "native phase trace call={call} index={index}: {} vs {expected}",
                            phase[index]
                        );
                    }
                    assert!(state.set_phase_from_output(&phase));
                }
                let expected_carry = ((call + 1) as f32 * 113.0 * 800.0 / 40_000.0).rem_euclid(1.0);
                let delta = (state.phase_in().unwrap() - expected_carry)
                    .abs()
                    .rem_euclid(1.0);
                assert!(delta.min(1.0 - delta) < 1e-5);
                if let Some(previous) = previous {
                    assert_ne!(audio, previous, "later inputs must update");
                }
                previous = Some(audio);
                // A failed call after capture/replay must also leave the next
                // complete inference usable, not just reject stale inputs.
                reject_missing_stream_inputs(&engine);
            }
        });
    }
}

#[cfg(test)]
mod streaming_input_tests {
    use super::*;

    #[test]
    fn legacy_phase_outputs_keep_native_nsf_and_phase_inputs() {
        for phase_name in [None, Some("phase_out"), Some("streaming_nsf_phase")] {
            let mut names = RvcIoNames::canonical();
            names.nsf_noise = Some("nsf_noise".into());
            names.phase_in = Some("phase_in".into());
            names.phase_out = phase_name.map(String::from);
            let profile = TensorRtSessionProfile::rvc(4, 768, &names, Some(400));
            let stream = native_rvc_stream(&names, &profile).unwrap().unwrap();
            assert_eq!(stream.nsf_name.to_str().unwrap(), "nsf_noise");
            assert_eq!(stream.phase_name.to_str().unwrap(), "phase_in");
            assert_eq!(stream.audio_len.get(), 1600);
            assert_eq!(stream.noise_len.get(), 1600);
            assert_eq!(stream.phase_channels, 1);
            assert_eq!(
                stream
                    .phase_out_name
                    .as_ref()
                    .map(|name| name.to_str().unwrap()),
                phase_name.filter(|name| *name == "streaming_nsf_phase")
            );
        }
    }

    #[test]
    fn rejects_partial_native_streaming_inputs() {
        let mut names = RvcIoNames::canonical();
        names.nsf_noise = Some("nsf_noise".into());
        let profile = TensorRtSessionProfile::rvc(4, 768, &names, Some(400));
        assert!(native_rvc_stream(&names, &profile).is_err());
    }

    #[test]
    fn nonfinite_native_trace_uses_cpu_carry_without_reallocating() {
        use crate::model_rvc::time_state::{RvcTimeState, StreamParams};
        let mut state = RvcTimeState::new(
            None,
            Some(StreamParams {
                frame_hop: 400,
                sample_rate: 40_000,
                ..StreamParams::default()
            }),
        );
        let mut trace = vec![f32::NAN; 1600];
        let capacity = trace.capacity();
        for (call, invalid) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
            .into_iter()
            .enumerate()
        {
            state.roll(2, 4);
            trace.resize(1600, 0.0);
            trace[799] = invalid;
            assert!(discard_nonfinite_phase_trace(&mut trace));
            assert!(trace.is_empty());
            assert_eq!(trace.capacity(), capacity);
            assert!(!state.set_phase_from_output(&trace));
            state.advance_phase(&[113.0; 4]);
            assert!((state.phase_in().unwrap() - 0.26 * (call + 1) as f32).abs() < 1e-6);
        }
        trace.extend_from_slice(&[0.1, 0.2, 0.3]);
        assert!(!discard_nonfinite_phase_trace(&mut trace));
        assert_eq!(trace, [0.1, 0.2, 0.3]);
    }
}

#[cfg(test)]
mod cache_version_tests {
    use super::*;

    fn scratch_dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "vc-rs-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn build_revision_excludes_previous_plans_without_removing_them() {
        let root = scratch_dir("native-revision");
        let sdk = root.join("native-trt-11.2.1.2");
        let profile = TensorRtSessionProfile::single_input(ModelRole::ContentVec, "audio", 320)
            .with_model_cache_key("fixture");
        let prior = profile
            .cache_dir_from_root(&sdk)
            .unwrap()
            .join("native.engine");
        let prior_revision = profile
            .cache_dir_from_root(&sdk.join("build-v1"))
            .unwrap()
            .join("native.engine");
        for path in [&prior, &prior_revision] {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"old plan").unwrap();
        }
        let current = profile
            .cache_dir_from_root(&native_cache_root_for_version(&root, "11.2.1.2"))
            .unwrap()
            .join("native.engine");
        assert!(!current.exists());
        ensure_native_engine_with_builder(&current, &root.join("device-0"), |path| {
            std::fs::write(path, b"new serialized plan")?;
            Ok(())
        })
        .unwrap();
        assert_eq!(std::fs::read(current).unwrap(), b"new serialized plan");
        for path in [&prior, &prior_revision] {
            assert_eq!(std::fs::read(path).unwrap(), b"old plan");
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn concurrent_profile_requests_build_once_after_lock_recheck() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc, Arc,
        };
        let root = scratch_dir("native-build-once");
        let device = root.join("device-0");
        let path = root.join("profile/native.engine");
        let calls = Arc::new(AtomicUsize::new(0));
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let first_path = path.clone();
        let first_device = device.clone();
        let first_calls = calls.clone();
        let first = std::thread::spawn(move || {
            ensure_native_engine_with_builder(&first_path, &first_device, |path| {
                first_calls.fetch_add(1, Ordering::SeqCst);
                started_tx.send(()).unwrap();
                release_rx
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .unwrap();
                std::fs::write(path, b"first plan")?;
                Ok(())
            })
            .unwrap()
        });
        started_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        let (attempt_tx, attempt_rx) = mpsc::channel();
        let second_path = path.clone();
        let second_device = device.clone();
        let second_calls = calls.clone();
        let second = std::thread::spawn(move || {
            attempt_tx.send(()).unwrap();
            ensure_native_engine_with_builder(&second_path, &second_device, |path| {
                second_calls.fetch_add(1, Ordering::SeqCst);
                std::fs::write(path, b"duplicate plan")?;
                Ok(())
            })
            .unwrap()
        });
        attempt_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        release_tx.send(()).unwrap();
        first.join().unwrap();
        second.join().unwrap();
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "waiter must recheck the completed profile"
        );
        assert_eq!(std::fs::read(path).unwrap(), b"first plan");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    #[ignore = "subprocess helper for native_device_lock_blocks_processes"]
    fn native_build_lock_child_process() {
        let Some(root) = std::env::var_os("VC_RS_TEST_NATIVE_LOCK_ROOT") else {
            return;
        };
        let root = PathBuf::from(root);
        std::fs::write(root.join("child-started"), b"started").unwrap();
        let _guard = lock_native_device_build(&root).unwrap();
        std::fs::write(root.join("child-acquired"), b"acquired").unwrap();
        // Bypass Rust destructors to verify process exit releases the OS lock.
        std::process::exit(0);
    }

    #[test]
    fn native_device_lock_blocks_processes_and_releases_on_exit() {
        let root = scratch_dir("native-process-lock");
        let guard = lock_native_device_build(&root).unwrap();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "model_rvc::native_tensorrt::cache_version_tests::native_build_lock_child_process",
                "--ignored",
                "--test-threads=1",
            ])
            .env("VC_RS_TEST_NATIVE_LOCK_ROOT", &root)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !root.join("child-started").exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "child failed to start"
            );
            assert!(
                child.try_wait().unwrap().is_none(),
                "child exited before acquiring lock"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(
            !root.join("child-acquired").exists(),
            "other process must block while model build holds the lock"
        );
        drop(guard);
        assert!(child.wait().unwrap().success());
        assert!(root.join("child-acquired").exists());
        let final_guard = lock_native_device_build(&root).unwrap();
        drop(final_guard);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn sdk_upgrade_does_not_reuse_or_overwrite_previous_engines() {
        let root = std::env::temp_dir().join(format!(
            "vc-rs-native-cache-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let profile = TensorRtSessionProfile::single_input(ModelRole::ContentVec, "audio", 24_000)
            .with_model_cache_key("model")
            .with_gpu_device_id(2);
        let path_for = |version: &str| {
            profile
                .cache_dir_from_root(&native_cache_root_for_version(&root, version))
                .unwrap()
                .join("native.engine")
        };
        let legacy = profile
            .cache_dir_from_root(&root)
            .unwrap()
            .join("native.engine");
        let old = path_for("11.1.0.106");
        let new = path_for("11.2.1.2");
        for path in [&legacy, &old] {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"old engine").unwrap();
        }
        assert!(!new.exists(), "an SDK upgrade must be a cache miss");
        std::fs::create_dir_all(new.parent().unwrap()).unwrap();
        std::fs::write(&new, b"new engine").unwrap();
        assert!(path_for("11.2.1.2").metadata().unwrap().len() > 0);
        assert!(!path_for("11.2.1.3").exists(), "build numbers matter too");
        for path in [&legacy, &old] {
            assert_eq!(std::fs::read(path).unwrap(), b"old engine");
        }
        std::fs::remove_dir_all(root).unwrap();
    }
}
