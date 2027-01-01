use std::path::Path;

use anyhow::Result;
use tracing::info;

use super::onnx_meta::{read_model_io, RvcIoNames, StreamFormat};

/// Read descriptive metadata without creating a provider or inference session.
/// Call from a background worker: the protobuf reader reads the model file.
pub fn read_model_metadata(path: &Path) -> Result<ModelMetadata> {
    let io = read_model_io(path)?;
    Ok(ModelMetadata {
        sample_rate: io.rvc_sample_rate(),
        properties: io.metadata,
    })
}

/// File-declared properties; absent values must not be treated as runtime defaults.
pub struct ModelMetadata {
    pub sample_rate: Option<u32>,
    pub properties: Vec<(String, String)>,
}

/// Structural validation without constructing an inference session. Used for
/// user-supplied support files during setup; role compatibility is still checked
/// by the shared pipeline when preview starts.
pub fn validate_onnx_model(path: &Path) -> Result<()> {
    let io = read_model_io(path)?;
    anyhow::ensure!(
        !io.inputs.is_empty() && !io.outputs.is_empty(),
        "ONNX model has no inputs or outputs"
    );
    Ok(())
}

#[cfg(feature = "ort")]
use super::sessions::{describe_value_type, load_session};
#[cfg(feature = "ort")]
use super::tensorrt::{ModelRole, TensorRtRunMode, TensorRtSessionPurpose};
#[cfg(feature = "ort")]
use crate::Provider;

/// CLI `inspect` command: prints a model's full I/O and metadata via ONNX
/// Runtime. The TensorRT-only build (no `ort`) falls back to the provider-neutral
/// `onnx_meta` reader below, which reports the same I/O and metadata without a
/// session.
#[cfg(feature = "ort")]
pub fn inspect_model(path: &Path) -> Result<()> {
    // Inspect is a structural ONNX query, so keep it CPU-only and provider-neutral.
    // CUDA/TensorRT load validation belongs to `run`/`wav`, where chunk-derived
    // fixed-shape profiles are available.
    let session = load_session(
        path,
        Provider::Cpu,
        ModelRole::Inspect,
        None,
        TensorRtRunMode::PinnedCpu,
        TensorRtSessionPurpose::Main,
        // CPU inspect never uses the NvTensorRtRtx runtime cache.
        false,
    )?;
    println!("Model: {}", path.display());
    println!("Inputs:");
    for input in session.inputs() {
        println!("  {}: {}", input.name(), describe_value_type(input.dtype()));
    }
    println!("Outputs:");
    for output in session.outputs() {
        println!(
            "  {}: {}",
            output.name(),
            describe_value_type(output.dtype())
        );
    }
    if let Some(opset) = session.opset_for_domain("") {
        println!("Opset version: {opset}");
    } else {
        // rc.13 represents a missing domain/opset as None. Metadata absence
        // must not discard the useful I/O report for an otherwise valid model.
        println!("Opset version: unavailable");
    }
    if let Ok(metadata) = session.metadata() {
        println!("Metadata:");
        if let Some(name) = metadata.name() {
            println!("  name: {name}");
        }
        if let Some(producer) = metadata.producer() {
            println!("  producer: {producer}");
        }
        if let Some(description) = metadata.description() {
            println!("  description: {description}");
        }
        if let Some(domain) = metadata.domain() {
            println!("  domain: {domain}");
        }
        if let Some(graph_description) = metadata.graph_description() {
            println!("  graph_description: {graph_description}");
        }
        if let Some(version) = metadata.version() {
            println!("  version: {version}");
        }
        for key in metadata.custom_keys()? {
            if let Some(value) = metadata.custom(&key) {
                println!("  {key}: {value}");
            }
        }
    }
    Ok(())
}

/// `ort`-free fallback for the TensorRT-only build: read the structural I/O and
/// `metadata_props` directly from the ONNX protobuf (`onnx_meta`) instead of
/// opening an ORT session. Shapes and metadata are reported; ORT-only extras
/// (opset version, the producer/domain header fields) are not available here.
#[cfg(not(feature = "ort"))]
pub fn inspect_model(path: &Path) -> Result<()> {
    let io = read_model_io(path)?;
    println!("Model: {}", path.display());
    println!("Inputs:");
    for input in &io.inputs {
        println!("  {}: {}", input.name, describe_tensor(input));
    }
    println!("Outputs:");
    for output in &io.outputs {
        println!("  {}: {}", output.name, describe_tensor(output));
    }
    if !io.metadata.is_empty() {
        println!("Metadata:");
        for (key, value) in &io.metadata {
            println!("  {key}: {value}");
        }
    }
    Ok(())
}

/// Human-readable element type + shape for the `ort`-free inspect fallback.
/// `dim_value` 0 marks a symbolic axis (`onnx_meta` collapses `dim_param` to 0).
#[cfg(not(feature = "ort"))]
fn describe_tensor(tensor: &super::onnx_meta::TensorInfo) -> String {
    // ONNX TensorProto.DataType: only the types RVC models use are named.
    let elem = match tensor.elem_type {
        1 => "float32".to_string(),
        7 => "int64".to_string(),
        9 => "bool".to_string(),
        10 => "float16".to_string(),
        11 => "float64".to_string(),
        other => format!("elem_type={other}"),
    };
    let dims: Vec<String> = tensor
        .dims
        .iter()
        .map(|dim| {
            if *dim > 0 {
                dim.to_string()
            } else {
                "?".to_string()
            }
        })
        .collect();
    format!("{elem}[{}]", dims.join(", "))
}

pub(super) struct RvcModelInfo {
    pub(super) expected_feat_channels: i64,
    /// Generator I/O names resolved to this model's export convention; threaded
    /// to every binding site so vcclient, RVC WebUI, and third-party converter
    /// exports all load.
    pub(super) io_names: RvcIoNames,
    /// Whether this model requires F0 guidance (`pitch`/`pitchf` inputs and RMVPE).
    pub(super) has_pitch: bool,
    /// The model's native audio sample rate from metadata `samplingRate`, when
    /// recorded. `None` means unknown; the pipeline falls back to the default
    /// `RVC_SAMPLE_RATE`. Threaded so the convert/output windows are sized at the
    /// model's real rate (e.g. 32 kHz) instead of the hardcoded 48 kHz.
    pub(super) rvc_sample_rate: Option<u32>,
    /// Streaming-export descriptor (NSF phase / `nsf_noise` contract), or `None`
    /// for a conventional RVC export. Drives the streaming time state.
    pub(super) stream: Option<StreamFormat>,
}

/// Public summary of a validated RVC ONNX model, returned without loading a
/// GPU runtime. Call from a background worker: the protobuf reader reads the
/// full model file.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RvcModelInspection {
    pub has_pitch: bool,
    pub expected_feat_channels: i64,
    pub sample_rate: Option<u32>,
}

pub(super) fn inspect_contentvec_input_name(
    path: &Path,
    expected_channels: i64,
    requested_output: Option<&str>,
) -> Result<String> {
    let io = read_model_io(path)?;
    let input_name = io.single_input_name()?.to_string();
    let output_name = io.select_embedder_output(expected_channels, requested_output)?;
    info!(
        "inspected ContentVec model for fixed profile: {} input={} output={}",
        path.display(),
        input_name,
        output_name
    );
    Ok(input_name)
}

pub(super) fn inspect_rvc_model(path: &Path) -> Result<RvcModelInfo> {
    let io = read_model_io(path)?;
    let io_names = io.resolve_rvc_io_names()?;
    let expected_feat_channels = io.feat_channels(&io_names.feats)?;
    let rvc_sample_rate = io.rvc_sample_rate();
    let stream = io.stream_format()?;
    let has_pitch = io_names.has_pitch;
    let rnd_desc = io_names
        .rnd
        .as_ref()
        .map(|rnd| format!("{}[1,{},frames]", rnd.name, rnd.channels))
        .unwrap_or_else(|| "none".to_string());
    let pitch_desc = if has_pitch {
        format!(
            "pitch={},pitchf={}",
            io_names.pitch.as_deref().unwrap_or("none"),
            io_names.pitchf.as_deref().unwrap_or("none")
        )
    } else {
        "disabled".to_string()
    };
    let stream_desc = stream
        .as_ref()
        .map(|stream| {
            format!(
                "v{} frame_hop={} sample_rate={}",
                stream.version, stream.frame_hop, stream.sample_rate
            )
        })
        .unwrap_or_else(|| "none".to_string());
    info!(
        "inspected RVC model: {} inputs=[{},{},{}] pitch={} rnd={} output={} feat_channels={} sample_rate={} stream={}",
        path.display(),
        io_names.feats,
        io_names.p_len,
        io_names.sid,
        pitch_desc,
        rnd_desc,
        io_names.audio,
        expected_feat_channels,
        rvc_sample_rate
            .map(|rate| rate.to_string())
            .unwrap_or_else(|| "default".to_string()),
        stream_desc
    );
    Ok(RvcModelInfo {
        expected_feat_channels,
        io_names,
        has_pitch,
        rvc_sample_rate,
        stream,
    })
}

/// Structural preflight for model pickers and capability queries, without
/// loading a GPU runtime. Call on a worker: the shared inspector reads the
/// entire ONNX file.
pub fn inspect_rvc_model_info(path: &Path) -> Result<RvcModelInspection> {
    let info = inspect_rvc_model(path)?;
    Ok(RvcModelInspection {
        has_pitch: info.has_pitch,
        expected_feat_channels: info.expected_feat_channels,
        sample_rate: info.rvc_sample_rate,
    })
}

/// Structural preflight for model pickers, without loading a GPU runtime.
/// Call on a worker: the shared inspector reads the entire ONNX file. Success
/// establishes the RVC contract, not provider compatibility or successful audio.
pub fn validate_rvc_model(path: &Path) -> Result<()> {
    inspect_rvc_model(path).map(|_| ())
}
