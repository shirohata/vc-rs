use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::Provider;

/// Exercise a locally supplied embedder through the same loader used by every
/// frontend. This checks runtime I/O, not training compatibility or audio quality.
#[cfg(any(feature = "windowsml", feature = "tensorrt"))]
#[test]
#[ignore = "requires VC_RS_DIAG_EMBEDDER and an installed explicitly selected backend"]
fn embedder_package_runtime_diagnostic() {
    use super::feature::FeatureTensor;
    use super::sessions::HubertEmbedderSession;
    let path = PathBuf::from(std::env::var_os("VC_RS_DIAG_EMBEDDER").expect("VC_RS_DIAG_EMBEDDER"));
    let provider_name =
        std::env::var("VC_RS_DIAG_EMBEDDER_PROVIDER").expect("VC_RS_DIAG_EMBEDDER_PROVIDER");
    let provider = Provider::from_name(&provider_name).expect("known provider");
    assert!(provider.available_in_build());
    let output = std::env::var("VC_RS_DIAG_EMBEDDER_OUTPUT").unwrap_or_else(|_| "unit12".into());
    let channels = match output.as_str() {
        "unit9" => 256,
        "unit12" => 768,
        _ => panic!("unit9/unit12 required"),
    };
    const SAMPLES: usize = 11520;
    let input_name =
        super::inspect::inspect_contentvec_input_name(&path, channels, Some(&output)).unwrap();
    let mut session = HubertEmbedderSession::load(
        &path,
        provider,
        channels,
        Some(&output),
        Some(
            super::tensorrt::TensorRtSessionProfile::single_input(
                super::tensorrt::ModelRole::ContentVec,
                input_name,
                SAMPLES,
            )
            .with_model_cache_key(super::tensorrt::tensor_rt_model_cache_key(&path).unwrap()),
        ),
        super::tensorrt::TensorRtRunMode::PinnedCpu,
        super::tensorrt::TensorRtSessionPurpose::Main,
    )
    .unwrap();
    let mut features = FeatureTensor::default();
    for frequency in [0.0f32, 220.0] {
        let signal: Vec<_> = (0..SAMPLES)
            .map(|i| (std::f32::consts::TAU * frequency * i as f32 / 16000.0).sin() * 0.1)
            .collect();
        session.extract_into(&signal, &mut features).unwrap();
        assert_eq!(
            features.shape,
            [1, ((SAMPLES - 400) / 320 + 1) as i64, channels]
        );
        assert_eq!(
            features.data.len(),
            features.shape.iter().product::<i64>() as usize
        );
        assert!(features.data.iter().all(|v| v.is_finite()));
        eprintln!(
            "provider={provider_name} output={output} input_hz={frequency} shape={:?} finite=true",
            features.shape
        );
    }
}

#[cfg(all(windows, feature = "windowsml"))]
#[test]
#[ignore = "requires VC_RS_DIAG_EMBEDDER, VC_RS_DIAG_F0 and OpenVINO GPU"]
fn openvino_support_model_diagnostic() {
    use super::feature::FeatureTensor;
    use super::sessions::{HubertEmbedderSession, RmvpePitchSession};
    use super::tensorrt::TensorRtSessionPurpose;
    let embedder_path = PathBuf::from(std::env::var_os("VC_RS_DIAG_EMBEDDER").unwrap());
    let f0_path = PathBuf::from(std::env::var_os("VC_RS_DIAG_F0").unwrap());
    let mut reference = Vec::new();
    for provider in [Provider::WindowsMlCpu, Provider::WindowsMlOpenVinoGpu] {
        let input_name =
            super::inspect::inspect_contentvec_input_name(&embedder_path, 768, None).unwrap();
        let mut embedder = HubertEmbedderSession::load(
            &embedder_path,
            provider,
            768,
            None,
            Some(TensorRtSessionProfile::single_input(
                ModelRole::ContentVec,
                input_name,
                11520,
            )),
            TensorRtRunMode::PinnedCpu,
            TensorRtSessionPurpose::Main,
        )
        .unwrap();
        if provider == Provider::WindowsMlOpenVinoGpu {
            let ort::value::ValueType::Tensor { shape, .. } = embedder.session.inputs()[0].dtype()
            else {
                panic!("ContentVec tensor input required");
            };
            assert_eq!(&shape[..], &[1, 11520]);
            let mut ignored_output = FeatureTensor::default();
            assert!(embedder
                .extract_into(&[0.0; 320], &mut ignored_output)
                .is_err());
        }
        let mut pitch = RmvpePitchSession::load(
            &f0_path,
            provider,
            None,
            TensorRtRunMode::PinnedCpu,
            TensorRtSessionPurpose::Main,
        )
        .unwrap();
        if provider == Provider::WindowsMlOpenVinoGpu {
            assert_eq!(pitch.provider, Provider::WindowsMlOpenVinoCpu);
        }
        // Identical harmonic inputs isolate the support models from joining,
        // microphone I/O and RVC source-noise/phase state.
        for (index, frequency) in [0.0f32, 160.0, 220.0].into_iter().enumerate() {
            let signal: Vec<f32> = (0..11520)
                .map(|i| {
                    let phase = std::f32::consts::TAU * frequency * i as f32 / 16000.0;
                    0.15 * (phase.sin() + 0.4 * (2.0 * phase).sin() + 0.2 * (3.0 * phase).sin())
                })
                .collect();
            let mut features = FeatureTensor::default();
            embedder.extract_into(&signal, &mut features).unwrap();
            let f0 = pitch.extract(&signal[1440..], 0.0, 0.3).unwrap().to_vec();
            assert!(features.data.iter().chain(&f0).all(|v| v.is_finite()));
            if provider == Provider::WindowsMlCpu {
                reference.push((features, f0));
            } else {
                let (ref_features, ref_f0) = &reference[index];
                assert_eq!(features.shape, ref_features.shape);
                assert_eq!(f0.len(), ref_f0.len());
                let energy: f64 = ref_features
                    .data
                    .iter()
                    .map(|&v| f64::from(v).powi(2))
                    .sum();
                let error: f64 = features
                    .data
                    .iter()
                    .zip(&ref_features.data)
                    .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                    .sum();
                let pitch_diff = f0
                    .iter()
                    .zip(ref_f0)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "input_hz={frequency} feature_relative_rms={} pitch_max_diff={pitch_diff}",
                    (error / energy.max(1e-30)).sqrt()
                );
                assert!((error / energy.max(1e-30)).sqrt() < 1e-3);
                assert!(
                    pitch_diff < 1e-3,
                    "incorrect RMVPE pitch for {frequency} Hz: {pitch_diff}"
                );
            }
        }
    }
}

use super::onnx_meta::RvcIoNames;
use super::pitch::{
    align_pitchf_to_features, center_crop_pitchf_to_features, pitchf_tail_for_output,
};
use super::shape::{
    aligned_rvc_input_len, extra_convert_samples_from_ms, keep_tail_in_place,
    onnx_silence_front_feature_frames, output_len_from_convert_size, rmvpe_model_input_samples_16k,
    rmvpe_model_input_samples_for_context_16k, tensor_rt_model_input_samples_16k,
    EMBEDDER_SAMPLE_RATE, RVC_SAMPLE_RATE,
};
use super::stream::{RvcStreamState, VOLUME_DECAY};
use super::tensorrt::{
    format_usize_shape, i64_shape_to_usize, tensor_rt_benchmark_profile, tensor_rt_cache_key,
    tensor_rt_cache_root_from_override, tensor_rt_model_cache_key, tensor_rt_model_file_hash,
    tensor_rt_sanitize_cache_component, validate_tensorrt_input_shape, ModelRole, TensorRtRunMode,
    TensorRtSessionProfile,
};

fn tensor_rt_temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("vc-rs-{name}-{}-{nanos}", std::process::id()))
}

#[test]
fn parses_cuda_graph_env_as_opt_in() {
    assert_eq!(
        TensorRtRunMode::parse_cuda_env(None),
        TensorRtRunMode::DeviceIo
    );
    assert_eq!(
        TensorRtRunMode::parse_cuda_env(Some("")),
        TensorRtRunMode::DeviceIo
    );
    assert_eq!(
        TensorRtRunMode::parse_cuda_env(Some("0")),
        TensorRtRunMode::DeviceIo
    );
    assert_eq!(
        TensorRtRunMode::parse_cuda_env(Some("false")),
        TensorRtRunMode::DeviceIo
    );
    assert_eq!(
        TensorRtRunMode::parse_cuda_env(Some("1")),
        TensorRtRunMode::CudaGraph
    );
    assert_eq!(
        TensorRtRunMode::parse_cuda_env(Some("true")),
        TensorRtRunMode::CudaGraph
    );
    assert_eq!(
        TensorRtRunMode::parse_cuda_env(Some("on")),
        TensorRtRunMode::CudaGraph
    );
}

#[test]
fn tensorrt_run_mode_controls_graph_device_io() {
    assert!(TensorRtRunMode::CudaGraph.cuda_graph());
    assert!(TensorRtRunMode::CudaGraph.device_io());
    assert!(!TensorRtRunMode::DeviceIo.cuda_graph());
    assert!(TensorRtRunMode::DeviceIo.device_io());
    assert!(!TensorRtRunMode::PinnedCpu.cuda_graph());
    assert!(!TensorRtRunMode::PinnedCpu.device_io());
    assert!(Provider::TensorRt.is_tensorrt());
    assert!(Provider::Cuda.is_cuda());
    assert!(Provider::WindowsMl.is_windows_ml());
    assert!(Provider::WindowsMlDirectMl.is_windows_ml_directml());
    assert!(Provider::WindowsMlNvTensorRtRtx.is_windows_ml());
    assert!(Provider::WindowsMlOpenVino.is_windows_ml());
    assert!(Provider::WindowsMlQnn.is_windows_ml());
    assert!(Provider::WindowsMlMiGraphX.is_windows_ml());
    assert!(Provider::WindowsMlVitisAi.is_windows_ml());
    assert!(!Provider::WindowsMl.is_cuda());
    assert!(!Provider::WindowsMl.is_tensorrt());
    assert!(!Provider::WindowsMlNvTensorRtRtx.is_tensorrt());
    assert!(!Provider::Cpu.is_tensorrt());
}

#[test]
fn tensorrt_profiles_match_validated_shapes() {
    let contentvec = tensor_rt_benchmark_profile(ModelRole::ContentVec)
        .unwrap()
        .with_model_cache_key("content_vec_500_0123456789abcdef");
    let rmvpe = tensor_rt_benchmark_profile(ModelRole::Rmvpe).unwrap();
    let rvc = tensor_rt_benchmark_profile(ModelRole::Rvc).unwrap();

    assert_eq!(contentvec.profile_shapes, "audio:1x24000");
    assert_eq!(rmvpe.profile_shapes, "waveform:1x24000");
    assert_eq!(rvc.profile_shapes, "feats:1x75x768,pitch:1x75,pitchf:1x75");
    assert_eq!(
        contentvec
            .cache_dir_from_root(Path::new("cache-root"))
            .unwrap(),
        Path::new("cache-root")
            .join("device-0")
            .join("contentvec")
            .join("content_vec_500_0123456789abcdef")
            .join("audio_1x24000")
    );
}

#[test]
fn derives_tensorrt_contentvec_profile_from_default_realtime_chunking() {
    assert_eq!(
        tensor_rt_model_input_samples_16k(960, 48_000, 107, 48_000, 48_000),
        18_240
    );
    assert_eq!(rmvpe_model_input_samples_16k(960, 48_000), 4_960);
    let contentvec = TensorRtSessionProfile::single_input(ModelRole::ContentVec, "audio", 18_240);
    let rmvpe = TensorRtSessionProfile::single_input(ModelRole::Rmvpe, "waveform", 4_960);
    let rvc = TensorRtSessionProfile::rvc(114, 768, &RvcIoNames::canonical(), None);

    assert_eq!(contentvec.profile_shapes, "audio:1x18240");
    assert_eq!(rmvpe.profile_shapes, "waveform:1x4960");
    assert_eq!(
        rvc.profile_shapes,
        "feats:1x114x768,pitch:1x114,pitchf:1x114"
    );
    assert_eq!(
        tensor_rt_cache_key("feats:1x114x768,pitch:1x114,pitchf:1x114"),
        "feats_1x114x768_pitch_1x114_pitchf_1x114"
    );
}

#[test]
fn rmvpe_input_uses_upstream_rvc_bucket_boundaries() {
    assert_eq!(rmvpe_model_input_samples_16k(12_960, 48_000), 4_960);
    assert_eq!(rmvpe_model_input_samples_16k(13_440, 48_000), 10_080);
    assert_eq!(rmvpe_model_input_samples_16k(28_320, 48_000), 10_080);
    assert_eq!(rmvpe_model_input_samples_16k(28_800, 48_000), 15_200);
    assert_eq!(rmvpe_model_input_samples_16k(43_680, 48_000), 15_200);
    assert_eq!(rmvpe_model_input_samples_16k(44_160, 48_000), 20_320);
}

#[test]
fn rmvpe_input_is_capped_to_available_context_without_padding() {
    assert_eq!(
        rmvpe_model_input_samples_for_context_16k(13_440, 48_000, 4_480),
        4_480
    );
    assert_eq!(
        rmvpe_model_input_samples_for_context_16k(13_440, 48_000, 12_000),
        10_080
    );
}

#[test]
fn contentvec_fixed_profile_allows_non_default_input_name() {
    let contentvec =
        TensorRtSessionProfile::single_input(ModelRole::ContentVec, "input_values", 18_240)
            .with_model_cache_key("content_vec_500_0123456789abcdef");

    assert_eq!(contentvec.profile_shapes, "input_values:1x18240");
    assert_eq!(
        contentvec.fixed_input_dims("input_values").unwrap(),
        &[1, 18_240]
    );
    assert!(contentvec.fixed_input_dims("audio").is_err());
    assert_eq!(
        contentvec
            .cache_dir_from_root(Path::new("cache-root"))
            .unwrap(),
        Path::new("cache-root")
            .join("device-0")
            .join("contentvec")
            .join("content_vec_500_0123456789abcdef")
            .join("input_values_1x18240")
    );
}

#[test]
fn tensor_rt_cache_root_override_wins() {
    assert_eq!(
        tensor_rt_cache_root_from_override(Some(OsStr::new("override-cache"))).unwrap(),
        PathBuf::from("override-cache")
    );
}

#[test]
fn tensor_rt_model_cache_key_hashes_file_contents() {
    let dir = tensor_rt_temp_dir("model-cache-key");
    fs::create_dir_all(&dir).unwrap();
    let model_a = dir.join("voice opt.onnx");
    let model_a_copy = dir.join("voice copy.onnx");
    let model_b = dir.join("voice changed.onnx");
    fs::write(&model_a, b"same model bytes").unwrap();
    fs::write(&model_a_copy, b"same model bytes").unwrap();
    fs::write(&model_b, b"different model bytes").unwrap();

    let hash_a = tensor_rt_model_file_hash(&model_a).unwrap();
    let hash_a_copy = tensor_rt_model_file_hash(&model_a_copy).unwrap();
    let hash_b = tensor_rt_model_file_hash(&model_b).unwrap();
    assert_eq!(hash_a, hash_a_copy);
    assert_ne!(hash_a, hash_b);

    let key = tensor_rt_model_cache_key(&model_a).unwrap();
    assert!(key.starts_with("voice_opt_"));
    assert!(key.ends_with(&format!("{hash_a:016x}")));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn tensor_rt_sanitizes_model_cache_components() {
    assert_eq!(
        tensor_rt_sanitize_cache_component("voice opt+v1"),
        "voice_opt_v1"
    );
    assert_eq!(
        tensor_rt_sanitize_cache_component("abc_DEF-01"),
        "abc_DEF_01"
    );
    assert_eq!(tensor_rt_sanitize_cache_component(""), "model");
}

#[test]
fn validates_tensorrt_profile_input_shapes() {
    let contentvec = TensorRtSessionProfile::single_input(ModelRole::ContentVec, "audio", 24_000);
    let rmvpe = TensorRtSessionProfile::single_input(ModelRole::Rmvpe, "waveform", 24_000);
    let rvc = TensorRtSessionProfile::rvc(75, 768, &RvcIoNames::canonical(), None);

    validate_tensorrt_input_shape(Provider::TensorRt, Some(&contentvec), "audio", &[1, 24_000])
        .unwrap();
    validate_tensorrt_input_shape(Provider::TensorRt, Some(&rmvpe), "waveform", &[1, 24_000])
        .unwrap();
    validate_tensorrt_input_shape(Provider::TensorRt, Some(&rvc), "feats", &[1, 75, 768]).unwrap();
    validate_tensorrt_input_shape(Provider::TensorRt, Some(&rvc), "pitch", &[1, 75]).unwrap();
    validate_tensorrt_input_shape(Provider::Cpu, Some(&rvc), "pitch", &[1, 74]).unwrap();

    let err = validate_tensorrt_input_shape(Provider::TensorRt, Some(&rvc), "pitch", &[1, 74])
        .unwrap_err();
    assert!(err
        .to_string()
        .contains("requires input 'pitch' shape 1x75"));
    let err =
        validate_tensorrt_input_shape(Provider::Cuda, Some(&rvc), "pitch", &[1, 74]).unwrap_err();
    assert!(err
        .to_string()
        .contains("requires input 'pitch' shape 1x75"));
    assert_eq!(format_usize_shape(&[1, 75, 768]), "1x75x768");
}

#[test]
fn looks_up_tensorrt_fixed_input_dims_explicitly() {
    let rvc = TensorRtSessionProfile::rvc(113, 768, &RvcIoNames::canonical(), None);

    assert_eq!(rvc.fixed_input_dims("feats").unwrap(), &[1, 113, 768]);
    assert_eq!(rvc.fixed_input_dims("pitchf").unwrap(), &[1, 113]);
    let err = rvc.fixed_input_dims("threshold").unwrap_err();

    assert!(err
        .to_string()
        .contains("does not include input 'threshold'"));
}

#[test]
fn rejects_negative_runtime_output_shape_dims() {
    let err = i64_shape_to_usize(&[1, -1, 768], "contentvec output").unwrap_err();

    assert!(err.to_string().contains("negative or too-large dim -1"));
}

#[test]
fn aligns_pitchf_by_taking_tail_frames() {
    assert_eq!(
        align_pitchf_to_features(&[1.0, 2.0, 3.0, 4.0], 2),
        vec![3.0, 4.0]
    );
}

#[test]
fn keeps_only_requested_output_tail() {
    let mut audio = vec![1, 2, 3, 4, 5];
    keep_tail_in_place(&mut audio, 3);
    assert_eq!(audio, vec![3, 4, 5]);
}

// The RMS-mix reference now reads the 16 kHz rolling buffer (the signal
// ContentVec/F0 see), not the device-rate `audio_buffer`. These unit tests keep
// the matched-rate (16 kHz in == 16 kHz out) tail/pad math by populating
// `audio_16k_buffer` and passing `EMBEDDER_SAMPLE_RATE` — the assertion values
// are unchanged; only the buffer the reference is drawn from moved.
#[test]
fn output_reference_audio_uses_tail_matching_trimmed_output() {
    let mut state = RvcStreamState::new(48_000, None, None);
    state.audio_16k_buffer = (0..8).map(|value| value as f32).collect();
    let mut scratch = Vec::new();

    let reference = state
        .output_reference_audio(EMBEDDER_SAMPLE_RATE, EMBEDDER_SAMPLE_RATE, 5, &mut scratch)
        .unwrap();

    assert_eq!(reference, &[3.0, 4.0, 5.0, 6.0, 7.0]);
}

#[test]
fn output_reference_audio_left_pads_when_history_is_short() {
    let mut state = RvcStreamState::new(48_000, None, None);
    state.audio_16k_buffer = vec![1.0, 2.0];
    let mut scratch = Vec::new();

    let reference = state
        .output_reference_audio(EMBEDDER_SAMPLE_RATE, EMBEDDER_SAMPLE_RATE, 4, &mut scratch)
        .unwrap();

    assert_eq!(reference, &[0.0, 0.0, 1.0, 2.0]);
}

#[test]
fn aligns_pitchf_by_left_padding_short_inputs() {
    assert_eq!(
        align_pitchf_to_features(&[3.0, 4.0], 4),
        vec![0.0, 0.0, 3.0, 4.0]
    );
}

#[test]
fn aligns_realtime_rvc_input_to_16k_hop_samples() {
    assert_eq!(aligned_rvc_input_len(4800, 48_000, 5632), 10560);
}

#[test]
fn derives_output_len_like_reference_pipeline() {
    assert_eq!(
        output_len_from_convert_size(3520, 48_000, 4096, 48_000),
        6465
    );
}

#[test]
fn stream_state_aligns_convert_size_to_16k_hop_samples() {
    let mut state = RvcStreamState::new(48_000, None, None);
    let input = vec![0.0; 24_000];
    let out = state
        .generate_input(&input, 48_000, 1_536, 1_536, 4_096)
        .unwrap();
    assert_eq!(out.convert_size, 29_760);
}

#[test]
fn stream_state_derives_out_size_from_extra_convert_size() {
    let mut state = RvcStreamState::new(48_000, None, None);
    let input = vec![0.0; 24_000];
    let out = state
        .generate_input(&input, 48_000, 1_536, 1_536, 4_096)
        .unwrap();
    assert_eq!(out.out_size, 25_665);
}

#[test]
fn stream_state_zero_pads_initial_buffer() {
    let mut state = RvcStreamState::new(48_000, None, None);
    let out = state
        .generate_input(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 48_000, 0, 0, 4_096)
        .unwrap();
    assert_eq!(state.audio_buffer.len(), out.convert_size);
    assert!(state.audio_buffer[..state.audio_buffer.len() - 6]
        .iter()
        .all(|x| *x == 0.0));
    assert_eq!(
        &state.audio_buffer[state.audio_buffer.len() - 6..],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
}

#[test]
fn stream_state_keeps_16k_history_for_embedder() {
    let mut state = RvcStreamState::new(48_000, None, None);
    let input = vec![0.25; 4_800];

    state.generate_input(&input, 48_000, 0, 0, 0).unwrap();

    assert_eq!(state.audio_buffer.len(), 4_800);
    assert_eq!(state.audio_16k_buffer.len(), 1_600);
    assert!(state
        .audio_16k_buffer
        .iter()
        .any(|sample| sample.abs() > 1e-4));
}

#[test]
fn stream_state_volume_excludes_crossfade_not_sola_search() {
    let mut state = RvcStreamState::new(48_000, None, None);
    let mut input = vec![1.0; 80];
    input.extend(std::iter::repeat_n(0.0, 80));

    let out = state.generate_input(&input, 16_000, 480, 240, 0).unwrap();

    assert!((out.volume - 0.5f32.sqrt()).abs() < 1e-6);
}

#[test]
fn stream_state_volume_keeps_decay_from_previous_chunk() {
    let mut state = RvcStreamState::new(48_000, None, None);
    let loud = vec![1.0; 160];
    let quiet = vec![0.0; 160];

    let first = state.generate_input(&loud, 16_000, 0, 0, 0).unwrap();
    let second = state.generate_input(&quiet, 16_000, 0, 0, 0).unwrap();

    assert!((first.volume - 1.0).abs() < 1e-6);
    assert!((second.volume - VOLUME_DECAY).abs() < 1e-6);
}

#[test]
fn align_pitchf_to_features_uses_tail_for_feature_length() {
    let pitchf = vec![0.0, 10.0, 20.0, 30.0, 40.0];
    assert_eq!(align_pitchf_to_features(&pitchf, 3), vec![20.0, 30.0, 40.0]);
}

#[test]
fn center_crops_pitchf_to_feature_grid() {
    let pitchf: Vec<f32> = (0..183).map(|frame| frame as f32).collect();

    let aligned = center_crop_pitchf_to_features(&pitchf, 180);

    assert_eq!(aligned.len(), 180);
    assert_eq!(aligned[0], 1.0);
    assert_eq!(aligned[179], 180.0);
}

#[test]
fn pitchf_tail_for_output_matches_10ms_output_frames() {
    let pitchf = vec![10.0, 20.0, 30.0, 40.0, 50.0];

    assert_eq!(
        pitchf_tail_for_output(&pitchf, 1_440, RVC_SAMPLE_RATE),
        vec![30.0, 40.0, 50.0]
    );
}

#[test]
fn stream_state_pitch_update_places_rmvpe_tail_window_at_absolute_frame() {
    let mut state = RvcStreamState::new(48_000, None, None);
    state.pitchf_buffer = (0..34).map(|frame| frame as f32).collect();

    state.update_pitchf_from_rmvpe_window(&[100.0, 101.0, 102.0, 103.0], 480);

    assert_eq!(state.pitchf_buffer[2], 2.0);
    assert_eq!(&state.pitchf_buffer[3..7], &[100.0, 101.0, 102.0, 103.0]);
}

#[test]
fn stream_state_pitch_update_drops_center_padded_tail_frame() {
    let mut state = RvcStreamState::new(48_000, None, None);
    state.pitchf_buffer = vec![0.0, 1.0, 2.0];

    state.update_pitchf_from_rmvpe_window(&[10.0, 20.0, 30.0, 40.0], 0);

    assert_eq!(state.pitchf_buffer, vec![10.0, 20.0, 30.0]);
}

#[test]
fn derives_vcclient_onnx_silence_front_feature_offset() {
    assert_eq!(
        onnx_silence_front_feature_frames(4096, 48_000, 200, 48_000),
        6
    );
}

#[test]
fn extra_convert_samples_scale_with_model_sample_rate() {
    // The same convert-context duration is fewer samples at a lower model rate.
    assert_eq!(extra_convert_samples_from_ms(100, 48_000), 4_800);
    assert_eq!(extra_convert_samples_from_ms(100, 40_000), 4_000);
    assert_eq!(extra_convert_samples_from_ms(100, 32_000), 3_200);
}

#[test]
fn out_size_tracks_model_sample_rate() {
    // Run the same device-rate input through models of different native rates.
    // The fix is rate-generic (reads `samplingRate`), not special-cased per rate,
    // so 32 kHz and 40 kHz are both handled like 48 kHz.
    let chunk = vec![0.1f32; 4_800]; // 100 ms at the 48 kHz device rate
    let device_rate = 48_000;

    let run = |rvc_rate: u32| {
        RvcStreamState::new(rvc_rate, None, None)
            .generate_input(
                &chunk,
                device_rate,
                0,
                0,
                extra_convert_samples_from_ms(100, rvc_rate),
            )
            .unwrap()
    };

    let base = run(48_000);
    for rvc_rate in [32_000u32, 40_000] {
        let out = run(rvc_rate);
        // The ContentVec/F0 window lives in the 16 kHz domain (independent of the
        // model output rate), so `convert_size` matches the 48 kHz baseline.
        assert_eq!(
            base.convert_size, out.convert_size,
            "device-rate convert window must not depend on model rate ({rvc_rate} Hz)"
        );
        // `out_size` is in the model's output-rate domain, so it scales by
        // rvc_rate/48000 relative to the 48 kHz baseline.
        assert!(
            out.out_size < base.out_size,
            "{rvc_rate} Hz output window must be shorter than 48 kHz: {} vs {}",
            out.out_size,
            base.out_size
        );
        let expected = base.out_size * rvc_rate as usize / 48_000;
        assert!(
            (out.out_size as i64 - expected as i64).abs() <= 1,
            "{rvc_rate} Hz out_size {} not ~{rvc_rate}/48000 of 48 kHz {} (expected {})",
            out.out_size,
            base.out_size,
            expected
        );
    }
}
#[test]
fn gpu_priority_defaults_to_high() {
    assert_eq!(super::GpuPriority::default(), super::GpuPriority::High);
}

#[test]
fn tensor_rt_cache_is_separated_by_gpu_device_id() {
    let profile = TensorRtSessionProfile::single_input(ModelRole::ContentVec, "audio", 24_000)
        .with_model_cache_key("model")
        .with_gpu_device_id(2);
    assert_eq!(
        profile
            .cache_dir_from_root(Path::new("cache-root"))
            .unwrap(),
        Path::new("cache-root")
            .join("device-2")
            .join("contentvec")
            .join("model")
            .join("audio_1x24000")
    );
}

// =============================================================================
// vc-convert output acceptance
//
// vc-convert (the .pth→.onnx converter) must produce models this crate's
// loaders accept. These tests run its tiny checked-in checkpoint through the
// exact private gatekeepers a user's model passes at load time, and — under
// the `ort` feature — through a real ORT CPU session, porting the streaming
// phase-contract assertions of rvc-onnx-web's streaming-export.spec.ts.
// =============================================================================

fn vc_convert_tiny(mode: vc_convert::ExportMode) -> Vec<u8> {
    let options = vc_convert::ConvertOptions {
        export_mode: mode,
        ..Default::default()
    };
    vc_convert::pth_to_onnx(
        vc_convert::test_fixtures::tiny_v2_f0_pth(),
        &options,
        &mut |_| {},
    )
    .expect("tiny fixture converts")
    .onnx_bytes
}

/// onnx_meta reads from a path, so round-trip through a temp file.
pub(super) fn with_temp_model<T>(name: &str, bytes: &[u8], f: impl FnOnce(&Path) -> T) -> T {
    let dir = tensor_rt_temp_dir(name);
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.onnx");
    fs::write(&path, bytes).unwrap();
    let result = f(&path);
    let _ = fs::remove_dir_all(&dir);
    result
}

#[test]
fn vc_convert_streaming_export_passes_onnx_meta_gatekeepers() {
    let bytes = vc_convert_tiny(vc_convert::ExportMode::Streaming);
    with_temp_model("convert-streaming", &bytes, |path| {
        let io = super::onnx_meta::read_model_io(path).unwrap();

        let names = io.resolve_rvc_io_names().unwrap();
        assert_eq!(names.feats, "phone");
        assert_eq!(names.p_len, "phone_lengths");
        assert_eq!(names.pitch.as_deref(), Some("pitch"));
        assert_eq!(names.pitchf.as_deref(), Some("pitchf"));
        assert!(names.has_pitch);
        assert_eq!(names.sid, "ds");
        assert_eq!(names.audio, "audio");
        let rnd = names.rnd.as_ref().expect("rnd input resolved");
        assert_eq!(rnd.name, "rnd");
        assert_eq!(rnd.channels, 8); // tiny fixture inter_channels
        assert_eq!(names.nsf_noise.as_deref(), Some("nsf_noise"));
        assert_eq!(names.phase_in.as_deref(), Some("phase_in"));
        assert_eq!(names.phase_out.as_deref(), Some("streaming_nsf_phase"));

        io.validate_rvc_metadata(&names).unwrap();
        assert_eq!(io.rvc_sample_rate(), Some(40_000));
        assert_eq!(io.feat_channels(&names.feats).unwrap(), 768);

        let stream = io.stream_format().unwrap().expect("streaming export");
        assert_eq!(stream.version, 1);
        assert_eq!(stream.frame_hop, 400);
        assert_eq!(stream.sample_rate, 40_000);
    });
}

#[test]
fn vc_convert_webui_export_passes_onnx_meta_gatekeepers() {
    let bytes = vc_convert_tiny(vc_convert::ExportMode::Webui);
    with_temp_model("convert-webui", &bytes, |path| {
        let io = super::onnx_meta::read_model_io(path).unwrap();

        let names = io.resolve_rvc_io_names().unwrap();
        assert_eq!(names.feats, "phone");
        assert_eq!(names.sid, "ds");
        assert!(names.rnd.is_some());
        assert_eq!(names.nsf_noise, None);
        assert_eq!(names.phase_in, None);
        assert_eq!(names.phase_out, None);

        io.validate_rvc_metadata(&names).unwrap();
        assert_eq!(io.rvc_sample_rate(), Some(40_000));
        assert!(io.stream_format().unwrap().is_none());
    });
}

// Keep legacy fixtures derived from the converter's real tiny graph. Only its
// declared phase output changes: audio still consumes the same external NSF
// noise/phase inputs, so a missing bind cannot hide behind an identity fixture.
#[cfg(any(feature = "ort", native_tensorrt))]
#[derive(Clone, Copy, Debug)]
pub(super) enum TinyPhaseOutput {
    PerSample,
    Scalar,
    None,
}

#[cfg(any(feature = "ort", native_tensorrt))]
pub(super) fn legacy_streaming_tiny(phase: TinyPhaseOutput) -> Vec<u8> {
    fn varint(mut value: u64, output: &mut Vec<u8>) {
        loop {
            let byte = (value & 0x7f) as u8;
            value >>= 7;
            output.push(byte | if value > 0 { 0x80 } else { 0 });
            if value == 0 {
                break;
            }
        }
    }
    fn bytes(field: u64, value: &[u8], output: &mut Vec<u8>) {
        varint(field << 3 | 2, output);
        varint(value.len() as u64, output);
        output.extend_from_slice(value);
    }
    fn integer(field: u64, value: u64, output: &mut Vec<u8>) {
        varint(field << 3, output);
        varint(value, output);
    }
    fn read_varint(input: &[u8], position: &mut usize) -> u64 {
        let mut value = 0;
        let mut shift = 0;
        loop {
            let byte = input[*position];
            *position += 1;
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return value;
            }
            shift += 7;
        }
    }
    fn fields(input: &[u8], mut visit: impl FnMut(u64, u64, &[u8], &[u8])) {
        let mut position = 0;
        while position < input.len() {
            let start = position;
            let tag = read_varint(input, &mut position);
            let field = tag >> 3;
            let wire = tag & 7;
            let payload_start;
            match wire {
                0 => {
                    payload_start = position;
                    read_varint(input, &mut position);
                }
                1 => {
                    payload_start = position;
                    position += 8;
                }
                2 => {
                    let len = read_varint(input, &mut position) as usize;
                    payload_start = position;
                    position += len;
                }
                5 => {
                    payload_start = position;
                    position += 4;
                }
                _ => panic!("unexpected fixture protobuf wire {wire}"),
            }
            visit(
                field,
                wire,
                &input[payload_start..position],
                &input[start..position],
            );
        }
    }
    let source = vc_convert_tiny(vc_convert::ExportMode::Streaming);
    if matches!(phase, TinyPhaseOutput::PerSample) {
        return source;
    }
    let mut result = Vec::new();
    fields(&source, |field, wire, payload, encoded| {
        if (field, wire) != (7, 2) {
            result.extend_from_slice(encoded);
            return;
        }
        let mut graph = Vec::new();
        fields(payload, |field, wire, payload, encoded| {
            let mut phase_output = false;
            if (field, wire) == (12, 2) {
                fields(payload, |field, wire, payload, _| {
                    phase_output |= (field, wire) == (1, 2) && payload == b"streaming_nsf_phase";
                });
            }
            if !phase_output {
                graph.extend_from_slice(encoded);
            }
        });
        if matches!(phase, TinyPhaseOutput::Scalar) {
            // Gather the last sample on axis 1, retaining [1, 1, 1]. The scalar
            // reproduces the old final-window phase, which overlapping-window
            // callers must ignore in favor of CPU accumulation.
            let mut index = Vec::new();
            integer(1, 1, &mut index); // TensorProto.dims
            integer(2, 7, &mut index); // INT64
            bytes(8, b"legacy_phase_index", &mut index);
            bytes(9, &(-1_i64).to_le_bytes(), &mut index);
            bytes(5, &index, &mut graph); // GraphProto.initializer
            let mut axis = Vec::new();
            bytes(1, b"axis", &mut axis);
            integer(3, 1, &mut axis);
            integer(20, 2, &mut axis); // AttributeProto.INT
            let mut node = Vec::new();
            bytes(1, b"streaming_nsf_phase", &mut node);
            bytes(1, b"legacy_phase_index", &mut node);
            bytes(2, b"phase_out", &mut node);
            bytes(4, b"Gather", &mut node);
            bytes(5, &axis, &mut node);
            bytes(1, &node, &mut graph);
            let mut dimension = Vec::new();
            integer(1, 1, &mut dimension);
            let mut shape = Vec::new();
            for _ in 0..3 {
                bytes(1, &dimension, &mut shape);
            }
            let mut tensor_type = Vec::new();
            integer(1, 1, &mut tensor_type); // FLOAT
            bytes(2, &shape, &mut tensor_type);
            let mut value_type = Vec::new();
            bytes(1, &tensor_type, &mut value_type);
            let mut output = Vec::new();
            bytes(1, b"phase_out", &mut output);
            bytes(2, &value_type, &mut output);
            bytes(12, &output, &mut graph);
        }
        bytes(7, &graph, &mut result);
    });
    result
}

#[cfg(any(feature = "ort", native_tensorrt))]
fn check_legacy_streaming_session(provider: Provider, pinned: bool) {
    use super::inspect::inspect_rvc_model;
    use super::sessions::RvcModelSession;
    use super::tensorrt::TensorRtSessionPurpose;
    #[cfg(feature = "ort")]
    use super::tensorrt::{RvcTensorRtBinding, RvcTensorRtPinnedBinding};
    use super::time_state::{RvcTimeState, StreamParams};

    const FRAMES: usize = 4;
    const HOP: usize = 400;
    let mut reference_audio = Vec::new();
    let mut reference_phase = Vec::new();
    for phase_kind in [
        TinyPhaseOutput::PerSample,
        TinyPhaseOutput::Scalar,
        TinyPhaseOutput::None,
    ] {
        with_temp_model(
            "legacy-streaming",
            &legacy_streaming_tiny(phase_kind),
            |path| {
                let info = inspect_rvc_model(path).unwrap();
                #[cfg(feature = "ort")]
                let names = info.io_names.clone();
                let profile = (provider.is_tensorrt()
                    || provider == Provider::WindowsMlNvTensorRtRtx
                    || pinned)
                    .then(|| {
                        TensorRtSessionProfile::rvc(FRAMES, 768, &info.io_names, Some(HOP))
                            .with_model_cache_key(tensor_rt_model_cache_key(path).unwrap())
                    });
                let mut session = RvcModelSession::load(
                    path,
                    provider,
                    profile,
                    Some(768),
                    TensorRtRunMode::PinnedCpu,
                    TensorRtSessionPurpose::Main,
                    info.io_names,
                )
                .unwrap();
                #[cfg(feature = "ort")]
                if pinned {
                    let shape = session.warmup_output_shape(FRAMES, 768, 0).unwrap();
                    if !provider.uses_fixed_shape() {
                        // CPU and Windows ML TensorRT-RTX use session.run in
                        // production. Also exercise the shared pinned binding
                        // contract explicitly with portable CPU allocators.
                        let shape: Vec<usize> = shape
                            .iter()
                            .map(|&dim| usize::try_from(dim).unwrap())
                            .collect();
                        session.tensor_rt_binding = Some(RvcTensorRtBinding::Pinned(
                            RvcTensorRtPinnedBinding::new_with_allocators(
                                session.session.as_ref().unwrap(),
                                &[1, FRAMES, 768],
                                Some(&[1, FRAMES]),
                                &shape,
                                FRAMES as i64,
                                0,
                                &names,
                                Some(FRAMES * HOP),
                                ort::memory::Allocator::default(),
                                ort::memory::Allocator::default(),
                            )
                            .unwrap(),
                        ));
                    } else {
                        session.enable_tensorrt_binding(&shape, 0).unwrap();
                    }
                    let Some(RvcTensorRtBinding::Pinned(binding)) =
                        session.tensor_rt_binding.as_ref()
                    else {
                        panic!("pinned binding required");
                    };
                    assert!(binding.nsf_noise.is_some() && binding.phase_in.is_some());
                    assert_eq!(
                        binding.phase_out.is_some(),
                        matches!(phase_kind, TinyPhaseOutput::PerSample)
                    );
                }
                let mut state = RvcTimeState::new(
                    None,
                    Some(StreamParams {
                        frame_hop: HOP,
                        sample_rate: 40_000,
                        ..StreamParams::default()
                    }),
                );
                let pitch = vec![100_i64; FRAMES];
                let pitchf = vec![113.0_f32; FRAMES];
                let mut phone = vec![0.0; FRAMES * 768];
                phone[0] = 1.0;
                let rnd = vec![0.25; 8 * FRAMES];
                let mut audio = Vec::new();
                let mut phase = vec![0.9; FRAMES * HOP]; // stale trace must be cleared for legacy
                let mut audio_runs = Vec::new();
                let mut phase_runs = Vec::new();
                for call in 0..3 {
                    state.roll(2, FRAMES);
                    let noise: Vec<f32> = (0..FRAMES * HOP)
                        .map(|i| ((i + call * 37) as f32 * 0.13).sin() * 0.7)
                        .collect();
                    let phase_in = state.phase_in();
                    let started = std::time::Instant::now();
                    session
                        .infer(
                            &phone,
                            &[1, FRAMES as i64, 768],
                            FRAMES,
                            Some(&pitch),
                            Some(&pitchf),
                            0,
                            Some(&rnd),
                            Some(&noise),
                            state.phase_inputs(),
                            Some(&mut phase),
                            &mut audio,
                        )
                        .unwrap();
                    eprintln!("legacy streaming provider={} pinned={pinned} phase={phase_kind:?} call={call} elapsed_us={}", provider.label(), started.elapsed().as_micros());
                    assert_eq!(audio.len(), FRAMES * HOP);
                    assert!(audio.iter().chain(&phase).all(|value| value.is_finite()));
                    if matches!(phase_kind, TinyPhaseOutput::PerSample) && !phase.is_empty() {
                        assert_eq!(phase.len(), FRAMES * HOP);
                        // Finite output can hide an unread/unwritten
                        // TensorRT output. Check the actual trace values too.
                        for index in [0, 2 * HOP - 1, FRAMES * HOP - 1] {
                            let expected = (phase_in.unwrap()
                                + pitchf[0] * (index + 1) as f32 / 40_000.0)
                                .rem_euclid(1.0);
                            let delta = (phase[index] - expected).abs().rem_euclid(1.0);
                            assert!(
                                delta.min(1.0 - delta) < 1e-5,
                                "phase trace call={call} index={index}: {} vs {expected}",
                                phase[index]
                            );
                        }
                        assert!(state.set_phase_from_output(&phase));
                    } else {
                        assert!(phase.is_empty(), "scalar/no output must select CPU carry");
                        if matches!(phase_kind, TinyPhaseOutput::PerSample) {
                            assert!(
                                provider.is_tensorrt(),
                                "only native plans may use the unwritten-output fallback"
                            );
                            eprintln!("native per-sample phase fallback call={call}");
                        }
                        assert!(!state.set_phase_from_output(&phase));
                        state.advance_phase(&pitchf);
                    }
                    let expected_carry =
                        ((call + 1) as f32 * 113.0 * (2 * HOP) as f32 / 40_000.0).rem_euclid(1.0);
                    let delta = (state.phase_in().unwrap() - expected_carry)
                        .abs()
                        .rem_euclid(1.0);
                    assert!(
                        delta.min(1.0 - delta) < 1e-5,
                        "113 Hz carry mismatch call={call}: {:?} vs {expected_carry}",
                        state.phase_in()
                    );
                    phase_runs.push(state.phase_in().unwrap());
                    audio_runs.push(audio.clone());
                }
                assert_ne!(
                    audio_runs[0], audio_runs[1],
                    "NSF inputs must update after first inference"
                );
                if matches!(phase_kind, TinyPhaseOutput::PerSample) {
                    reference_audio = audio_runs;
                    reference_phase = phase_runs;
                } else {
                    for (call, (actual, expected)) in
                        phase_runs.iter().zip(&reference_phase).enumerate()
                    {
                        let error = (actual - expected).abs().rem_euclid(1.0);
                        eprintln!("legacy phase comparison provider={} phase={phase_kind:?} call={call} actual={actual:.9} expected={expected:.9} circular_error={:.9}", provider.label(), error.min(1.0 - error));
                    }
                    let audio_max_diff = audio_runs
                        .iter()
                        .flatten()
                        .zip(reference_audio.iter().flatten())
                        .map(|(actual, expected)| (actual - expected).abs())
                        .fold(0.0_f32, f32::max);
                    eprintln!("legacy audio comparison provider={} phase={phase_kind:?} max_abs_diff={audio_max_diff:.9}", provider.label());
                    for (actual, expected) in phase_runs.iter().zip(&reference_phase) {
                        let error = (actual - expected).abs().rem_euclid(1.0);
                        assert!(error.min(1.0 - error) < 1e-5);
                    }
                    for (actual, expected) in audio_runs
                        .iter()
                        .flatten()
                        .zip(reference_audio.iter().flatten())
                    {
                        assert!(
                            (actual - expected).abs() < 1e-6,
                            "legacy audio differs: {actual} vs {expected}"
                        );
                    }
                }
            },
        );
    }
}

#[cfg(feature = "ort")]
#[test]
fn legacy_streaming_phase_outputs_use_cpu_fallback() {
    check_legacy_streaming_session(Provider::Cpu, false);
}

#[cfg(feature = "ort")]
#[test]
fn legacy_streaming_cpu_pinned_phase_outputs_use_cpu_fallback() {
    check_legacy_streaming_session(Provider::Cpu, true);
}

#[cfg(native_tensorrt)]
#[test]
#[ignore = "requires NVIDIA CUDA/TensorRT SDK and vc-tensorrt-builder"]
fn native_tensorrt_legacy_streaming_smoke() {
    check_legacy_streaming_session(Provider::TensorRt, false);
}

#[cfg(all(windows, feature = "windowsml"))]
#[test]
#[ignore = "requires Windows ML TensorRT-RTX EP/device"]
fn windowsml_nvtrtx_legacy_streaming_smoke() {
    check_legacy_streaming_session(Provider::WindowsMlNvTensorRtRtx, false);
    check_legacy_streaming_session(Provider::WindowsMlNvTensorRtRtx, true);
}

/// ORT CPU execution of the converted streaming model (port of the runtime
/// half of streaming-export.spec.ts). Runs in the CI `cpu` feature job; the
/// tiny fixture keeps it sub-second.
#[cfg(feature = "ort")]
mod vc_convert_ort {
    use ort::session::Session;
    use ort::value::Tensor;

    use super::vc_convert_tiny;

    const HOP: usize = 400; // tiny fixture upsample rates 10*10*2*2
    const INTER: usize = 8; // tiny fixture inter_channels

    // Opt-in checks use the production session path and deterministic tiny RVC
    // feeds. CPU fallback remains enabled, so these validate compatibility and
    // finite output, not proof that every operation ran on the requested EP.
    #[cfg(all(windows, feature = "windowsml"))]
    fn check_openvino(provider: crate::Provider) {
        super::with_temp_model(
            provider.label(),
            &vc_convert_tiny(vc_convert::ExportMode::Streaming),
            |path| {
                let mut session = crate::model_rvc::sessions::load_session(
                    path,
                    provider,
                    super::ModelRole::Rvc,
                    None,
                    super::TensorRtRunMode::PinnedCpu,
                    crate::model_rvc::tensorrt::TensorRtSessionPurpose::Main,
                    false,
                )
                .expect("requested OpenVINO device loads tiny RVC model");
                // Finite output alone missed GPU reduced-precision phase drift.
                // Fixed noise/pitch isolates backend arithmetic from RVC randomness.
                let reference = (provider == crate::Provider::WindowsMlOpenVinoGpu).then(|| {
                    let mut reference = self::session();
                    run(&mut reference, 8, 0.0)
                });
                for _ in 0..3 {
                    let (audio, phase) = run(&mut session, 8, 0.0);
                    assert!(!audio.is_empty());
                    assert!(audio.iter().chain(&phase).all(|value| value.is_finite()));
                    if let Some((reference_audio, reference_phase)) = &reference {
                        assert!(max_abs_diff(&audio, reference_audio) < 1e-6);
                        assert_eq!(phase.len(), reference_phase.len());
                        for (actual, expected) in phase.iter().zip(reference_phase) {
                            // Phase is periodic: 0 and 1 represent the same phase.
                            let delta = (actual - expected).abs();
                            let circular_delta = delta.min((1.0 - delta).abs());
                            assert!(
                                circular_delta < 1e-5,
                                "GPU phase drift: {actual} vs {expected}"
                            );
                        }
                    }
                }
            },
        );
    }

    #[cfg(all(windows, feature = "windowsml"))]
    #[test]
    #[ignore = "requires Windows ML OpenVINO CPU device"]
    fn openvino_cpu_tiny_rvc() {
        check_openvino(crate::Provider::WindowsMlOpenVinoCpu);
    }

    #[cfg(all(windows, feature = "windowsml"))]
    #[test]
    #[ignore = "requires Windows ML OpenVINO GPU device"]
    fn openvino_gpu_tiny_rvc() {
        check_openvino(crate::Provider::WindowsMlOpenVinoGpu);
    }

    #[cfg(all(windows, feature = "windowsml"))]
    #[test]
    #[ignore = "requires Windows ML OpenVINO NPU device"]
    fn openvino_npu_tiny_rvc() {
        check_openvino(crate::Provider::WindowsMlOpenVinoNpu);
    }

    fn session() -> Session {
        // Under the windowsml feature ORT is load-dynamic; bind it to the
        // Windows App SDK runtime exactly like the real session path does.
        #[cfg(all(windows, feature = "windowsml"))]
        crate::windows_ml::ensure_initialized().unwrap();
        Session::builder()
            .unwrap()
            .with_intra_threads(1)
            .unwrap()
            .commit_from_memory(&vc_convert_tiny(vc_convert::ExportMode::Streaming))
            .expect("converted model loads under ORT CPU")
    }

    /// Port of the spec's makeFeeds: constant voiced pitch, zeroed NSF
    /// noise, fixed posterior noise, one-hot phone frame.
    fn run(session: &mut Session, phone_len: usize, phase_in: f32) -> (Vec<f32>, Vec<f32>) {
        let audio_len = phone_len * HOP;
        let mut phone = vec![0.0f32; phone_len * 768];
        phone[0] = 1.0;
        let outputs = session
            .run(ort::inputs![
                "phone" => Tensor::from_array(([1usize, phone_len, 768], phone)).unwrap(),
                "phone_lengths" => Tensor::from_array(([1usize], vec![phone_len as i64])).unwrap(),
                "pitch" => Tensor::from_array(([1usize, phone_len], vec![100i64; phone_len])).unwrap(),
                "pitchf" => Tensor::from_array(([1usize, phone_len], vec![100.0f32; phone_len])).unwrap(),
                "ds" => Tensor::from_array(([1usize], vec![0i64])).unwrap(),
                "rnd" => Tensor::from_array(([1usize, INTER, phone_len], vec![0.25f32; INTER * phone_len])).unwrap(),
                "nsf_noise" => Tensor::from_array(([1usize, audio_len, 1], vec![0.0f32; audio_len])).unwrap(),
                "phase_in" => Tensor::from_array(([1usize, 1, 1], vec![phase_in])).unwrap(),
            ])
            .expect("streaming model runs");
        let (audio_shape, audio) = outputs["audio"].try_extract_tensor::<f32>().unwrap();
        let (phase_shape, phase) = outputs["streaming_nsf_phase"]
            .try_extract_tensor::<f32>()
            .unwrap();
        assert_eq!(audio_shape.iter().product::<i64>(), audio_len as i64);
        assert_eq!(
            phase_shape.to_vec(),
            vec![1, audio_len as i64, 1],
            "phase output must be per-sample"
        );
        (audio.to_vec(), phase.to_vec())
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn streaming_session_is_reproducible_with_fixed_noise() {
        let mut session = session();
        let (audio1, phase1) = run(&mut session, 4, 0.125);
        let (audio2, phase2) = run(&mut session, 4, 0.125);
        assert_eq!(max_abs_diff(&audio1, &audio2), 0.0);
        assert_eq!(max_abs_diff(&phase1, &phase2), 0.0);
    }

    #[test]
    fn streaming_phase_matches_across_overlapping_windows() {
        use super::super::time_state::{RvcTimeState, StreamParams};

        let mut session = session();
        let frames = 4;
        let advance = 2;
        let mut state = RvcTimeState::new(
            None,
            Some(StreamParams {
                frame_hop: HOP,
                sample_rate: 40_000,
                ..StreamParams::default()
            }),
        );
        let (_, mut previous) = run(&mut session, frames, state.phase_in().unwrap());
        // Exercise the production carry, not a hand-picked output index. Repeated
        // overlapping windows expose a per-chunk phase increment that adjacent
        // windows using first.last() would never catch. Phase is periodic, so
        // compare circular distance to tolerate equivalent 0/1 representations.
        for _ in 0..4 {
            state.roll(advance, frames);
            assert!(state.set_phase_from_output(&previous));
            let (_, current) = run(&mut session, frames, state.phase_in().unwrap());
            let error = previous[advance * HOP..]
                .iter()
                .zip(&current)
                .map(|(a, b)| {
                    let delta = (a - b).abs().rem_euclid(1.0);
                    delta.min(1.0 - delta)
                })
                .fold(0.0, f32::max);
            assert!(error < 1e-5, "overlapping phase diverged by {error} cycles");
            previous = current;
        }
    }

    #[test]
    fn streaming_phase_is_continuous_across_split_windows() {
        let mut session = session();

        let (_, continuous) = run(&mut session, 4, 0.0);
        let (_, first) = run(&mut session, 2, 0.0);
        // Adjacent windows carry the phase after the previous window's last sample.
        let next_phase = *first.last().unwrap();
        let (_, second) = run(&mut session, 2, next_phase);

        let mut split = first.clone();
        split.extend_from_slice(&second);
        assert!(
            max_abs_diff(&continuous, &split) < 1e-5,
            "split-window phase diverged from the continuous run by {}",
            max_abs_diff(&continuous, &split)
        );
        assert!((continuous.last().unwrap() - second.last().unwrap()).abs() < 1e-5);
    }
}

/// Local-only validation against a real checkpoint (never runs in CI).
///
/// Set `VC_CONVERT_TEST_PTH` to a real RVC v2/F0 `.pth` and run
/// `cargo test -p vc-core --features ort vc_convert_real -- --ignored --nocapture`.
/// Optionally set `VC_CONVERT_TEST_REF_ONNX` to a streaming export of the same
/// checkpoint produced by rvc-onnx-web to compare audio under identical noise.
#[cfg(feature = "ort")]
#[test]
#[ignore = "needs VC_CONVERT_TEST_PTH pointing at a real checkpoint"]
fn vc_convert_real_model_matches_reference() {
    use ort::session::Session;
    use ort::value::Tensor;

    let pth_path = std::env::var("VC_CONVERT_TEST_PTH")
        .expect("set VC_CONVERT_TEST_PTH to a real RVC v2/F0 .pth");
    let pth = fs::read(&pth_path).unwrap();
    let conversion =
        vc_convert::pth_to_onnx(&pth, &vc_convert::ConvertOptions::default(), &mut |_| {})
            .expect("real checkpoint converts");
    println!(
        "converted {} -> {} bytes, sr {}",
        pth_path,
        conversion.onnx_bytes.len(),
        conversion.sample_rate
    );

    // The converted model must pass the same loader gatekeepers as the tiny
    // fixture, and run under ORT CPU.
    with_temp_model("convert-real", &conversion.onnx_bytes, |path| {
        let io = super::onnx_meta::read_model_io(path).unwrap();
        let names = io.resolve_rvc_io_names().unwrap();
        io.validate_rvc_metadata(&names).unwrap();
        assert!(io.stream_format().unwrap().is_some());
    });

    #[cfg(all(windows, feature = "windowsml"))]
    crate::windows_ml::ensure_initialized().unwrap();
    let build_session = |bytes: &[u8]| -> Session {
        Session::builder()
            .unwrap()
            .with_intra_threads(1)
            .unwrap()
            .commit_from_memory(bytes)
            .unwrap()
    };
    let mut session = build_session(&conversion.onnx_bytes);

    // Deterministic feeds sized for a real v2 model (768 features,
    // inter_channels 192). Fixed noise so a reference model given the same
    // feeds must produce the same audio.
    let phone_len = 32usize;
    let inter = 192usize;
    let rnd = io_names_rnd_channels(&conversion.onnx_bytes).unwrap_or(inter);
    let hop = real_model_frame_hop(&conversion.onnx_bytes);
    let audio_len = phone_len * hop;
    // Exporters use different aliases (e.g. pitchf/nsff0 and ds/sid).
    // Resolve each graph independently, as the production loader does.
    let resolve_names = |bytes: &[u8]| {
        with_temp_model("convert-real-names", bytes, |path| {
            super::onnx_meta::read_model_io(path)
                .unwrap()
                .resolve_rvc_io_names()
                .unwrap()
        })
    };
    let names = resolve_names(&conversion.onnx_bytes);
    let feeds = |phase_in: f32, names: &RvcIoNames| {
        let mut phone = vec![0.0f32; phone_len * 768];
        for (i, v) in phone.iter_mut().enumerate() {
            *v = ((i % 97) as f32 / 97.0 - 0.5) * 0.1;
        }
        ort::inputs![
            names.feats.clone() => Tensor::from_array(([1usize, phone_len, 768], phone)).unwrap(),
            names.p_len.clone() => Tensor::from_array(([1usize], vec![phone_len as i64])).unwrap(),
            names.pitch.clone().unwrap() => Tensor::from_array(([1usize, phone_len], vec![120i64; phone_len])).unwrap(),
            names.pitchf.clone().unwrap() => Tensor::from_array(([1usize, phone_len], vec![160.0f32; phone_len])).unwrap(),
            names.sid.clone() => Tensor::from_array(([1usize], vec![0i64])).unwrap(),
            names.rnd.as_ref().unwrap().name.clone() => Tensor::from_array(([1usize, rnd, phone_len], vec![0.1f32; rnd * phone_len])).unwrap(),
            names.nsf_noise.clone().unwrap() => Tensor::from_array(([1usize, audio_len, 1], vec![0.0f32; audio_len])).unwrap(),
            names.phase_in.clone().unwrap() => Tensor::from_array(([1usize, 1, 1], vec![phase_in])).unwrap(),
        ]
    };
    let outputs = session.run(feeds(0.0, &names)).expect("real model runs");
    let (_, audio) = outputs[names.audio.as_str()]
        .try_extract_tensor::<f32>()
        .unwrap();
    let peak = audio.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    println!("audio: {} samples, peak {peak}", audio.len());
    assert_eq!(audio.len(), audio_len);
    assert!(
        peak > 1e-4 && peak <= 1.0,
        "audio is silent or clipped: peak {peak}"
    );
    let audio = audio.to_vec();
    drop(outputs);

    if let Ok(ref_path) = std::env::var("VC_CONVERT_TEST_REF_ONNX") {
        let reference = fs::read(&ref_path).unwrap();
        let mut ref_session = build_session(&reference);
        let ref_names = resolve_names(&reference);
        let ref_outputs = ref_session
            .run(feeds(0.0, &ref_names))
            .expect("reference model runs");
        let (_, ref_audio) = ref_outputs[ref_names.audio.as_str()]
            .try_extract_tensor::<f32>()
            .unwrap();
        assert_eq!(audio.len(), ref_audio.len());
        assert!(audio.iter().chain(ref_audio).all(|v| v.is_finite()));
        let max_diff = audio
            .iter()
            .zip(ref_audio)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("max abs diff vs rvc-onnx-web reference: {max_diff}");
        assert!(
            max_diff < 1e-4,
            "converted audio diverges from rvc-onnx-web reference by {max_diff}"
        );
    }
}

/// Synthetic topology/streaming validation, deliberately separate from trained
/// model audio qualification. All front-ends use this exact session/state path.
#[cfg(any(feature = "ort", native_tensorrt))]
fn check_applio_backend(provider: Provider, pinned: bool) {
    use super::inspect::inspect_rvc_model;
    use super::sessions::RvcModelSession;
    use super::tensorrt::TensorRtSessionPurpose;
    use super::time_state::RvcTimeState;
    const FRAMES: usize = 8;
    for (label, pth) in [
        ("mrf", vc_convert::test_fixtures::tiny_applio_mrf_pth()),
        (
            "refine",
            vc_convert::test_fixtures::tiny_applio_refine_pth(),
        ),
    ] {
        let converted =
            vc_convert::pth_to_onnx(pth, &vc_convert::ConvertOptions::default(), &mut |_| {})
                .unwrap();
        with_temp_model(label, &converted.onnx_bytes, |path| {
            let info = inspect_rvc_model(path).unwrap();
            let stream = info.stream.unwrap();
            let advance_samples = 2 * stream.frame_hop;
            assert_eq!(stream.version, 2);
            let params = super::pipeline::stream_params_from_info(&info).unwrap();
            let names = info.io_names.clone();
            let profile = (provider.is_tensorrt() || pinned).then(|| {
                TensorRtSessionProfile::rvc(FRAMES, 768, &names, Some(stream.frame_hop))
                    .with_model_cache_key(tensor_rt_model_cache_key(path).unwrap())
            });
            let mut session = RvcModelSession::load(
                path,
                provider,
                profile,
                Some(768),
                TensorRtRunMode::PinnedCpu,
                TensorRtSessionPurpose::Main,
                names.clone(),
            )
            .unwrap();
            #[cfg(feature = "ort")]
            if pinned {
                use super::tensorrt::{RvcTensorRtBinding, RvcTensorRtPinnedBinding};
                let shape = session.warmup_output_shape(FRAMES, 768, 0).unwrap();
                let shape: Vec<usize> = shape.iter().map(|&x| x as usize).collect();
                session.tensor_rt_binding = Some(RvcTensorRtBinding::Pinned(
                    RvcTensorRtPinnedBinding::new_with_allocators(
                        session.session.as_ref().unwrap(),
                        &[1, FRAMES, 768],
                        Some(&[1, FRAMES]),
                        &shape,
                        FRAMES as i64,
                        0,
                        &names,
                        Some(FRAMES * stream.noise_frame_hop),
                        ort::memory::Allocator::default(),
                        ort::memory::Allocator::default(),
                    )
                    .unwrap(),
                ));
            }
            let mut state = RvcTimeState::new(Some(8), params);
            let phone: Vec<f32> = (0..FRAMES * 768)
                .map(|i| (i as f32 * 0.13).sin() * 0.2)
                .collect();
            let pitch = [100_i64; FRAMES];
            let f0 = [113_f32; FRAMES];
            let mut rnd = Vec::new();
            let mut noise = Vec::new();
            let mut audio = Vec::new();
            let mut phase = Vec::new();
            let mut first = Vec::new();
            for call in 0..4 {
                if call == 3 {
                    state.reset();
                }
                state.roll(2, FRAMES);
                state.rnd_window_into(FRAMES, FRAMES, &mut rnd);
                state.nsf_noise_window_into(FRAMES, FRAMES, &mut noise);
                state.prepare_phase(&f0);
                let initial = state.phase_inputs().unwrap().to_vec();
                session
                    .infer(
                        &phone,
                        &[1, FRAMES as i64, 768],
                        FRAMES,
                        Some(&pitch),
                        Some(&f0),
                        0,
                        Some(&rnd),
                        Some(&noise),
                        state.phase_inputs(),
                        Some(&mut phase),
                        &mut audio,
                    )
                    .unwrap();
                assert_eq!(audio.len(), FRAMES * stream.frame_hop);
                assert!(audio.iter().all(|v| v.is_finite()));
                if !phase.is_empty() {
                    assert_eq!(
                        phase.len(),
                        FRAMES * stream.frame_hop * stream.phase_channels
                    );
                    if stream.linear_f0 {
                        // Trained RefineGAN amplifies small scan drift that a
                        // boundary-only phase check misses. Check the full trace
                        // against analytic constant-F0 phase on every backend.
                        for (sample, &actual) in phase.iter().enumerate() {
                            let expected = (f64::from(initial[0])
                                + 113. * (sample + 1) as f64 / f64::from(stream.sample_rate))
                            .rem_euclid(1.) as f32;
                            let distance = (expected - actual).abs().rem_euclid(1.);
                            assert!(
                                distance.min(1. - distance) < 5e-6,
                                "{label} {provider:?} sample {sample}: {actual} vs {expected}"
                            );
                        }
                    }
                    for h in 0..stream.phase_channels {
                        let expected = (initial[h]
                            + 113. * (h + 1) as f32 * advance_samples as f32
                                / stream.sample_rate as f32)
                            .rem_euclid(1.);
                        let actual = phase[(advance_samples - 1) * stream.phase_channels + h];
                        let distance = (expected - actual).abs().rem_euclid(1.);
                        assert!(
                            distance.min(1. - distance) < 2e-4,
                            "{label} {provider:?} harmonic {h}: {actual} vs {expected}"
                        );
                    }
                }
                if !state.set_phase_from_output(&phase) {
                    state.advance_phase(&f0);
                }
                for (h, actual) in state.phase_inputs().unwrap().iter().enumerate() {
                    let anchor = if stream.linear_f0 {
                        stream.frame_hop / 2
                    } else {
                        0
                    };
                    let expected = (initial[h]
                        + 113. * (h + 1) as f32 * (advance_samples + anchor) as f32
                            / stream.sample_rate as f32)
                        .rem_euclid(1.);
                    let distance = (expected - actual).abs().rem_euclid(1.);
                    assert!(
                        distance.min(1. - distance) < 2e-4,
                        "{label} phase carry {h}: {actual} vs {expected}"
                    );
                }
                if call == 0 {
                    first.clone_from(&audio);
                }
                if call == 3 {
                    assert!(first.iter().zip(&audio).all(|(a, b)| (a - b).abs() < 1e-6));
                }
                if let Some(dir) = std::env::var_os("VC_RS_APPLIO_DUMP") {
                    let dir = std::path::PathBuf::from(dir);
                    fs::create_dir_all(&dir).unwrap();
                    fs::write(
                        dir.join(format!("{label}-{call}.f32")),
                        audio
                            .iter()
                            .flat_map(|x| x.to_le_bytes())
                            .collect::<Vec<_>>(),
                    )
                    .unwrap();
                }
            }
            // A rising F0 exposes the half_pixel edge clamp: the next window's
            // leading half-frame differs, but the shared interior must retain
            // its phase. Exercise both model-trace and CPU-fallback carries.
            for fallback in [false, true] {
                state.reset();
                let mut previous: Vec<f32> = Vec::new();
                for window in 0..2 {
                    let f0: Vec<f32> = (0..FRAMES)
                        .map(|f| 100. + (f + window * 2) as f32 * 30.)
                        .collect();
                    state.roll(2, FRAMES);
                    state.rnd_window_into(FRAMES, FRAMES, &mut rnd);
                    state.nsf_noise_window_into(FRAMES, FRAMES, &mut noise);
                    state.prepare_phase(&f0);
                    session
                        .infer(
                            &phone,
                            &[1, FRAMES as i64, 768],
                            FRAMES,
                            Some(&pitch),
                            Some(&f0),
                            0,
                            Some(&rnd),
                            Some(&noise),
                            state.phase_inputs(),
                            Some(&mut phase),
                            &mut audio,
                        )
                        .unwrap();
                    if window == 1 {
                        let edge = if stream.linear_f0 {
                            stream.frame_hop / 2
                        } else {
                            0
                        };
                        for sample in edge..(FRAMES - 2) * stream.frame_hop - edge {
                            for h in 0..stream.phase_channels {
                                let a = previous
                                    [(sample + advance_samples) * stream.phase_channels + h];
                                let b = phase[sample * stream.phase_channels + h];
                                let distance = (a - b).abs().rem_euclid(1.);
                                assert!(distance.min(1. - distance) < 2e-4,
                                    "{label} {provider:?} glide fallback={fallback} sample={sample}: {a} vs {b}");
                            }
                        }
                    }
                    previous.clone_from(&phase);
                    if fallback || !state.set_phase_from_output(&phase) {
                        state.advance_phase(&f0);
                    }
                }
            }
        });
    }
}

#[cfg(feature = "ort")]
#[test]
fn applio_cpu_streaming_and_pinned_bindings() {
    check_applio_backend(Provider::Cpu, false);
    check_applio_backend(Provider::Cpu, true);
}

#[cfg(all(windows, feature = "windowsml"))]
#[test]
#[ignore = "requires Windows ML DirectML device"]
fn applio_directml_streaming() {
    check_applio_backend(Provider::WindowsMlDirectMl, false);
}

#[cfg(native_tensorrt)]
#[test]
#[ignore = "requires native TensorRT SDK/device"]
fn applio_native_tensorrt_streaming() {
    check_applio_backend(Provider::TensorRt, false);
}

/// Best-effort rnd channel count from the converted model's own metadata
/// (avoids hardcoding inter_channels for arbitrary real checkpoints).
#[cfg(feature = "ort")]
fn io_names_rnd_channels(onnx_bytes: &[u8]) -> Option<usize> {
    with_temp_model("convert-real-io", onnx_bytes, |path| {
        let io = super::onnx_meta::read_model_io(path).ok()?;
        let names = io.resolve_rvc_io_names().ok()?;
        usize::try_from(names.rnd?.channels).ok()
    })
}

#[cfg(feature = "ort")]
fn real_model_frame_hop(onnx_bytes: &[u8]) -> usize {
    with_temp_model("convert-real-hop", onnx_bytes, |path| {
        super::onnx_meta::read_model_io(path)
            .ok()
            .and_then(|io| io.stream_format().ok().flatten())
            .map(|s| s.frame_hop)
            .unwrap_or(400)
    })
}

fn pb_varint(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        out.push(byte | if value > 0 { 0x80 } else { 0 });
        if value == 0 {
            break;
        }
    }
}

fn pb_bytes(field: u64, value: &[u8], out: &mut Vec<u8>) {
    pb_varint((field << 3) | 2, out);
    pb_varint(value.len() as u64, out);
    out.extend_from_slice(value);
}

fn pb_int(field: u64, value: u64, out: &mut Vec<u8>) {
    pb_varint(field << 3, out);
    pb_varint(value, out);
}

fn onnx_value_info(name: &str, elem_type: u64, dims: &[Option<u64>]) -> Vec<u8> {
    let mut shape = Vec::new();
    for dim in dims {
        let mut d = Vec::new();
        match dim {
            Some(v) => pb_int(1, *v, &mut d),
            None => pb_bytes(2, b"dyn", &mut d),
        }
        pb_bytes(1, &d, &mut shape);
    }
    let mut tensor_type = Vec::new();
    pb_int(1, elem_type, &mut tensor_type);
    pb_bytes(2, &shape, &mut tensor_type);
    let mut type_proto = Vec::new();
    pb_bytes(1, &tensor_type, &mut type_proto);
    let mut vi = Vec::new();
    pb_bytes(1, name.as_bytes(), &mut vi);
    pb_bytes(2, &type_proto, &mut vi);
    vi
}

fn onnx_metadata_entry(key: &str, value: &str) -> Vec<u8> {
    let mut entry = Vec::new();
    pb_bytes(1, key.as_bytes(), &mut entry);
    pb_bytes(2, value.as_bytes(), &mut entry);
    entry
}

fn build_meta_only_rvc_model(
    pitch_name: Option<&str>,
    pitchf_name: Option<&str>,
    rnd_channels: Option<u64>,
    metadata_json: Option<&str>,
) -> Vec<u8> {
    let mut graph = Vec::new();
    pb_bytes(2, b"meta_test", &mut graph);
    pb_bytes(
        11,
        &onnx_value_info("phone", 1, &[Some(1), None, Some(768)]),
        &mut graph,
    );
    pb_bytes(
        11,
        &onnx_value_info("phone_lengths", 7, &[Some(1)]),
        &mut graph,
    );
    if let Some(name) = pitch_name {
        pb_bytes(11, &onnx_value_info(name, 7, &[Some(1), None]), &mut graph);
    }
    if let Some(name) = pitchf_name {
        pb_bytes(11, &onnx_value_info(name, 1, &[Some(1), None]), &mut graph);
    }
    pb_bytes(11, &onnx_value_info("ds", 7, &[Some(1)]), &mut graph);
    if let Some(ch) = rnd_channels {
        pb_bytes(
            11,
            &onnx_value_info("rnd", 1, &[Some(1), Some(ch), None]),
            &mut graph,
        );
    }
    pb_bytes(
        12,
        &onnx_value_info("audio", 1, &[Some(1), Some(1), None]),
        &mut graph,
    );
    let mut model = Vec::new();
    pb_int(1, 8, &mut model);
    pb_bytes(7, &graph, &mut model);
    if let Some(json) = metadata_json {
        pb_bytes(14, &onnx_metadata_entry("metadata", json), &mut model);
    }
    model
}

#[test]
fn resolve_rvc_io_names_enforces_f0_truth_table_and_aliases() {
    use super::onnx_meta::{read_model_io, RvcIoNames};
    use super::tensorrt::TensorRtSessionProfile;

    let cases = [
        // 1. Both pitch+pitchf, metadata f0=1/true -> Ok(true)
        (
            Some("pitch"),
            Some("pitchf"),
            Some(r#"{"f0": 1, "sr": 40000}"#),
            Some(true),
        ),
        (
            Some("pitch"),
            Some("pitchf"),
            Some(r#"{"f0":true,"sr":40000}"#),
            Some(true),
        ),
        // 2. Both pitch+pitchf, metadata absent or no f0 key -> Ok(true)
        (Some("pitch"), Some("pitchf"), None, Some(true)),
        (
            Some("pitch"),
            Some("pitchf"),
            Some(r#"{"sr": 40000}"#),
            Some(true),
        ),
        // 3. Both pitch+pitchf, metadata f0=0/false -> Err (contradiction)
        (
            Some("pitch"),
            Some("pitchf"),
            Some(r#"{"f0": 0, "sr": 40000}"#),
            None,
        ),
        (
            Some("pitch"),
            Some("pitchf"),
            Some(r#"{"f0":false,"sr":40000}"#),
            None,
        ),
        // 4. Neither pitch nor pitchf, metadata f0=0/false -> Ok(false)
        (None, None, Some(r#"{"f0": 0, "sr": 40000}"#), Some(false)),
        (None, None, Some(r#"{"f0":false,"sr":40000}"#), Some(false)),
        // 5. Neither pitch nor pitchf, metadata absent or no f0 key -> Ok(false)
        (None, None, None, Some(false)),
        (None, None, Some(r#"{"sr": 40000}"#), Some(false)),
        // 6. Neither pitch nor pitchf, metadata f0=1/true -> Err (contradiction)
        (None, None, Some(r#"{"f0": 1, "sr": 40000}"#), None),
        (None, None, Some(r#"{"f0":true,"sr":40000}"#), None),
        // 7. Only pitch present -> Err
        (Some("pitch"), None, None, None),
        (Some("pitch"), None, Some(r#"{"f0": 1}"#), None),
        // 8. Only pitchf present -> Err
        (None, Some("pitchf"), None, None),
        (None, Some("pitchf"), Some(r#"{"f0": 0}"#), None),
        // Exact token matching: "f0":10 must not match "f0":1
        (None, None, Some(r#"{"f0": 10, "sr": 40000}"#), Some(false)),
        // F0-enabled nsff0 alias
        (
            Some("pitch"),
            Some("nsff0"),
            Some(r#"{"f0": 1}"#),
            Some(true),
        ),
    ];

    for (idx, (pitch, pitchf, meta, expected)) in cases.into_iter().enumerate() {
        let bytes = build_meta_only_rvc_model(pitch, pitchf, None, meta);
        with_temp_model(&format!("f0-truth-{idx}"), &bytes, |path| {
            let io = read_model_io(path).unwrap();
            let result = io.resolve_rvc_io_names();
            match expected {
                Some(has_pitch) => {
                    let names = result.unwrap_or_else(|e| panic!("case {idx} failed: {e:#}"));
                    assert_eq!(names.has_pitch, has_pitch, "case {idx}");
                    assert_eq!(names.pitch.is_some(), has_pitch, "case {idx}");
                    assert_eq!(names.pitchf.is_some(), has_pitch, "case {idx}");
                    if has_pitch {
                        assert_eq!(names.pitch.as_deref(), pitch, "case {idx}");
                        assert_eq!(names.pitchf.as_deref(), pitchf, "case {idx}");
                    }
                }
                None => {
                    assert!(result.is_err(), "case {idx} should fail");
                }
            }
        });
    }

    // Non-F0 with and without `rnd` input
    for rnd_ch in [None, Some(192)] {
        let bytes =
            build_meta_only_rvc_model(None, None, rnd_ch, Some(r#"{"f0": 0, "sr": 40000}"#));
        with_temp_model(
            &format!("f0-disabled-rnd-{}", rnd_ch.unwrap_or(0)),
            &bytes,
            |path| {
                let io = read_model_io(path).unwrap();
                let names = io.resolve_rvc_io_names().unwrap();
                assert!(!names.has_pitch);
                assert_eq!(
                    names.rnd.as_ref().map(|r| r.channels),
                    rnd_ch.map(|c| c as i64)
                );
                let profile = TensorRtSessionProfile::rvc(64, 768, &names, None);
                assert!(!profile
                    .fixed_inputs
                    .iter()
                    .any(|s| s.name == "pitch" || s.name == "pitchf"));
                assert!(profile.fixed_inputs.iter().any(|s| s.name == "phone"));
                assert_eq!(
                    profile.fixed_inputs.iter().any(|s| s.name == "rnd"),
                    rnd_ch.is_some()
                );
            },
        );
    }

    // Canonical non-F0 profile omits pitch and pitchf while retaining feats
    let no_f0_profile = TensorRtSessionProfile::rvc(64, 768, &RvcIoNames::canonical_no_f0(), None);
    let input_names: Vec<&str> = no_f0_profile
        .fixed_inputs
        .iter()
        .map(|s| s.name.as_str())
        .collect();
    assert_eq!(input_names, vec!["feats"]);
}

#[cfg(feature = "ort")]
fn onnx_opset(version: u64) -> Vec<u8> {
    let mut opset = Vec::new();
    pb_bytes(1, b"", &mut opset);
    pb_int(2, version, &mut opset);
    opset
}

#[cfg(feature = "ort")]
fn onnx_initializer_raw(name: &str, elem_type: u64, dims: &[u64], raw: &[u8]) -> Vec<u8> {
    let mut tensor = Vec::new();
    for &d in dims {
        pb_int(1, d, &mut tensor);
    }
    pb_int(2, elem_type, &mut tensor);
    pb_bytes(8, name.as_bytes(), &mut tensor);
    pb_bytes(9, raw, &mut tensor);
    tensor
}

#[cfg(feature = "ort")]
fn onnx_attr_int(name: &str, value: i64) -> Vec<u8> {
    let mut attr = Vec::new();
    pb_bytes(1, name.as_bytes(), &mut attr);
    pb_int(3, value as u64, &mut attr);
    pb_int(20, 2, &mut attr); // INT
    attr
}

#[cfg(feature = "ort")]
fn onnx_attr_ints(name: &str, values: &[i64]) -> Vec<u8> {
    let mut attr = Vec::new();
    pb_bytes(1, name.as_bytes(), &mut attr);
    for &v in values {
        pb_int(8, v as u64, &mut attr); // AttributeProto.ints
    }
    pb_int(20, 7, &mut attr); // INTS
    attr
}

#[cfg(feature = "ort")]
fn onnx_node(inputs: &[&str], outputs: &[&str], op_type: &str, attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut node = Vec::new();
    for inp in inputs {
        pb_bytes(1, inp.as_bytes(), &mut node);
    }
    for out in outputs {
        pb_bytes(2, out.as_bytes(), &mut node);
    }
    pb_bytes(4, op_type.as_bytes(), &mut node);
    for attr in attrs {
        pb_bytes(5, attr, &mut node);
    }
    node
}

#[cfg(feature = "ort")]
fn synthetic_contentvec_onnx() -> Vec<u8> {
    let mut graph = Vec::new();
    pb_bytes(2, b"synthetic_contentvec", &mut graph);
    pb_bytes(
        11,
        &onnx_value_info("audio", 1, &[Some(1), None]),
        &mut graph,
    );
    pb_bytes(
        12,
        &onnx_value_info("unit12", 1, &[Some(1), None, Some(768)]),
        &mut graph,
    );

    let axes_raw = 1_i64.to_le_bytes();
    pb_bytes(
        5,
        &onnx_initializer_raw("axes_1", 7, &[1], &axes_raw),
        &mut graph,
    );
    let mut w_raw = Vec::with_capacity(400 * 4);
    for _ in 0..400 {
        w_raw.extend_from_slice(&(1.0f32 / 400.0).to_le_bytes());
    }
    pb_bytes(
        5,
        &onnx_initializer_raw("conv_w", 1, &[1, 1, 400], &w_raw),
        &mut graph,
    );
    let mut repeats_raw = Vec::with_capacity(24);
    for r in [1_i64, 1, 768] {
        repeats_raw.extend_from_slice(&r.to_le_bytes());
    }
    pb_bytes(
        5,
        &onnx_initializer_raw("repeats_768", 7, &[3], &repeats_raw),
        &mut graph,
    );

    pb_bytes(
        1,
        &onnx_node(&["audio", "axes_1"], &["audio_3d"], "Unsqueeze", &[]),
        &mut graph,
    );
    pb_bytes(
        1,
        &onnx_node(
            &["audio_3d", "conv_w"],
            &["conv_out"],
            "Conv",
            &[onnx_attr_ints("strides", &[320])],
        ),
        &mut graph,
    );
    pb_bytes(
        1,
        &onnx_node(
            &["conv_out"],
            &["t_out"],
            "Transpose",
            &[onnx_attr_ints("perm", &[0, 2, 1])],
        ),
        &mut graph,
    );
    pb_bytes(
        1,
        &onnx_node(&["t_out", "repeats_768"], &["unit12"], "Tile", &[]),
        &mut graph,
    );

    let mut model = Vec::new();
    pb_int(1, 8, &mut model);
    pb_bytes(7, &graph, &mut model);
    pb_bytes(8, &onnx_opset(17), &mut model);
    model
}

#[cfg(feature = "ort")]
fn synthetic_rvc_onnx(with_pitch: bool) -> Vec<u8> {
    let mut graph = Vec::new();
    pb_bytes(2, b"synthetic_rvc", &mut graph);
    pb_bytes(
        11,
        &onnx_value_info("phone", 1, &[Some(1), None, Some(768)]),
        &mut graph,
    );
    pb_bytes(
        11,
        &onnx_value_info("phone_lengths", 7, &[Some(1)]),
        &mut graph,
    );
    if with_pitch {
        pb_bytes(
            11,
            &onnx_value_info("pitch", 7, &[Some(1), None]),
            &mut graph,
        );
        pb_bytes(
            11,
            &onnx_value_info("pitchf", 1, &[Some(1), None]),
            &mut graph,
        );
    }
    pb_bytes(11, &onnx_value_info("ds", 7, &[Some(1)]), &mut graph);
    pb_bytes(
        12,
        &onnx_value_info("audio", 1, &[Some(1), Some(1), None]),
        &mut graph,
    );

    let mut repeats_raw = Vec::with_capacity(24);
    for r in [1_i64, 1, 400] {
        repeats_raw.extend_from_slice(&r.to_le_bytes());
    }
    pb_bytes(
        5,
        &onnx_initializer_raw("repeats_400", 7, &[3], &repeats_raw),
        &mut graph,
    );
    let mut shape_raw = Vec::with_capacity(24);
    for s in [1_i64, 1, -1] {
        shape_raw.extend_from_slice(&s.to_le_bytes());
    }
    pb_bytes(
        5,
        &onnx_initializer_raw("out_shape", 7, &[3], &shape_raw),
        &mut graph,
    );
    pb_bytes(
        5,
        &onnx_initializer_raw("plen_scale", 1, &[1], &0.0001_f32.to_le_bytes()),
        &mut graph,
    );
    pb_bytes(
        5,
        &onnx_initializer_raw("zero_f", 1, &[1], &0.0_f32.to_le_bytes()),
        &mut graph,
    );

    pb_bytes(
        1,
        &onnx_node(
            &["phone"],
            &["phone_mean"],
            "ReduceMean",
            &[onnx_attr_ints("axes", &[2]), onnx_attr_int("keepdims", 1)],
        ),
        &mut graph,
    );
    pb_bytes(
        1,
        &onnx_node(&["phone_mean", "repeats_400"], &["tiled"], "Tile", &[]),
        &mut graph,
    );
    pb_bytes(
        1,
        &onnx_node(&["tiled", "out_shape"], &["audio_base"], "Reshape", &[]),
        &mut graph,
    );
    pb_bytes(
        1,
        &onnx_node(
            &["phone_lengths"],
            &["plen_f"],
            "Cast",
            &[onnx_attr_int("to", 1)],
        ),
        &mut graph,
    );
    pb_bytes(
        1,
        &onnx_node(&["plen_f", "plen_scale"], &["plen_bias"], "Mul", &[]),
        &mut graph,
    );
    pb_bytes(
        1,
        &onnx_node(&["ds"], &["ds_f"], "Cast", &[onnx_attr_int("to", 1)]),
        &mut graph,
    );
    pb_bytes(
        1,
        &onnx_node(&["ds_f", "zero_f"], &["ds_zero"], "Mul", &[]),
        &mut graph,
    );
    pb_bytes(
        1,
        &onnx_node(&["audio_base", "plen_bias"], &["audio_b"], "Add", &[]),
        &mut graph,
    );
    let last_audio = if with_pitch { "audio_c" } else { "audio" };
    pb_bytes(
        1,
        &onnx_node(&["audio_b", "ds_zero"], &[last_audio], "Add", &[]),
        &mut graph,
    );
    if with_pitch {
        pb_bytes(
            1,
            &onnx_node(&["pitch"], &["pitch_f"], "Cast", &[onnx_attr_int("to", 1)]),
            &mut graph,
        );
        pb_bytes(
            1,
            &onnx_node(&["pitch_f", "pitchf"], &["p_sum"], "Add", &[]),
            &mut graph,
        );
        pb_bytes(
            1,
            &onnx_node(&["p_sum", "zero_f"], &["p_zero"], "Mul", &[]),
            &mut graph,
        );
        pb_bytes(
            1,
            &onnx_node(&["audio_c", "p_zero"], &["audio"], "Add", &[]),
            &mut graph,
        );
    }

    let mut model = Vec::new();
    pb_int(1, 8, &mut model);
    pb_bytes(7, &graph, &mut model);
    pb_bytes(8, &onnx_opset(17), &mut model);
    let meta = if with_pitch {
        r#"{"f0": 1, "samplingRate": 40000}"#
    } else {
        r#"{"f0": 0, "samplingRate": 40000}"#
    };
    pb_bytes(14, &onnx_metadata_entry("metadata", meta), &mut model);
    model
}

#[cfg(feature = "ort")]
#[test]
fn non_f0_rvc_pipeline_runs_end_to_end_and_f0_model_still_requires_rmvpe() {
    use super::api::VoiceModel;
    use super::pipeline::{F0Config, OutputDynamicsConfig, RvcPipeline, RvcPipelineConfig};
    use crate::model_rvc::NoiseGateShaping;
    use std::time::Duration;

    let embedder_bytes = synthetic_contentvec_onnx();
    let no_f0_bytes = synthetic_rvc_onnx(false);
    let f0_bytes = synthetic_rvc_onnx(true);

    with_temp_model("syn-contentvec", &embedder_bytes, |embedder_path| {
        with_temp_model("syn-rvc-no-f0", &no_f0_bytes, |no_f0_path| {
            let mut pipeline = RvcPipeline::load(RvcPipelineConfig {
                model: no_f0_path,
                embedder: embedder_path,
                embedder_output: Some("unit12"),
                f0_model: None,
                provider: Provider::Cpu,
                gpu_priority: super::GpuPriority::High,
                gpu_device_id: 0,
                sample_rate: 16_000,
                chunk_samples: 8_000,
                speaker_id: 0,
                pitch_shift: 7.0,
                f0: F0Config::default(),
                input_gain: 1.0,
                noise_gate_enabled: false,
                noise_gate_threshold: 0.01,
                noise_gate_shaping: NoiseGateShaping::default(),
                output_extra_ms: 100,
                volume_excluded_ms: 80,
                extra_convert_ms: 100,
                output_gain: 1.0,
                output_dynamics: OutputDynamicsConfig {
                    rms_mix_rate: 1.0,
                    ..OutputDynamicsConfig::default()
                },
                progress: None,
            })
            .unwrap();
            assert!(!pipeline.has_pitch());

            let input = vec![0.0_f32; 8_000];
            let mut out_audio = Vec::new();
            let mut out_pitchf = vec![123.0_f32, 456.0_f32];
            let output = pipeline
                .process(&input, 16_000, &mut out_audio, &mut out_pitchf)
                .unwrap();

            assert!(!out_audio.is_empty());
            assert!(out_audio.iter().all(|s| s.is_finite()));
            // Zero input -> phone_mean == 0, so output equals p_len * 0.0001.
            // Checking the exact value verifies the real feature frame count was bound to p_len.
            assert!(output.feature_frames > 0);
            let expected_bias = output.feature_frames as f32 * 0.0001;
            assert!(
                out_audio.iter().all(|&s| (s - expected_bias).abs() < 1e-5),
                "expected p_len bias {expected_bias}, got first sample {:?}",
                out_audio.first()
            );
            assert!(out_pitchf.is_empty(), "non-F0 must clear out_pitchf");
            assert_eq!(output.pitch_time, Duration::ZERO);
            assert_eq!(output.pitch_frames, 0);
            assert_eq!(output.voiced_ratio, 0.0);

            // Run a second chunk with a non-silent 220 Hz sine to exercise streaming continuity.
            let sine: Vec<f32> = (0..8_000)
                .map(|i| (std::f32::consts::TAU * 220.0 * i as f32 / 16_000.0).sin() * 0.1)
                .collect();
            out_pitchf.extend_from_slice(&[789.0]);
            let output2 = pipeline
                .process(&sine, 16_000, &mut out_audio, &mut out_pitchf)
                .unwrap();
            assert!(!out_audio.is_empty());
            assert!(out_audio.iter().all(|s| s.is_finite()));
            assert!(out_pitchf.is_empty(), "non-F0 must clear out_pitchf");
            assert_eq!(output2.pitch_time, Duration::ZERO);
            assert_eq!(output2.pitch_frames, 0);
            assert_eq!(output2.voiced_ratio, 0.0);
        });

        with_temp_model("syn-rvc-f0", &f0_bytes, |f0_path| {
            let err = match RvcPipeline::load(RvcPipelineConfig {
                model: f0_path,
                embedder: embedder_path,
                embedder_output: Some("unit12"),
                f0_model: None,
                provider: Provider::Cpu,
                gpu_priority: super::GpuPriority::High,
                gpu_device_id: 0,
                sample_rate: 16_000,
                chunk_samples: 8_000,
                speaker_id: 0,
                pitch_shift: 0.0,
                f0: F0Config::default(),
                input_gain: 1.0,
                noise_gate_enabled: false,
                noise_gate_threshold: 0.01,
                noise_gate_shaping: NoiseGateShaping::default(),
                output_extra_ms: 100,
                volume_excluded_ms: 80,
                extra_convert_ms: 100,
                output_gain: 1.0,
                output_dynamics: OutputDynamicsConfig::default(),
                progress: None,
            }) {
                Ok(_) => panic!("F0-enabled model must fail without f0_model"),
                Err(err) => err,
            };
            let msg = format!("{err:#}");
            assert!(
                msg.contains("F0") || msg.contains("RMVPE"),
                "unexpected error message: {msg}"
            );
        });
    });
}
