//! Full pure-Rust end-to-end integration test:
//! EDF write -> EDF read -> Strict channel resolution -> Physical unit validation ->
//! Auto 50/60 Hz notch + 4th-order Butterworth + anti-aliased resampling -> Exact window framing ->
//! Atomic `.eegbin` + `.meta.json` write -> Mmap zero-copy open + Blake3 verification ->
//! Leak-proof 5-fold Cross-Subject splits + Duplicate Gate -> Multi-threaded L-BFGS probe + metrics!

use arena_core::{
    audit_signal_units, exact_window_samples, resolve_channels, ChannelPolicy, PhysicalUnit,
    ProvenanceMetadata, TaskType, UnitBounds,
};
use arena_dsp::{preprocess_recording, DspConfig, LineNoisePolicy};
use arena_io::{read_edf_file, write_edf_file, EegBinStore, EegBinWriter, NewWindowMeta};
use arena_probe::{evaluate_classification_folds, ProbeConfig};
use arena_splits::{generate_splits, DuplicatePolicy, SplitConfig, SplitMode};
use std::f64::consts::PI;

#[test]
fn test_full_pure_rust_pipeline_edf_to_probe() {
    let tmp = std::env::temp_dir().join(format!("eeg_arena_rs_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let raw_ch_names: Vec<String> = vec![
        "EEG Fp1-REF",
        "EEG Fp2-REF",
        "EEG F3-REF",
        "EEG F4-REF",
        "EEG C3-REF",
        "EEG C4-REF",
        "EEG P3-REF",
        "EEG P4-REF",
        "EEG O1-REF",
        "EEG O2-REF",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    let ch_rep = resolve_channels(&raw_ch_names, None, ChannelPolicy::Strict).unwrap();
    assert_eq!(ch_rep.resolved_eeg.len(), 10);

    let sfreq_in = 250.0;
    let sfreq_out = 200.0;
    let window_sec = 2.0;
    let t_win = exact_window_samples(sfreq_out, window_sec).unwrap();
    assert_eq!(t_win, 400);

    let stem = tmp.join("synth_clinical");
    let prov = ProvenanceMetadata {
        generator: "e2e-test".into(),
        mode: "native_dsp".into(),
        source_unit: PhysicalUnit::Microvolts,
        unit_scale_applied: 1.0,
        bandpass_hz: Some((1.0, 45.0)),
        notch_applied_hz: vec![60.0],
        detected_line_noise_hz: Some(60.0),
        off_by_one_stripped: false,
        notes: vec![],
    };

    let mut writer = EegBinWriter::create(
        &stem,
        "synth_clinical",
        "alpha_vs_beta",
        TaskType::Binary,
        10,
        t_win,
        sfreq_out,
        ch_rep.canonical_names(),
        ch_rep.resolved_eeg.iter().map(|c| c.coords6).collect(),
        vec!["alpha".into(), "beta".into()],
        PhysicalUnit::Microvolts,
        prov,
    )
    .unwrap();

    let dsp_cfg = DspConfig {
        filter_order: 4,
        low_cut_hz: Some(1.0),
        high_cut_hz: Some(70.0),
        line_noise: LineNoisePolicy::default(), // Auto-detect 60 Hz US hum!
        target_sfreq: Some(sfreq_out),
        common_average_ref: false,
    };

    // Synthesize 10 distinct subjects, each with an EDF file containing 6 windows (12s @ 250 Hz)
    for sub in 0..10usize {
        let edf_path = tmp.join(format!("S{:02}.edf", sub));
        let t_raw = 12 * 250; // 12 seconds
        let mut raw_uv = vec![0.0f32; 10 * t_raw];
        let mut st = (sub as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);

        for ch in 0..10 {
            for i in 0..t_raw {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                let noise = (((st >> 33) as f64) / (u32::MAX as f64) - 0.5) * 6.0;
                let sec = (i as f64) / sfreq_in;
                let win_idx = i / (2 * 250); // 2s segments -> alternating class 0 / class 1
                let cls = (sub + win_idx) % 2;
                let neural = if cls == 0 {
                    24.0 * (2.0 * PI * 10.0 * sec + 0.1 * ch as f64).sin()
                } else {
                    24.0 * (2.0 * PI * 22.0 * sec + 0.1 * ch as f64).sin()
                };
                // Inject strong US 60 Hz hum that Auto-Notch must detect & remove!
                let hum = 30.0 * (2.0 * PI * 60.0 * sec).sin();
                raw_uv[ch * t_raw + i] = (neural + hum + noise) as f32;
            }
        }

        write_edf_file(
            &edf_path,
            &format!("S{:02}", sub),
            "rec1",
            &raw_ch_names,
            PhysicalUnit::Microvolts,
            sfreq_in,
            &raw_uv,
        )
        .unwrap();

        let rec = read_edf_file(&edf_path).unwrap();
        let (uv, c, t_r, sf, _) = rec.extract_uniform_uv(&(0..10).collect::<Vec<_>>()).unwrap();
        let proc = preprocess_recording(&uv, c, t_r, sf, &dsp_cfg).unwrap();
        assert_eq!(proc.line_noise.detected_hz, Some(60.0));
        assert_eq!(proc.n_times, 12 * 200);

        for w_idx in 0..6usize {
            let start = w_idx * t_win;
            let mut win_buf = Vec::with_capacity(c * t_win);
            for ch in 0..c {
                win_buf.extend_from_slice(&proc.data[ch * proc.n_times + start..ch * proc.n_times + start + t_win]);
            }
            let cls = ((sub + w_idx) % 2) as i32;
            writer
                .push_window(
                    &win_buf,
                    NewWindowMeta {
                        subject_id: format!("S{:02}", sub),
                        raw_source_group: format!("S{:02}_run1", sub),
                        session_id: "ses1".into(),
                        recording_id: format!("S{:02}", sub),
                        start_sample: start as u64,
                        label_int: Some(cls),
                        label_float: None,
                        quarantined: false,
                    },
                )
                .unwrap();
        }
    }

    let manifest = writer.finish().unwrap();
    assert_eq!(manifest.n_windows, 60);

    // Zero-copy mmap open + Blake3 checksum + unit audit
    let store = EegBinStore::open(&stem.with_extension("meta.json")).unwrap();
    store.verify_checksum().unwrap();
    let unit_rep = audit_signal_units(
        store.as_f32_slice(),
        60,
        10,
        t_win,
        PhysicalUnit::Microvolts,
        &UnitBounds::default(),
    )
    .unwrap();
    assert!(unit_rep.passed, "unit audit failed: {}", unit_rep.message);

    // Leak-proof 5-fold Cross-Subject splits
    let split_manifest = generate_splits(
        "synth_clinical",
        &store.manifest.windows,
        &SplitConfig {
            mode: SplitMode::CrossSubject,
            k_folds: 5,
            seed: 42,
            duplicate_policy: DuplicatePolicy::FailOnCrossSubject,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(split_manifest.folds.len(), 5);
    assert!(split_manifest.integrity_verified);

    // Extract simple alpha/beta bandpower features [60, 20] from mmap windows and run 5-fold probe
    let dim = 20usize;
    let mut feats = vec![0.0f32; 60 * dim];
    let mut labels = vec![0usize; 60];
    for i in 0..60 {
        let win = store.window_slice(i);
        labels[i] = store.manifest.windows[i].label_int.unwrap() as usize;
        for ch in 0..10 {
            let sig: Vec<f64> = win[ch * t_win..(ch + 1) * t_win]
                .iter()
                .map(|&v| v as f64)
                .collect();
            let (freqs, psd) = arena_dsp::welch_psd_real(&sig, sfreq_out);
            let p_alpha: f64 = freqs
                .iter()
                .zip(psd.iter())
                .filter(|(&f, _)| (8.0..=13.0).contains(&f))
                .map(|(_, &p)| p)
                .sum();
            let p_beta: f64 = freqs
                .iter()
                .zip(psd.iter())
                .filter(|(&f, _)| (18.0..=26.0).contains(&f))
                .map(|(_, &p)| p)
                .sum();
            feats[i * dim + ch * 2] = (p_alpha + 1e-6).ln() as f32;
            feats[i * dim + ch * 2 + 1] = (p_beta + 1e-6).ln() as f32;
        }
    }

    let eval = evaluate_classification_folds(
        &feats,
        &labels,
        60,
        dim,
        2,
        &split_manifest.folds,
        &ProbeConfig::default(),
    )
    .unwrap();

    assert_eq!(eval.n_folds, 5);
    assert!(
        eval.balanced_accuracy_ci95.mean > 0.95,
        "expected >95% BalAcc on clean alpha vs beta, got {:.4}",
        eval.balanced_accuracy_ci95.mean
    );
    assert!(eval.auroc_ci95.as_ref().unwrap().mean > 0.98);

    let _ = std::fs::remove_dir_all(&tmp);
}
