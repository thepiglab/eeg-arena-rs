use arena_core::PhysicalUnit;
use arena_datasets::{ingest_dataset, IngestConfig};
use arena_io::{
    write_bdf_file, write_brainvision_files, write_edf_file, write_edf_plus_file, write_gdf_file,
    write_mat5_file, write_npy_tensor_f32, EdfAnnotation, EegBinStore, MatValue,
};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::path::PathBuf;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "arena_datasets_test_{}_{}",
        tag,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Generate realistic multi-channel EEG (~20 uV RMS, alpha + theta + pink-ish broadband).
fn synth_eeg(c: usize, t: usize, sfreq: f64, seed: u64, scale: f64) -> Vec<f32> {
    let mut out = vec![0.0f32; c * t];
    let mut st = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    for ch in 0..c {
        for i in 0..t {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let noise = (((st >> 33) as f64) / (u32::MAX as f64) - 0.5) * 18.0;
            let sec = (i as f64) / sfreq;
            let alpha = 22.0 * (2.0 * PI * (9.5 + 0.1 * ch as f64) * sec + ch as f64).sin();
            let theta = 12.0 * (2.0 * PI * 5.5 * sec + 0.3 * ch as f64).cos();
            out[ch * t + i] = ((alpha + theta + noise) * scale) as f32;
        }
    }
    out
}

#[test]
fn test_bcic_iv_2b_fixes_p0_1_eval_labels_and_02t_sessions() {
    let dir = temp_dir("bcic2b");
    let raw = dir.join("raw");
    let out = dir.join("out");
    std::fs::create_dir_all(&raw).unwrap();

    let sfreq = 250.0;
    let t = 8000; // 32s
    let chs = vec![
        "EEG:C3".into(),
        "EEG:Cz".into(),
        "EEG:C4".into(),
        "EOG:ch01".into(),
        "EOG:ch02".into(),
        "EOG:ch03".into(),
    ];

    // 1. B0102T.gdf: lacks EOG calibration blocks (upstream dropped 100% of this session!)
    let sig_t = synth_eeg(6, t, sfreq, 11, 1.0);
    let evs_t = vec![
        (500, 768u16, 1875u32),
        (750, 769, 0),   // left @ 3s
        (2500, 768, 1875),
        (2750, 770, 0),  // right @ 11s
        (4500, 768, 1875),
        (4750, 769, 0),  // left @ 19s
    ];
    write_gdf_file(&raw.join("B0102T.gdf"), "B01", &chs, PhysicalUnit::Microvolts, sfreq, &sig_t, &evs_t).unwrap();

    // 2. B0104E.gdf: contains 4 Cue-unknown (783) AND 4 BCI-feedback (781) events!
    // Upstream fabricated 8 trials by calling 781=left and 783=right, loading ZERO .mat labels!
    let sig_e = synth_eeg(6, t, sfreq, 22, 1.0);
    let evs_e = vec![
        (750, 783u16, 0u32),
        (1000, 781, 1000),
        (2250, 783, 0),
        (2500, 781, 1000),
        (3750, 783, 0),
        (4000, 781, 1000),
        (5250, 783, 0),
        (5500, 781, 1000),
    ];
    write_gdf_file(&raw.join("B0104E.gdf"), "B01", &chs, PhysicalUnit::Microvolts, sfreq, &sig_e, &evs_e).unwrap();

    // First verify missing .mat HARD-FAILS (refusing silent fabrication!)
    let cfg = IngestConfig {
        allow_partial: true,
        strict: false,
        ..Default::default()
    };
    assert!(ingest_dataset("bcic_iv_2b", &raw, &out, None, &cfg).is_err());

    // Now write exact ground-truth B0104E.mat: classlabel = [2, 2, 2, 1] (3 right, 1 left!)
    let mut vars = BTreeMap::new();
    vars.insert(
        "classlabel".into(),
        MatValue::Numeric {
            shape: vec![4, 1],
            data_col_major: vec![2.0, 2.0, 2.0, 1.0],
        },
    );
    write_mat5_file(&raw.join("B0104E.mat"), &vars, true).unwrap();

    let (manifest, report) = ingest_dataset("bcic_iv_2b", &raw, &out, None, &cfg).unwrap();
    assert!(report.overall_pass);
    assert_eq!(manifest.n_channels, 3);
    assert_eq!(manifest.ch_names, vec!["C3", "Cz", "C4"]);
    assert_eq!(manifest.n_times, 900); // exact [-0.5, 4.0) = 4.5s * 200Hz (ZERO trailing zeros!)
    // Exact 3 trials from B0102T (2 left, 1 right) + 4 trials from B0104E (1 left, 3 right) = 7 total!
    assert_eq!(manifest.n_windows, 7);
    assert_eq!(report.class_counts[&0], 3, "expected 3 left (2 from 02T + 1 from 04E.mat)");
    assert_eq!(report.class_counts[&1], 4, "expected 4 right (1 from 02T + 3 from 04E.mat)");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_bcic_iv_2a_fixes_p0_2_a04t_cascade_and_22ch_pz_p2_poz() {
    let dir = temp_dir("bcic2a");
    let raw = dir.join("raw");
    let out = dir.join("out");
    std::fs::create_dir_all(&raw).unwrap();

    let sfreq = 250.0;
    let t = 6000; // 24s
    // Real A04T.gdf channel headers literally repeat "EEG" 17 times!
    let chs: Vec<String> = vec![
        "EEG-Fz", "EEG", "EEG", "EEG", "EEG", "EEG", "EEG", "EEG-C3", "EEG", "EEG-Cz", "EEG",
        "EEG-C4", "EEG", "EEG", "EEG", "EEG", "EEG", "EEG", "EEG", "EEG-Pz", "EEG", "EEG",
        "EOG-left", "EOG-central", "EOG-right",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    let sig = synth_eeg(25, t, sfreq, 33, 1.0);
    // A04T lacks EOG calibration markers (only 768 + 769..772), which triggered in-place cascade!
    let evs = vec![
        (500, 768u16, 1875u32),
        (750, 769, 0),
        (1500, 768, 1875),
        (1750, 770, 0),
        (2500, 768, 1875),
        (2750, 771, 0),
        (3500, 768, 1875),
        (3750, 772, 0),
    ];
    write_gdf_file(&raw.join("A04T.gdf"), "A04", &chs, PhysicalUnit::Microvolts, sfreq, &sig, &evs).unwrap();

    let cfg = IngestConfig {
        allow_partial: true,
        strict: false,
        ..Default::default()
    };
    let (manifest, report) = ingest_dataset(
        "bcic_iv_2a",
        &raw,
        &out,
        Some("motor_imagery_left_right_foot_tongue_4class"),
        &cfg,
    )
    .unwrap();
    assert!(report.overall_pass);
    assert_eq!(manifest.n_channels, 22, "all 22 EEG channels preserved (not 5!)");
    assert_eq!(manifest.ch_names[19], "Pz");
    assert_eq!(manifest.ch_names[20], "P2");
    assert_eq!(manifest.ch_names[21], "POz");
    assert_eq!(manifest.n_times, 400); // exact [0.5, 2.5) * 200 Hz
    // Exact 1 trial per class — ZERO A04T cascade corruption!
    assert_eq!(report.class_counts[&0], 1);
    assert_eq!(report.class_counts[&1], 1);
    assert_eq!(report.class_counts[&2], 1);
    assert_eq!(report.class_counts[&3], 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_physionet_erpbci_fixes_p0_5_row2_ghijkl_multichar_and_relpath_subjects() {
    let dir = temp_dir("erpbci");
    let raw = dir.join("raw");
    let out = dir.join("out");

    let chs = vec!["Fz".into(), "Cz".into(), "Pz".into(), "Oz".into()];
    let sfreq = 200.0;
    let t = 2400; // 12s

    // 3 distinct subjects ALL sharing identical basename `rc01.edf`!
    for (s_idx, sub) in ["s01", "s02", "s03"].iter().enumerate() {
        let sdir = raw.join(sub);
        std::fs::create_dir_all(&sdir).unwrap();
        let sig = synth_eeg(4, t, sfreq, 100 + s_idx as u64, 1.0);
        // Character 1: #TgtG (Row 2 "GHIJKL"!) -> GHIJKL is seen(1), YZ1234 is unseen(0)
        // Character 2: #TgtZ (Row 5 "YZ1234"!) -> GHIJKL is unseen(0), YZ1234 is seen(1)
        let anns = vec![
            EdfAnnotation { onset_sec: 1.0, duration_sec: None, description: "#TgtG".into() },
            EdfAnnotation { onset_sec: 2.0, duration_sec: None, description: "GHIJKL".into() }, // seen (1)
            EdfAnnotation { onset_sec: 3.5, duration_sec: None, description: "YZ1234".into() }, // unseen (0)
            EdfAnnotation { onset_sec: 5.0, duration_sec: None, description: "#TgtZ".into() },
            EdfAnnotation { onset_sec: 6.0, duration_sec: None, description: "GHIJKL".into() }, // unseen (0)
            EdfAnnotation { onset_sec: 7.5, duration_sec: None, description: "YZ1234".into() }, // seen (1)
        ];
        write_edf_plus_file(
            &sdir.join("rc01.edf"),
            sub,
            "rc01",
            &chs,
            PhysicalUnit::Microvolts,
            sfreq,
            &sig,
            &anns,
        )
        .unwrap();
    }

    let cfg = IngestConfig {
        allow_partial: true,
        strict: false,
        ..Default::default()
    };
    let (manifest, report) = ingest_dataset("physionet_erpbci", &raw, &out, None, &cfg).unwrap();
    assert!(report.overall_pass);
    assert_eq!(report.n_subjects, 3, "must distinguish s01/s02/s03 instead of collapsing to rc01");
    let subs: BTreeSet<String> = manifest.windows.iter().map(|w| w.subject_id.clone()).collect();
    assert_eq!(subs, ["s01", "s02", "s03"].into_iter().map(String::from).collect());
    assert_eq!(manifest.n_times, 180); // exact [-0.1, 0.8) = 0.9s * 200Hz (not 181!)
    // Per subject: 2 target + 2 non-target = 4 epochs -> 12 total (6 seen, 6 unseen)
    assert_eq!(manifest.n_windows, 12);
    assert_eq!(report.class_counts[&0], 6);
    assert_eq!(report.class_counts[&1], 6);

    // Check chronological flip on s01: [1, 0, 0, 1]
    let s01_labels: Vec<i32> = manifest
        .windows
        .iter()
        .filter(|w| w.subject_id == "s01")
        .map(|w| w.label_int.unwrap())
        .collect();
    assert_eq!(s01_labels, vec![1, 0, 0, 1]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_other_highgammadataset_fixes_p0_6_issue1_and_rest_class() {
    let dir = temp_dir("hgd");
    let raw = dir.join("raw");
    let out = dir.join("out");
    std::fs::create_dir_all(&raw).unwrap();

    let chs = vec!["C3".into(), "Cz".into(), "C4".into(), "FFC1h".into(), "CCP2h".into()];
    let sfreq = 200.0;
    let t = 4400; // 22s

    for (i, stem) in ["1_train", "10_train", "11_train", "14_train"].iter().enumerate() {
        let sig = synth_eeg(5, t, sfreq, 200 + i as u64, 1.0);
        write_brainvision_files(
            &raw.join(stem),
            &chs,
            sfreq,
            &sig,
            &[
                ("Stimulus", "left_hand", 200, 1),
                ("Stimulus", "right_hand", 1200, 1),
                ("Stimulus", "feet", 2200, 1),
                ("Stimulus", "rest", 3200, 1),
            ],
        )
        .unwrap();
    }

    let cfg = IngestConfig {
        allow_partial: true,
        strict: false,
        ..Default::default()
    };
    let (manifest, report) = ingest_dataset(
        "other_highgammadataset",
        &raw,
        &out,
        Some("motor_imagery_left_right_feet_rest_4class"),
        &cfg,
    )
    .unwrap();
    assert!(report.overall_pass);
    // Fixes Issue #1: "1", "10", "11", "14" remain 4 distinct subjects (never merged into "1"!)
    let subs: BTreeSet<String> = manifest.windows.iter().map(|w| w.subject_id.clone()).collect();
    assert_eq!(subs, ["1", "10", "11", "14"].into_iter().map(String::from).collect());
    // Fixes phantom 4th class: class 3 ("rest") has 4 epochs (NOT 0 "tongue" epochs!)
    assert_eq!(report.class_counts[&0], 4);
    assert_eq!(report.class_counts[&1], 4);
    assert_eq!(report.class_counts[&2], 4);
    assert_eq!(report.class_counts[&3], 4);
    assert_eq!(manifest.n_times, 900); // exact [-0.5, 4.0) * 200Hz

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_other_migrainedb_biosemi_bdf_car_kills_rms_spread() {
    let dir = temp_dir("migrainedb");
    let raw = dir.join("raw");
    let out = dir.join("out");
    std::fs::create_dir_all(&raw).unwrap();

    let chs = vec!["Fp1".into(), "C3".into(), "Cz".into(), "C4".into(), "O1".into(), "O2".into()];
    let sfreq = 256.0;
    let t = 2560; // 10s

    let mut status = vec![0i32; t];
    status[256] = 1;  // 4Hz at 1.0s
    status[1280] = 2; // 6Hz at 5.0s

    // Subject C1: clean 20 uV RMS scalp EEG
    let sig_c1 = synth_eeg(6, t, sfreq, 301, 1.0);
    write_bdf_file(&raw.join("C1_SSVEP.bdf"), "C1", "ssvep", &chs, PhysicalUnit::Microvolts, sfreq, &sig_c1, Some(&status)).unwrap();

    // Subject M1: identical neural amplitude PLUS massive 25,000 uV BioSemi floating CMS/DRL common-mode wave!
    // Without CAR, M1 RMS is >800x higher than C1 and violates the 100x inter-subject RMS gate!
    let mut sig_m1 = synth_eeg(6, t, sfreq, 302, 1.0);
    for s in 0..t {
        let cm = (25_000.0 * (2.0 * PI * 3.0 * (s as f64) / sfreq).sin()) as f32;
        for ch in 0..6 {
            sig_m1[ch * t + s] += cm;
        }
    }
    write_bdf_file(&raw.join("M1_SSVEP.bdf"), "M1", "ssvep", &chs, PhysicalUnit::Microvolts, sfreq, &sig_m1, Some(&status)).unwrap();

    let cfg = IngestConfig {
        allow_partial: true,
        strict: false,
        ..Default::default()
    };
    let (manifest, report) = ingest_dataset(
        "other_migrainedb",
        &raw,
        &out,
        Some("ssvep_migraine_detection_2class"),
        &cfg,
    )
    .unwrap();
    assert!(report.overall_pass);
    assert!(report.unit_audit.passed, "CAR must bring M1 back to normal scalp uV: {}", report.unit_audit.message);
    assert!(
        report.subject_rms_spread.passed && report.subject_rms_spread.spread_ratio < 2.0,
        "CAR must eliminate BioSemi RMS spread, got {:.2}x",
        report.subject_rms_spread.spread_ratio
    );
    assert_eq!(manifest.n_times, 400); // exact 2.0s @ 200Hz
    assert_eq!(report.class_counts[&0], 2);
    assert_eq!(report.class_counts[&1], 2);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_figshare_shudb_single_format_and_stroke_flat_ch_and_sub04_sub05() {
    // 1. figshare_shudb: BOTH .edf and .mat + nested duplicate copy -> ingests .edf ONCE!
    let dir1 = temp_dir("shudb");
    let raw1 = dir1.join("raw");
    let out1 = dir1.join("out");
    std::fs::create_dir_all(raw1.join("edf")).unwrap();
    std::fs::create_dir_all(raw1.join("dup_copy")).unwrap();

    let chs = vec!["C3".into(), "Cz".into(), "C4".into()];
    let sfreq = 250.0;
    let t = 3000; // 12s
    let sig = synth_eeg(3, t, sfreq, 401, 1.0);
    let edf_name = "sub-001_ses-01_task_motorimagery_eeg.edf";
    write_edf_file(&raw1.join("edf").join(edf_name), "sub-001", "s1", &chs, PhysicalUnit::Microvolts, sfreq, &sig).unwrap();
    // Exact duplicate copy in another folder + bogus .mat copy!
    std::fs::copy(raw1.join("edf").join(edf_name), raw1.join("dup_copy").join(edf_name)).unwrap();
    let mut dummy_mat = BTreeMap::new();
    dummy_mat.insert("data".into(), MatValue::Numeric { shape: vec![1, 1], data_col_major: vec![1.0] });
    write_mat5_file(&raw1.join("sub-001_ses-01_task_motorimagery_eeg.mat"), &dummy_mat, false).unwrap();
    std::fs::write(
        raw1.join("sub-001_ses-01_task_motorimagery_events.tsv"),
        "onset\tduration\ttrial_type\n251\t1000\tleft\n1501\t1000\tright\n",
    )
    .unwrap();

    let cfg = IngestConfig {
        allow_partial: true,
        strict: false,
        ..Default::default()
    };
    let (m1, r1) = ingest_dataset("figshare_shudb", &raw1, &out1, None, &cfg).unwrap();
    assert!(r1.overall_pass);
    assert_eq!(r1.n_files_processed, 1, "must ingest .edf ONCE, skipping .mat and duplicate copy");
    assert_eq!(m1.n_windows, 2);
    let _ = std::fs::remove_dir_all(&dir1);

    // 2. figshare_stroke: always-flat channel O2 + bit-identical sub-04 == sub-05
    let dir2 = temp_dir("stroke");
    let raw2 = dir2.join("raw");
    let out2 = dir2.join("out");
    std::fs::create_dir_all(&raw2).unwrap();

    let chs2 = vec!["C3".into(), "Cz".into(), "C4".into(), "O2".into()];
    let mut sig04 = synth_eeg(4, t, sfreq, 504, 1.0);
    // Make channel 3 (O2) completely flat (0.0) across entire recording!
    for s in 0..t {
        sig04[3 * t + s] = 0.0;
    }
    write_edf_file(&raw2.join("sub-04_task-motor-imagery_eeg.edf"), "sub-04", "s1", &chs2, PhysicalUnit::Microvolts, sfreq, &sig04).unwrap();
    // sub-05 is bit-for-bit identical to sub-04!
    std::fs::copy(
        raw2.join("sub-04_task-motor-imagery_eeg.edf"),
        raw2.join("sub-05_task-motor-imagery_eeg.edf"),
    )
    .unwrap();
    std::fs::write(
        raw2.join("task-motor-imagery_events.tsv"),
        "onset\tduration\ttrial_type\tvalue\n1001\t4000\t1\t2\n6001\t4000\t2\t2\n",
    )
    .unwrap();

    let (m2, r2) = ingest_dataset("figshare_stroke", &raw2, &out2, None, &cfg).unwrap();
    assert!(r2.overall_pass);
    assert_eq!(r2.dropped_flat_channels, vec!["O2"], "flat channel O2 must be auto-dropped");
    assert_eq!(m2.n_channels, 3);
    assert_eq!(r2.n_epochs_extracted, 4);
    assert_eq!(r2.n_duplicates_dropped, 2, "sub-04 == sub-05 duplicate epochs must be quarantined");
    assert_eq!(m2.n_windows, 2);
    let _ = std::fs::remove_dir_all(&dir2);
}

#[test]
fn test_chbmit_chb24_and_sleepedfx_night_merge_and_tuh_eval_and_faced() {
    let cfg = IngestConfig {
        allow_partial: true,
        strict: false,
        ..Default::default()
    };

    // 1. CHB-MIT: chb24 offset+1 summary + chb21 -> chb01 merge!
    let d_chb = temp_dir("chbmit");
    let raw_chb = d_chb.join("raw");
    let out_chb = d_chb.join("out");
    std::fs::create_dir_all(&raw_chb).unwrap();
    let chs_chb = vec!["FP1-F7".into(), "F7-T7".into(), "FZ-CZ".into()];
    let sfreq = 256.0;
    let t = 2560; // 10s
    write_edf_file(&raw_chb.join("chb24_01.edf"), "chb24", "r1", &chs_chb, PhysicalUnit::Microvolts, sfreq, &synth_eeg(3, t, sfreq, 601, 1.0)).unwrap();
    write_edf_file(&raw_chb.join("chb01_01.edf"), "chb01", "r1", &chs_chb, PhysicalUnit::Microvolts, sfreq, &synth_eeg(3, t, sfreq, 602, 1.0)).unwrap();
    write_edf_file(&raw_chb.join("chb21_01.edf"), "chb21", "r1", &chs_chb, PhysicalUnit::Microvolts, sfreq, &synth_eeg(3, t, sfreq, 603, 1.0)).unwrap();
    std::fs::write(
        raw_chb.join("chb24-summary.txt"),
        "File Name: chb24_01.edf\nNumber of Seizures in File: 1\nSeizure 1 Start Time: 4 seconds\nSeizure 1 End Time: 8 seconds\n",
    )
    .unwrap();

    let (m_chb, r_chb) = ingest_dataset("physionet_chbmit", &raw_chb, &out_chb, None, &cfg).unwrap();
    assert!(r_chb.overall_pass);
    assert_eq!(r_chb.class_counts[&1], 2, "must extract both 2s seizure epochs from [4s, 8s] in chb24!");
    let subs: BTreeSet<String> = m_chb.windows.iter().map(|w| w.subject_id.clone()).collect();
    assert_eq!(subs, ["chb01", "chb24"].into_iter().map(String::from).collect(), "chb21 must merge into chb01!");
    let _ = std::fs::remove_dir_all(&d_chb);

    // 2. Sleep-EDFX: SC4001 (Night 1) + SC4002 (Night 2) merge to SC400 + exact 30.0s survives!
    let d_slp = temp_dir("sleepedfx");
    let raw_slp = d_slp.join("raw");
    let out_slp = d_slp.join("out");
    std::fs::create_dir_all(&raw_slp).unwrap();
    let chs_slp = vec!["EEG Fpz-Cz".into(), "EEG Pz-Oz".into()];
    let sf_slp = 100.0;
    let t_slp = 6000; // 60s
    for (rec_p, seed) in [("SC4001", 701u64), ("SC4002", 702u64)] {
        write_edf_file(&raw_slp.join(format!("{}E0-PSG.edf", rec_p)), rec_p, "psg", &chs_slp, PhysicalUnit::Microvolts, sf_slp, &synth_eeg(2, t_slp, sf_slp, seed, 1.0)).unwrap();
        let anns = vec![
            EdfAnnotation { onset_sec: 0.0, duration_sec: Some(30.0), description: "Sleep stage W".into() },
            EdfAnnotation { onset_sec: 30.0, duration_sec: Some(30.0), description: "Sleep stage 2".into() },
        ];
        write_edf_plus_file(&raw_slp.join(format!("{}EC-Hypnogram.edf", rec_p)), rec_p, "hyp", &["Fpz-Cz".into()], PhysicalUnit::Microvolts, sf_slp, &synth_eeg(1, 200, sf_slp, seed, 1.0), &anns).unwrap();
    }
    let (m_slp, r_slp) = ingest_dataset("physionet_sleepedfx", &raw_slp, &out_slp, Some("sleep_wake_detection_30s_2class"), &cfg).unwrap();
    assert!(r_slp.overall_pass);
    assert_eq!(r_slp.n_subjects, 1, "SC4001 & SC4002 must merge into canonical SC400");
    assert_eq!(m_slp.windows[0].subject_id, "SC400");
    assert_eq!(m_slp.n_windows, 4, "all exact 30.0s stages must survive >= 30.0 - 1e-6");
    assert_eq!(m_slp.n_times, 6000);
    let _ = std::fs::remove_dir_all(&d_slp);

    // 3. TUEV: eval/004 class-named filenames map to true patient `eval_004` + conflicting .rec dropped!
    let d_tuev = temp_dir("tuev");
    let raw_tuev = d_tuev.join("raw").join("eval").join("004");
    let out_tuev = d_tuev.join("out");
    std::fs::create_dir_all(&raw_tuev).unwrap();
    let chs_tuh = vec!["EEG FP1-REF".into(), "EEG FP2-REF".into(), "EEG C3-REF".into(), "EEG C4-REF".into(), "EEG 26-REF".into()];
    let sf_tuh = 250.0;
    let t_tuh = 2500; // 10s
    write_edf_file(&raw_tuev.join("gped_004_a_3.edf"), "004", "r1", &chs_tuh, PhysicalUnit::Microvolts, sf_tuh, &synth_eeg(5, t_tuh, sf_tuh, 801, 1.0)).unwrap();
    std::fs::write(raw_tuev.join("gped_004_a_3.rec"), "0,2.0,3.0,2\n1,2.0,3.0,2\n0,5.0,6.0,2\n1,5.0,6.0,3\n").unwrap();
    write_edf_file(&raw_tuev.join("bckg_004_a_.edf"), "004", "r2", &chs_tuh, PhysicalUnit::Microvolts, sf_tuh, &synth_eeg(5, t_tuh, sf_tuh, 802, 1.0)).unwrap();
    std::fs::write(raw_tuev.join("bckg_004_a_.rec"), "0,2.0,3.0,6\n1,2.0,3.0,6\n").unwrap();

    let (m_tuev, r_tuev) = ingest_dataset("tuh_eeg_events", &d_tuev.join("raw"), &out_tuev, Some("epileptiform_event_detection_2class"), &cfg).unwrap();
    assert!(r_tuev.overall_pass);
    assert_eq!(r_tuev.n_subjects, 1);
    assert_eq!(m_tuev.windows[0].subject_id, "eval_004");
    assert_eq!(m_tuev.n_channels, 4, "EEG 26-REF aux channel must be excluded cleanly");
    assert_eq!(m_tuev.n_windows, 2, "deduplicated per-channel agreement = 2, conflicting [5,6] dropped");
    assert_eq!(m_tuev.n_times, 300); // exact [-0.5, 1.0) = 1.5s @ 200Hz
    let _ = std::fs::remove_dir_all(&d_tuev);

    // 4. FACED: per-trial independent filtering + exact T=2000 yielding all 28*3 = 84 epochs!
    let d_fac = temp_dir("faced");
    let raw_fac = d_fac.join("raw");
    let out_fac = d_fac.join("out");
    std::fs::create_dir_all(&raw_fac).unwrap();
    let t_vid = 6000; // 30s @ 200Hz
    let mut tensor = Vec::with_capacity(28 * 32 * t_vid);
    for v in 0..28 {
        tensor.extend(synth_eeg(32, t_vid, 200.0, 900 + v as u64, 1.0));
    }
    write_npy_tensor_f32(&raw_fac.join("sub000.npy"), &[28, 32, t_vid], &tensor).unwrap();
    let (m_fac, r_fac) = ingest_dataset("other_faced", &raw_fac, &out_fac, None, &cfg).unwrap();
    assert!(r_fac.overall_pass);
    assert_eq!(m_fac.n_channels, 30);
    assert_eq!(m_fac.n_times, 2000);
    assert_eq!(m_fac.n_windows, 84, "ALL 28*3 = 84 segments preserved (zero final-segment drops!)");
    // Open back via mmap EegBinStore and verify Blake3 checksum!
    let store = EegBinStore::open(std::path::Path::new(&r_fac.out_meta_path)).unwrap();
    store.verify_checksum().unwrap();
    let _ = std::fs::remove_dir_all(&d_fac);
}

#[test]
fn test_bcic_iv_1_tenth_uv_59ch_and_paradigm_filtering() {
    let dir = temp_dir("bcic1");
    let raw = dir.join("raw");
    let out = dir.join("out");
    std::fs::create_dir_all(&raw).unwrap();

    let ch59: Vec<String> = [
        "AF3", "AF4", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "FC5", "FC3", "FC1", "FCz",
        "FC2", "FC4", "FC6", "CFC7", "CFC5", "CFC3", "CFC1", "CFC2", "CFC4", "CFC6", "CFC8",
        "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8", "CCP7", "CCP5", "CCP3", "CCP1",
        "CCP2", "CCP4", "CCP6", "CCP8", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "P5",
        "P3", "P1", "Pz", "P2", "P4", "P6", "PO1", "PO2", "O1", "O2",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    let sf = 200.0;
    let t = 2000; // 10s
    let make_mat = |fname: &str, cls_a: &str, cls_b: &str, seed: u64| {
        // Store signal in 0.1 uV units (10x uV -> e.g. ~200 in raw int16 = 20 uV!)
        let sig_01uv = synth_eeg(59, t, sf, seed, 10.0);
        // MATLAB cnt is (T, C) column-major: column ch is contiguous length T (exact match!)
        let cnt_col_major: Vec<f64> = sig_01uv.iter().map(|&v| v as f64).collect();
        let mut mrk = BTreeMap::new();
        mrk.insert("pos".into(), vec![MatValue::Numeric { shape: vec![1, 2], data_col_major: vec![200.0, 1000.0] }]);
        mrk.insert("y".into(), vec![MatValue::Numeric { shape: vec![1, 2], data_col_major: vec![-1.0, 1.0] }]);
        let mut nfo = BTreeMap::new();
        nfo.insert("fs".into(), vec![MatValue::Numeric { shape: vec![1, 1], data_col_major: vec![sf] }]);
        nfo.insert(
            "classes".into(),
            vec![MatValue::Cell {
                shape: vec![1, 2],
                elements: vec![
                    MatValue::Char { shape: vec![1, cls_a.len()], rows: vec![cls_a.into()] },
                    MatValue::Char { shape: vec![1, cls_b.len()], rows: vec![cls_b.into()] },
                ],
            }],
        );
        nfo.insert(
            "clab".into(),
            vec![MatValue::Cell {
                shape: vec![1, 59],
                elements: ch59
                    .iter()
                    .map(|c| MatValue::Char { shape: vec![1, c.len()], rows: vec![c.clone()] })
                    .collect(),
            }],
        );
        let mut vars = BTreeMap::new();
        vars.insert("cnt".into(), MatValue::Numeric { shape: vec![t, 59], data_col_major: cnt_col_major });
        vars.insert("mrk".into(), MatValue::Struct { shape: vec![1, 1], fields: mrk });
        vars.insert("nfo".into(), MatValue::Struct { shape: vec![1, 1], fields: nfo });
        write_mat5_file(&raw.join(fname), &vars, true).unwrap();
    };

    // ds1a = left/foot (must be excluded from left_right!), ds1b = left/right
    make_mat("BCICIV_calib_ds1a_1000Hz.mat", "left", "foot", 101);
    make_mat("BCICIV_calib_ds1b_1000Hz.mat", "left", "right", 102);

    let cfg = IngestConfig {
        allow_partial: true,
        strict: false,
        ..Default::default()
    };
    let (m_lr, r_lr) = ingest_dataset("bcic_iv_1", &raw, &out, Some("motor_imagery_left_right_2class"), &cfg).unwrap();
    assert!(r_lr.overall_pass);
    assert_eq!(m_lr.n_channels, 59, "all 59 channels incl. CFC7/8 & CCP7/8 preserved");
    assert_eq!(r_lr.n_subjects, 1, "ds1a (left/foot) must NOT leak single-class left trials into left_right!");
    assert_eq!(m_lr.windows[0].subject_id, "ds1b");
    assert_eq!(r_lr.class_counts[&0], 1);
    assert_eq!(r_lr.class_counts[&1], 1);
    assert!(r_lr.unit_audit.median_rms_uv < 100.0, "0.1uV scale must yield ~15-25 uV, got {}", r_lr.unit_audit.median_rms_uv);

    let _ = std::fs::remove_dir_all(&dir);
}
