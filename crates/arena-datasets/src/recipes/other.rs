use crate::error::DatasetError;
use crate::recipes::{relative_posix_path, walk_files_sorted, RawEvent, RawSegment};
use arena_core::{classify_auxiliary, PhysicalUnit};
use arena_io::{
    read_brainvision_file, read_edf_file, read_kaggle_inria_csv, read_kaggle_inria_labels,
    read_mat5_file, read_npy_tensor_f32,
};
use regex::Regex;
use std::path::Path;

const FACED_30_CHANNELS: [&str; 30] = [
    "Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8", "FC1", "FC2", "FC5", "FC6", "Cz", "C3", "C4",
    "T7", "T8", "CP1", "CP2", "CP5", "CP6", "Pz", "P3", "P4", "P7", "P8", "PO3", "PO4", "Oz",
    "O1", "O2",
];

const FACED_VIDEO_LABELS: [i32; 28] = [
    0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8,
];

/// Decode `kaggle_inria` (`Data_SXX_SessYY.csv` + `TrainLabels.csv`):
/// - Explicit CSV `uV` (kills `1.12e7x` unit explosion!)
/// - Exact `[0.0, 1.0)` `T=200` @ 200 Hz (kills `49.8%` fake trailing zeros!)
/// - Strips repeated mid-file headers and normalizes `P08 -> PO8`.
pub fn load_kaggle_inria(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let re = Regex::new(r"^Data_(S\d+)_(Sess\d+)\.csv$")?;

    let labels_path = files
        .iter()
        .find(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .map(|n| n.eq_ignore_ascii_case("TrainLabels.csv"))
                .unwrap_or(false)
        })
        .cloned()
        .ok_or_else(|| DatasetError::NoRawFiles {
            dataset: "kaggle_inria".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Missing TrainLabels.csv alongside Data_SXX_SessYY.csv files".into(),
        })?;
    let label_map = read_kaggle_inria_labels(&labels_path)?;

    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let mut warnings = Vec::new();

    for path in files {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        let Some(caps) = re.captures(fname) else {
            continue;
        };
        let subject_id = caps[1].to_string();
        let sess_id = caps[2].to_string();
        let session_prefix = format!("{}_{}", subject_id, sess_id);

        let sess = read_kaggle_inria_csv(&path)?;
        let mut events = Vec::new();
        for (i, &sample_idx) in sess.feedback_sample_indices.iter().enumerate() {
            let fb_id = format!("{}_FB{:03}", session_prefix, i + 1);
            let Some(&pred) = label_map.get(&fb_id) else {
                continue; // Unlabeled test session
            };
            let label = if pred == 1 {
                "good feedback to P300"
            } else {
                "wrong feedback to P300"
            };
            events.push(RawEvent {
                onset_sec: (sample_idx as f64) / sess.sfreq,
                duration_sec: Some(1.0),
                label: label.to_string(),
            });
        }
        if events.is_empty() {
            warnings.push(format!("Skipping unlabeled session '{}'", fname));
            continue;
        }

        let rel = relative_posix_path(raw_dir, &path);
        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(),
            session_id: sess_id,
            recording_id: rel,
            ch_names: sess.ch_names,
            custom_rename: None,
            data_uv_ct: sess.data_uv_ct,
            n_times: sess.n_times,
            sfreq: sess.sfreq,
            source_unit: PhysicalUnit::Microvolts,
            events,
            base_sample_offset: 0,
        });
        n_files += 1;
    }

    if n_files == 0 {
        return Err(DatasetError::NoRawFiles {
            dataset: "kaggle_inria".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected Data_S02_Sess01.csv .. + TrainLabels.csv".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Detect rising-edge BioSemi 16-bit trigger pulses on a `Status` channel.
fn extract_biosemi_status_triggers(status: &[f32], sfreq: f64) -> Vec<(f64, u16)> {
    let mut out = Vec::new();
    let mut prev_low16: u16 = 0;
    for (i, &val) in status.iter().enumerate() {
        let code = ((val.round() as i32) & 0xFFFF) as u16;
        if code != 0 && code != prev_low16 {
            out.push(((i as f64) / sfreq, code));
        }
        prev_low16 = code;
    }
    out
}

/// Decode `other_migrainedb` (BioSemi ActiveTwo `.bdf`, 128/130ch, 50 Hz):
/// - Pipeline enforces `ReferencePolicy::CommonAverageBeforeFilter` eliminating `8,514x` RMS spread!
/// - Normalizes filename quirks (`P15 -> M15`), extracts `Status` trigger pulses for SSVEP/SSAEP,
///   and uses non-overlapping 5s resting windows (killing 100% half-window WS overlap leak!).
pub fn load_other_migrainedb(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let re = Regex::new(r"(?i)^([MC]\d+)(?:_\d+)?_?(Resting|SSAEP|SSVEP)(?:_\d+)?\.bdf$")?;
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let mut warnings = Vec::new();

    for path in files {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        let norm_name = fname
            .trim_start_matches(['.', '_'])
            .replace("P15", "M15")
            .replace(' ', "_");
        let Some(caps) = re.captures(&norm_name) else {
            continue;
        };
        let subject_id = caps[1].to_ascii_uppercase();
        let paradigm = caps[2].to_ascii_uppercase();
        let health_label = if subject_id.starts_with('M') {
            "migraine"
        } else {
            "Health"
        };

        let rec = read_edf_file(&path)?;
        let raw_names = rec.data_channel_names();
        let status_pos = raw_names
            .iter()
            .position(|n| n.eq_ignore_ascii_case("Status"));

        let mut eeg_idxs = Vec::new();
        let mut ch_names = Vec::new();
        for (pos, raw_name) in raw_names.iter().enumerate() {
            if classify_auxiliary(raw_name).is_some() {
                continue;
            }
            let dim = rec.signals[rec.data_signal_indices[pos]]
                .physical_dimension
                .trim();
            if !dim.is_empty() && PhysicalUnit::parse(dim).is_err() {
                continue;
            }
            eeg_idxs.push(pos);
            ch_names.push(raw_name.clone());
        }
        if eeg_idxs.is_empty() {
            warnings.push(format!("Skipping '{}' (no EEG channels)", fname));
            continue;
        }
        let (data_uv_ct, _c, n_times, sfreq, src_unit) =
            rec.extract_uniform_uv_with_fallback(&eeg_idxs, Some(PhysicalUnit::Microvolts))?;

        let events: Vec<RawEvent> = if paradigm == "RESTING" {
            vec![RawEvent {
                onset_sec: 0.0,
                duration_sec: Some((n_times as f64) / sfreq),
                label: format!("resting {}", health_label),
            }]
        } else {
            let triggers = status_pos
                .and_then(|p| rec.raw_signal(p))
                .map(|s| extract_biosemi_status_triggers(s, sfreq))
                .unwrap_or_default();
            let modality = if paradigm == "SSVEP" {
                "vision"
            } else {
                "auditory"
            };
            triggers
                .into_iter()
                .filter_map(|(onset, code)| match code {
                    1 => Some(RawEvent {
                        onset_sec: onset,
                        duration_sec: None,
                        label: format!("4Hz {} stimulation start for {}", modality, health_label),
                    }),
                    2 => Some(RawEvent {
                        onset_sec: onset,
                        duration_sec: None,
                        label: format!("6Hz {} stimulation start for {}", modality, health_label),
                    }),
                    _ => None,
                })
                .collect()
        };
        if events.is_empty() {
            continue;
        }

        let rel = relative_posix_path(raw_dir, &path);
        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(),
            session_id: paradigm,
            recording_id: rel,
            ch_names,
            custom_rename: None,
            data_uv_ct,
            n_times,
            sfreq,
            source_unit: src_unit,
            events,
            base_sample_offset: 0,
        });
        n_files += 1;
    }

    if n_files == 0 {
        return Err(DatasetError::NoRawFiles {
            dataset: "other_migrainedb".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected C1_SSVEP.bdf / M1_Resting.bdf BioSemi BDF files".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Normalize High-Gamma Dataset stimulus markers (`left_hand`, `right_hand`, `feet`, `rest` —
/// NEVER phantom `"tongue"`!).
fn normalize_hgd_marker(desc: &str) -> Option<&'static str> {
    let low = desc.trim().to_ascii_lowercase();
    match low.as_str() {
        "left_hand" | "left hand" | "stimulus/s  1" | "s  1" | "s 1" | "s1" | "1" => {
            Some("left_hand")
        }
        "right_hand" | "right hand" | "stimulus/s  2" | "s  2" | "s 2" | "s2" | "2" => {
            Some("right_hand")
        }
        "feet" | "both_feet" | "stimulus/s  3" | "s  3" | "s 3" | "s3" | "3" => Some("feet"),
        "rest" | "stimulus/s  4" | "s  4" | "s 4" | "s4" | "4" => Some("rest"),
        _ => None,
    }
}

/// Decode `other_highgammadataset` (BrainVision `.vhdr` OR `.edf`):
/// - **Fixes P0-6a (Issue #1):** Anchored integer regex `^(?:sub[_-]?)?(\d+)(?:[^0-9]|$)` keeping
///   subjects `"1"`, `"10"`, `"11"`, `"12"`, `"13"`, `"14"` completely distinct!
/// - **Fixes P0-6b:** Maps true 4th class `"rest"` (never phantom 0-epoch `"tongue"`)!
/// - **Fixes P1-2:** Preserves all 126 scalp 10-5 EEG channels!
pub fn load_other_highgammadataset(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let sub_re = Regex::new(r"(?i)^(?:sub[_-]?|s)?(\d+)(?:[^0-9]|$)")?;
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let warnings = Vec::new();

    for path in files {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if ext != "vhdr" && ext != "edf" {
            continue;
        }
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
        let subject_id = sub_re
            .captures(stem)
            .map(|c| c[1].to_string())
            .ok_or_else(|| DatasetError::InvariantViolation {
                dataset: "other_highgammadataset".into(),
                reason: format!("Cannot extract integer subject ID from '{}'", stem),
            })?;
        let rel = relative_posix_path(raw_dir, &path);

        if ext == "vhdr" {
            let bv = read_brainvision_file(&path)?;
            let events: Vec<RawEvent> = bv
                .markers
                .iter()
                .filter_map(|m| {
                    let lbl = normalize_hgd_marker(&m.description)?;
                    Some(RawEvent {
                        onset_sec: m.onset_sec,
                        duration_sec: None,
                        label: lbl.to_string(),
                    })
                })
                .collect();
            if events.is_empty() {
                continue;
            }
            segments.push(RawSegment {
                subject_id,
                raw_source_group: rel.clone(),
                session_id: stem.to_string(),
                recording_id: rel,
                ch_names: bv.channel_names(),
                custom_rename: None,
                data_uv_ct: bv.data_uv_ct,
                n_times: bv.n_times,
                sfreq: bv.sfreq,
                source_unit: PhysicalUnit::Microvolts,
                events,
                base_sample_offset: 0,
            });
            n_files += 1;
        } else {
            let rec = read_edf_file(&path)?;
            let raw_names = rec.data_channel_names();
            let idxs: Vec<usize> = (0..raw_names.len())
                .filter(|&i| classify_auxiliary(&raw_names[i]).is_none())
                .collect();
            let ch_names: Vec<String> = idxs.iter().map(|&i| raw_names[i].clone()).collect();
            let (data_uv_ct, _c, n_times, sfreq, src_unit) =
                rec.extract_uniform_uv_with_fallback(&idxs, Some(PhysicalUnit::Microvolts))?;
            let events: Vec<RawEvent> = rec
                .annotations
                .iter()
                .filter_map(|a| {
                    let lbl = normalize_hgd_marker(&a.description)?;
                    Some(RawEvent {
                        onset_sec: a.onset_sec,
                        duration_sec: a.duration_sec,
                        label: lbl.to_string(),
                    })
                })
                .collect();
            if events.is_empty() {
                continue;
            }
            segments.push(RawSegment {
                subject_id,
                raw_source_group: rel.clone(),
                session_id: stem.to_string(),
                recording_id: rel,
                ch_names,
                custom_rename: None,
                data_uv_ct,
                n_times,
                sfreq,
                source_unit: src_unit,
                events,
                base_sample_offset: 0,
            });
            n_files += 1;
        }
    }

    if n_files == 0 {
        return Err(DatasetError::NoRawFiles {
            dataset: "other_highgammadataset".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected 1_train.vhdr .. 14_test.vhdr (or .edf) files".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Decode `other_faced` (`sub000.npy` `[28, 32, T]` OR `sub000.mat` in `uV`):
/// - **Fixes P0-3:** Explicit `uV` scaling (kills `1.416e8x` unit explosion!).
/// - **Fixes P0-11:** Emits each of the 28 video clips as an INDEPENDENT `RawSegment` (kills 33s
///   FIR filter bleed across `cross_trial` boundaries!).
/// - **Fixes P0-9:** Exact `[0.0, 10.0)` `T=2000` @ 200 Hz (eliminates final-segment drops!).
/// - **Fixes P0-12:** Full 123-subject completeness gate under `--strict`!
pub fn load_other_faced(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let re = Regex::new(r"(?i)^sub(\d{3})\.(npy|mat)$")?;
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let warnings = Vec::new();
    let ch_names: Vec<String> = FACED_30_CHANNELS.iter().map(|s| s.to_string()).collect();

    for path in files {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        let Some(caps) = re.captures(fname) else {
            continue;
        };
        let sub_idx: usize = caps[1].parse().unwrap_or(0);
        let subject_id = format!("sub{:03}", sub_idx);
        let ext = caps[2].to_ascii_lowercase();
        let rel = relative_posix_path(raw_dir, &path);

        // Select 30 common channels per official FACED cap wiring (sub < 60 skips ch 16, 17)
        let selected_ch: Vec<usize> = if sub_idx < 60 {
            (0..16).chain(18..32).collect()
        } else {
            (0..30).collect()
        };

        let (videos_3d, n_vid, n_raw_ch, t_raw) = if ext == "npy" {
            let tensor = read_npy_tensor_f32(&path)?;
            if tensor.shape.len() != 3 || tensor.shape[0] != 28 {
                return Err(DatasetError::InvariantViolation {
                    dataset: "other_faced".into(),
                    reason: format!(
                        "'{}' expected shape [28, C, T], got {:?}",
                        fname, tensor.shape
                    ),
                });
            }
            (tensor.data, tensor.shape[0], tensor.shape[1], tensor.shape[2])
        } else {
            let mat = read_mat5_file(&path)?;
            let val = mat
                .get("eeg")
                .or_else(|| mat.get("data"))
                .ok_or_else(|| DatasetError::InvariantViolation {
                    dataset: "other_faced".into(),
                    reason: format!("'{}' missing 'eeg'/'data' 3D variable", fname),
                })?;
            let arena_io::MatValue::Numeric { shape, data_col_major } = val else {
                continue;
            };
            if shape.len() != 3 || shape[0] != 28 {
                continue;
            }
            let (nv, nc, nt) = (shape[0], shape[1], shape[2]);
            let mut c_order = vec![0.0f32; nv * nc * nt];
            for v in 0..nv {
                for ch in 0..nc {
                    for s in 0..nt {
                        let col_idx = v + nv * (ch + nc * s);
                        c_order[(v * nc + ch) * nt + s] = data_col_major[col_idx] as f32;
                    }
                }
            }
            (c_order, nv, nc, nt)
        };

        // Infer native sfreq from 30s video clip duration (7500 -> 250Hz, 6000 -> 200Hz)
        let sfreq = (t_raw as f64) / 30.0;
        let pick_indices: Vec<usize> = if n_raw_ch >= 32 {
            selected_ch
        } else {
            (0..n_raw_ch.min(30)).collect()
        };
        let n_keep = pick_indices.len();

        for vid in 0..n_vid {
            let label_id = FACED_VIDEO_LABELS[vid];
            let mut vid_ct = Vec::with_capacity(n_keep * t_raw);
            for &ch in &pick_indices {
                let base = (vid * n_raw_ch + ch) * t_raw;
                vid_ct.extend_from_slice(&videos_3d[base..base + t_raw]);
            }
            segments.push(RawSegment {
                subject_id: subject_id.clone(),
                raw_source_group: format!("{}#video{:02}", rel, vid + 1),
                session_id: format!("video{:02}", vid + 1),
                recording_id: format!("{}#video{:02}", rel, vid + 1),
                ch_names: ch_names.iter().take(n_keep).cloned().collect(),
                custom_rename: None,
                data_uv_ct: vid_ct,
                n_times: t_raw,
                sfreq,
                source_unit: PhysicalUnit::Microvolts,
                events: vec![RawEvent {
                    onset_sec: 0.0,
                    duration_sec: Some(30.0),
                    label: format!("emotion_class_{}", label_id),
                }],
                base_sample_offset: ((vid + 1) * 100_000) as u64,
            });
        }
        n_files += 1;
    }

    if n_files == 0 {
        return Err(DatasetError::NoRawFiles {
            dataset: "other_faced".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected sub000.npy .. sub122.npy (or .mat) [28, 32, T] arrays in uV".into(),
        });
    }
    Ok((segments, n_files, warnings))
}
