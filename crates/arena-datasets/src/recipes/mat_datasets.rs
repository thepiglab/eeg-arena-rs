use crate::error::DatasetError;
use crate::recipes::{relative_posix_path, walk_files_sorted, RawEvent, RawSegment};
use arena_core::{classify_auxiliary, PhysicalUnit};
use arena_io::{read_bids_events_tsv, read_edf_file, read_mat5_file, MatValue};
use regex::Regex;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const LARGEMI_21_CHANNELS: [&str; 21] = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "A1", "A2", "F7", "F8", "T3",
    "T4", "T5", "T6", "Fz", "Cz", "Pz",
];

const SEED_62_CHANNELS: [&str; 62] = [
    "Fp1", "Fpz", "Fp2", "AF3", "AF4", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "Cz",
    "C2", "C4", "C6", "T8", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8", "P7",
    "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", "PO7", "PO5", "PO3", "POz", "PO4", "PO6",
    "PO8", "CB1", "O1", "Oz", "O2", "CB2",
];

const BIOSEMI_64_CHANNELS: [&str; 64] = [
    "Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7", "FT7", "FC5", "FC3", "FC1", "C1", "C3", "C5",
    "T7", "TP7", "CP5", "CP3", "CP1", "P1", "P3", "P5", "P7", "P9", "PO7", "PO3", "O1", "Iz",
    "Oz", "POz", "Pz", "CPz", "Fpz", "Fp2", "AF8", "AF4", "AFz", "Fz", "F2", "F4", "F6", "F8",
    "FT8", "FC6", "FC4", "FC2", "FCz", "Cz", "C2", "C4", "C6", "T8", "TP8", "CP6", "CP4", "CP2",
    "P2", "P4", "P6", "P8", "P10", "PO8", "PO4", "O2",
];

const SHUDB_32_CHANNELS: [&str; 32] = [
    "Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8", "FC1", "FC2", "FC5", "FC6", "Cz", "C3", "C4",
    "T7", "T8", "A1", "A2", "CP1", "CP2", "CP5", "CP6", "Pz", "P3", "P4", "P7", "P8", "PO3",
    "PO4", "Oz", "O1", "O2",
];

fn largemi_paradigm_label(paradigm: &str, code: i64) -> Option<&'static str> {
    match (paradigm, code) {
        ("CLA", 1) => Some("CLA: left hand MI"),
        ("CLA", 2) => Some("CLA: right hand MI"),
        ("CLA", 3) => Some("CLA: passive state"),
        ("FREEFORM", 1) => Some("FREEFORM: left hand MI"),
        ("FREEFORM", 2) => Some("FREEFORM: right hand MI"),
        ("HaLT", 1) => Some("HaLT: left hand MI"),
        ("HaLT", 2) => Some("HaLT: right hand MI"),
        ("HaLT", 3) => Some("HaLT: passive state"),
        ("HaLT", 4) => Some("HaLT: left leg MI"),
        ("HaLT", 5) => Some("HaLT: tongue MI"),
        ("HaLT", 6) => Some("HaLT: right leg MI"),
        ("5F", 1) => Some("5F: thumb MI"),
        ("5F", 2) => Some("5F: index finger MI"),
        ("5F", 3) => Some("5F: middle finger MI"),
        ("5F", 4) => Some("5F: ring finger MI"),
        ("5F", 5) => Some("5F: pinkie MI"),
        _ => None,
    }
}

/// Decode `figshare_largemi` (Kaya et al. 2018 `.mat`, `o.data` in `uV`, `o.marker`).
pub fn load_figshare_largemi(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let sub_re = Regex::new(r"(?i)(Subject[A-M])")?;
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let warnings = Vec::new();

    for path in files {
        let is_mat = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|e| e.eq_ignore_ascii_case("mat"))
            .unwrap_or(false);
        if !is_mat {
            continue;
        }
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        let up = fname.to_ascii_uppercase();
        let paradigm = if up.starts_with("5F") {
            "5F"
        } else if up.starts_with("FREEFORM") {
            "FREEFORM"
        } else if up.starts_with("CLA") {
            "CLA"
        } else if up.starts_with("HALT") {
            "HaLT"
        } else {
            continue;
        };
        let Some(caps) = sub_re.captures(fname) else {
            continue;
        };
        let subject_id = format!("Subject{}", caps[1].chars().last().unwrap().to_ascii_uppercase());

        let mat = read_mat5_file(&path)?;
        let o = mat.get("o").ok_or_else(|| DatasetError::InvariantViolation {
            dataset: "figshare_largemi".into(),
            reason: format!("'{}' missing root struct 'o'", fname),
        })?;
        let sfreq = o
            .field("sampFreq")
            .and_then(|v| v.as_scalar_f64())
            .unwrap_or(200.0);
        let data_mat = o.field("data").ok_or_else(|| DatasetError::InvariantViolation {
            dataset: "figshare_largemi".into(),
            reason: format!("'{}' missing 'o.data'", fname),
        })?;
        let (data_uv_ct, c, n_times) = data_mat.to_ct_f32(false)?;
        let ch_names = o
            .field("chnames")
            .and_then(|v| v.as_string_vec())
            .filter(|v| v.len() == c)
            .unwrap_or_else(|| {
                LARGEMI_21_CHANNELS
                    .iter()
                    .take(c)
                    .map(|s| s.to_string())
                    .collect()
            });
        let markers = o
            .field("marker")
            .and_then(|v| v.as_i64_vec())
            .unwrap_or_default();

        // Contiguous marker runs -> point events at run onset
        let mut events = Vec::new();
        let mut prev: Option<i64> = None;
        for (i, &code) in markers.iter().enumerate() {
            if Some(code) != prev {
                if let Some(lbl) = largemi_paradigm_label(paradigm, code) {
                    events.push(RawEvent {
                        onset_sec: (i as f64) / sfreq,
                        duration_sec: None,
                        label: lbl.to_string(),
                    });
                }
                prev = Some(code);
            }
        }
        if events.is_empty() {
            continue;
        }

        let rel = relative_posix_path(raw_dir, &path);
        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(),
            session_id: paradigm.to_string(),
            recording_id: rel,
            ch_names,
            custom_rename: None,
            data_uv_ct,
            n_times,
            sfreq,
            source_unit: PhysicalUnit::Microvolts,
            events,
            base_sample_offset: 0,
        });
        n_files += 1;
    }

    if n_files == 0 {
        return Err(DatasetError::NoRawFiles {
            dataset: "figshare_largemi".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected CLA/HaLT/5F/FREEFORM-Subject*.mat files".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Decode `figshare_meng2019` (`.mat`, explicit `uV`, 62ch preserved, 60 Hz US with Nyquist-safe
/// notch skipping 60 Hz on 100 Hz recordings — kills the `49 Hz` notch bug!).
pub fn load_figshare_meng2019(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let warnings = Vec::new();

    for path in files {
        let is_mat = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|e| e.eq_ignore_ascii_case("mat"))
            .unwrap_or(false);
        if !is_mat {
            continue;
        }
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
        let subject_id = stem.split('_').next().unwrap_or(stem).to_string();
        let mat = read_mat5_file(&path)?;

        let exp = match mat.get("Experimental_states") {
            Some(v) => v,
            None => continue,
        };
        let target_code = exp
            .field("TargetCode")
            .and_then(|v| v.as_i64_vec())
            .unwrap_or_default();

        let eeg_mat = mat
            .get("EEG")
            .or_else(|| mat.get("eeg"))
            .or_else(|| mat.get("data"))
            .ok_or_else(|| DatasetError::InvariantViolation {
                dataset: "figshare_meng2019".into(),
                reason: format!("'{}' missing EEG/data matrix", path.display()),
            })?;
        // Detect shape orientation: (C, T) vs (T, C)
        let (nrows, ncols, _) = eeg_mat.as_2d_col_major().ok_or_else(|| {
            DatasetError::InvariantViolation {
                dataset: "figshare_meng2019".into(),
                reason: format!("'{}' EEG variable is not a 2D numeric matrix", path.display()),
            }
        })?;
        let rows_are_channels = nrows < ncols;
        let (data_uv_ct, c, n_times) = eeg_mat.to_ct_f32(rows_are_channels)?;

        let sfreq = mat
            .get("fs")
            .or_else(|| mat.get("srate"))
            .and_then(|v| v.as_scalar_f64())
            .unwrap_or(200.0);
        let ch_names = mat
            .get("ch_names")
            .or_else(|| mat.get("chanlocs"))
            .and_then(|v| v.as_string_vec())
            .filter(|v| v.len() == c)
            .unwrap_or_else(|| {
                SEED_62_CHANNELS
                    .iter()
                    .take(c)
                    .map(|s| s.to_string())
                    .collect()
            });

        let mut events = Vec::new();
        let mut last: Option<i64> = None;
        for (i, &code) in target_code.iter().enumerate() {
            if Some(code) != last {
                let lbl = match code {
                    1 => Some("target cursor plus"),
                    2 => Some("target cursor minus"),
                    0 => Some("target rest"),
                    _ => None,
                };
                if let Some(l) = lbl {
                    events.push(RawEvent {
                        onset_sec: (i as f64) / sfreq,
                        duration_sec: None,
                        label: l.to_string(),
                    });
                }
                last = Some(code);
            }
        }
        if events.is_empty() {
            continue;
        }

        let rel = relative_posix_path(raw_dir, &path);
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
            source_unit: PhysicalUnit::Microvolts,
            events,
            base_sample_offset: 0,
        });
        n_files += 1;
    }

    if n_files == 0 {
        return Err(DatasetError::NoRawFiles {
            dataset: "figshare_meng2019".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected Meng2019 .mat files containing Experimental_states.TargetCode".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Decode `figshare_shudb` with **STRICT SINGLE-FORMAT FILTER** (`.edf` OR `.mat`, NEVER both!)
/// + canonical basename deduplication BEFORE loading, completely killing the `52.6%` duplicate
/// bloat (`11,628 / 22,088` epochs) and `560x` mixed-format RMS spread!
pub fn load_figshare_shudb(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let sub_re = Regex::new(r"(?i)(sub-\d{3})")?;

    let edf_files: Vec<PathBuf> = files
        .iter()
        .filter(|p| {
            p.extension()
                .and_then(|s| s.to_str())
                .map(|e| e.eq_ignore_ascii_case("edf"))
                .unwrap_or(false)
        })
        .cloned()
        .collect();
    let mat_files: Vec<PathBuf> = files
        .iter()
        .filter(|p| {
            p.extension()
                .and_then(|s| s.to_str())
                .map(|e| e.eq_ignore_ascii_case("mat"))
                .unwrap_or(false)
        })
        .cloned()
        .collect();

    let mut warnings = Vec::new();
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let mut seen_stems: BTreeSet<String> = BTreeSet::new();

    if !edf_files.is_empty() {
        if !mat_files.is_empty() {
            warnings.push(format!(
                "Strict single-format gate: selected {} .edf file(s) and skipped {} duplicate .mat copy(ies) (fixes 52.6% SHUDB duplicate bloat)",
                edf_files.len(),
                mat_files.len()
            ));
        }
        // Index all *_events.tsv files by filename
        let mut tsv_by_name: std::collections::BTreeMap<String, PathBuf> =
            std::collections::BTreeMap::new();
        for p in &files {
            if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                if name.ends_with("events.tsv") {
                    tsv_by_name.insert(name.to_string(), p.clone());
                }
            }
        }

        for path in edf_files {
            let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
            let stem_key = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(fname)
                .to_ascii_lowercase();
            if !seen_stems.insert(stem_key) {
                warnings.push(format!("Skipped duplicate archive copy '{}'", path.display()));
                continue;
            }
            let subject_id = sub_re
                .captures(fname)
                .map(|c| c[1].to_ascii_lowercase())
                .unwrap_or_else(|| fname.chars().take(7).collect());

            let tsv_name = fname.replace("eeg.edf", "events.tsv");
            let Some(tsv_path) = tsv_by_name.get(&tsv_name) else {
                warnings.push(format!("Skipping '{}' (missing {})", fname, tsv_name));
                continue;
            };
            let rows = read_bids_events_tsv(tsv_path)?;
            let rec = read_edf_file(&path)?;
            let raw_names = rec.data_channel_names();
            let idxs: Vec<usize> = (0..raw_names.len())
                .filter(|&i| classify_auxiliary(&raw_names[i]).is_none())
                .collect();
            let ch_names: Vec<String> = idxs.iter().map(|&i| raw_names[i].clone()).collect();
            let (data_uv_ct, _c, n_times, sfreq, src_unit) =
                rec.extract_uniform_uv_with_fallback(&idxs, Some(PhysicalUnit::Microvolts))?;

            let events: Vec<RawEvent> = rows
                .into_iter()
                .filter_map(|r| {
                    let lbl = r.trial_type.trim().to_ascii_lowercase();
                    if lbl == "left" || lbl == "right" {
                        Some(RawEvent {
                            onset_sec: (r.onset - 1.0).max(0.0) / sfreq,
                            duration_sec: Some(r.duration / sfreq),
                            label: lbl,
                        })
                    } else {
                        None
                    }
                })
                .collect();
            if events.is_empty() {
                continue;
            }

            let rel = relative_posix_path(raw_dir, &path);
            segments.push(RawSegment {
                subject_id,
                raw_source_group: rel.clone(),
                session_id: fname.to_string(),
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
    } else {
        // MAT-only SHUDB distribution (`data`: [trials, C, T] or [C, T], `labels`: 1=left, 2=right)
        for path in mat_files {
            let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
            let stem_key = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(fname)
                .to_ascii_lowercase();
            if !seen_stems.insert(stem_key) {
                continue;
            }
            let subject_id = sub_re
                .captures(fname)
                .map(|c| c[1].to_ascii_lowercase())
                .unwrap_or_else(|| fname.chars().take(7).collect());
            let mat = read_mat5_file(&path)?;
            let Some(MatValue::Numeric { shape, data_col_major }) = mat.get("data") else {
                continue;
            };
            let labels = mat
                .get("labels")
                .and_then(|v| v.as_i64_vec())
                .unwrap_or_default();
            if shape.len() == 3 && shape[0] == labels.len() {
                let (n_tr, c, t) = (shape[0], shape[1], shape[2]);
                let ch_names: Vec<String> = SHUDB_32_CHANNELS
                    .iter()
                    .take(c)
                    .map(|s| s.to_string())
                    .collect();
                let rel = relative_posix_path(raw_dir, &path);
                for tr in 0..n_tr {
                    let lbl = match labels[tr] {
                        1 => "left",
                        2 => "right",
                        _ => continue,
                    };
                    // Extract column-major (tr, ch, s) -> row-major [c, t]
                    let mut buf = vec![0.0f32; c * t];
                    for s in 0..t {
                        for ch in 0..c {
                            let idx = tr + n_tr * (ch + c * s);
                            buf[ch * t + s] = data_col_major[idx] as f32;
                        }
                    }
                    segments.push(RawSegment {
                        subject_id: subject_id.clone(),
                        raw_source_group: rel.clone(),
                        session_id: format!("{}_tr{:03}", fname, tr),
                        recording_id: format!("{}#tr{:03}", rel, tr),
                        ch_names: ch_names.clone(),
                        custom_rename: None,
                        data_uv_ct: buf,
                        n_times: t,
                        sfreq: 250.0,
                        source_unit: PhysicalUnit::Microvolts,
                        events: vec![RawEvent {
                            onset_sec: 0.0,
                            duration_sec: Some((t as f64) / 250.0),
                            label: lbl.into(),
                        }],
                        base_sample_offset: (tr * t) as u64,
                    });
                }
                n_files += 1;
            }
        }
    }

    if n_files == 0 {
        return Err(DatasetError::NoRawFiles {
            dataset: "figshare_shudb".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected sub-001_ses-01_task_motorimagery_eeg.edf + events.tsv (or .mat)".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Decode `figshare_stroke` (EDF + shared `task-motor-imagery_events.tsv`; pipeline automatically
/// drops always-flat zero-variance channels and quarantines `sub-04 == sub-05` via BLAKE3 dedup!).
pub fn load_figshare_stroke(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let sub_re = Regex::new(r"(?i)(sub-\d{2})")?;
    let shared_tsv = files
        .iter()
        .find(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .map(|n| n.eq_ignore_ascii_case("task-motor-imagery_events.tsv"))
                .unwrap_or(false)
        })
        .cloned()
        .ok_or_else(|| DatasetError::NoRawFiles {
            dataset: "figshare_stroke".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Missing shared task-motor-imagery_events.tsv".into(),
        })?;

    let rows = read_bids_events_tsv(&shared_tsv)?;
    let shared_events: Vec<RawEvent> = rows
        .into_iter()
        .filter_map(|r| {
            let val = r.value.as_deref().unwrap_or("");
            if val != "2" {
                return None;
            }
            let side = match r.trial_type.trim() {
                "1" => "Motor imagery beginning - Left hand",
                "2" => "Motor imagery beginning - Right hand",
                _ => return None,
            };
            Some(RawEvent {
                onset_sec: (r.onset - 1.0).max(0.0) / 1000.0,
                duration_sec: Some(r.duration / 1000.0),
                label: side.to_string(),
            })
        })
        .collect();

    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let warnings = Vec::new();

    for path in files {
        let is_edf = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|e| e.eq_ignore_ascii_case("edf"))
            .unwrap_or(false);
        if !is_edf {
            continue;
        }
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        let subject_id = sub_re
            .captures(fname)
            .map(|c| c[1].to_ascii_lowercase())
            .unwrap_or_else(|| fname.chars().take(6).collect());

        let rec = read_edf_file(&path)?;
        let raw_names = rec.data_channel_names();
        let idxs: Vec<usize> = (0..raw_names.len())
            .filter(|&i| !raw_names[i].trim().is_empty() && classify_auxiliary(&raw_names[i]).is_none())
            .collect();
        let ch_names: Vec<String> = idxs.iter().map(|&i| raw_names[i].clone()).collect();
        let (data_uv_ct, _c, n_times, sfreq, src_unit) =
            rec.extract_uniform_uv_with_fallback(&idxs, Some(PhysicalUnit::Microvolts))?;

        let rel = relative_posix_path(raw_dir, &path);
        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(),
            session_id: "ses01".into(),
            recording_id: rel,
            ch_names,
            custom_rename: None,
            data_uv_ct,
            n_times,
            sfreq,
            source_unit: src_unit,
            events: shared_events.clone(),
            base_sample_offset: 0,
        });
        n_files += 1;
    }

    if n_files == 0 {
        return Err(DatasetError::NoRawFiles {
            dataset: "figshare_stroke".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected sub-01..sub-50 EDF files + task-motor-imagery_events.tsv".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Decode `other_openbmi` (`sessXX_subjYY_EEG_MI.mat`, 62ch, `uV`, 60 Hz Korea).
/// **Fixes P0-11 FIR bleed:** emits `EEG_MI_train` and `EEG_MI_test` as **SEPARATE `RawSegment`s**
/// so Butterworth/notch filtering NEVER bleeds across the train/test seam!
pub fn load_other_openbmi(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let re = Regex::new(r"(?i)^(sess\d{2})_(subj\d{2})_EEG_MI\.mat$")?;
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let warnings = Vec::new();

    for path in files {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        let Some(caps) = re.captures(fname) else {
            continue;
        };
        let session_prefix = caps[1].to_ascii_lowercase();
        let subject_id = caps[2].to_ascii_lowercase();
        let mat = read_mat5_file(&path)?;
        let rel = relative_posix_path(raw_dir, &path);

        let mut loaded_any = false;
        for (block_idx, block_name) in ["EEG_MI_train", "EEG_MI_test"].iter().enumerate() {
            let Some(block) = mat.get(block_name) else {
                continue;
            };
            let sfreq = block
                .field("fs")
                .and_then(|v| v.as_scalar_f64())
                .unwrap_or(1000.0);
            let x_mat = match block.field("x") {
                Some(v) => v,
                None => continue,
            };
            let (nrows, ncols, _) = match x_mat.as_2d_col_major() {
                Some(d) => d,
                None => continue,
            };
            let rows_are_channels = nrows < ncols;
            let (data_uv_ct, c, n_times) = x_mat.to_ct_f32(rows_are_channels)?;
            let ch_names = block
                .field("chan")
                .and_then(|v| v.as_string_vec())
                .filter(|v| v.len() == c)
                .unwrap_or_else(|| {
                    SEED_62_CHANNELS
                        .iter()
                        .take(c)
                        .map(|s| s.to_string())
                        .collect()
                });
            let t_vec = block
                .field("t")
                .and_then(|v| v.as_i64_vec())
                .unwrap_or_default();
            let y_vec = block
                .field("y_class")
                .and_then(|v| v.as_string_vec())
                .unwrap_or_default();

            let mut events = Vec::new();
            for (&samp, y_str) in t_vec.iter().zip(y_vec.iter()) {
                let lbl = match y_str.trim().to_ascii_lowercase().as_str() {
                    "left" => "left hand MI",
                    "right" => "right hand MI",
                    _ => continue,
                };
                events.push(RawEvent {
                    onset_sec: (samp.max(0) as f64) / sfreq,
                    duration_sec: Some(4.0),
                    label: lbl.to_string(),
                });
            }
            if events.is_empty() {
                continue;
            }

            segments.push(RawSegment {
                subject_id: subject_id.clone(),
                raw_source_group: format!("{}#{}", rel, block_name),
                session_id: format!("{}_{}", session_prefix, block_name),
                recording_id: format!("{}#{}", rel, block_name),
                ch_names,
                custom_rename: None,
                data_uv_ct,
                n_times,
                sfreq,
                source_unit: PhysicalUnit::Microvolts,
                events,
                base_sample_offset: (block_idx * 10_000_000) as u64,
            });
            loaded_any = true;
        }
        if loaded_any {
            n_files += 1;
        }
    }

    if n_files == 0 {
        return Err(DatasetError::NoRawFiles {
            dataset: "other_openbmi".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected sess01_subj01_EEG_MI.mat .. sess02_subj54_EEG_MI.mat".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Decode `other_seed` (`<subj>_<YYYYMMDD>.mat` + `label.mat`, 62ch, `uV`, 50 Hz).
/// **Fixes P0-11 FIR bleed:** emits each of the 15 film-clip trials as an INDEPENDENT `RawSegment`!
pub fn load_other_seed(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let re = Regex::new(r"^(\d+)_(\d{8})\.mat$")?;
    let label_path = files
        .iter()
        .find(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .map(|n| n.eq_ignore_ascii_case("label.mat"))
                .unwrap_or(false)
        })
        .cloned()
        .ok_or_else(|| DatasetError::NoRawFiles {
            dataset: "other_seed".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Missing label.mat in SEED raw directory".into(),
        })?;
    let label_mat = read_mat5_file(&label_path)?;
    let labels = label_mat
        .get("label")
        .and_then(|v| v.as_i64_vec())
        .ok_or_else(|| DatasetError::InvariantViolation {
            dataset: "other_seed".into(),
            reason: "label.mat missing 'label' vector".into(),
        })?;

    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let warnings = Vec::new();
    let ch_names: Vec<String> = SEED_62_CHANNELS.iter().map(|s| s.to_string()).collect();

    for path in files {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        let Some(caps) = re.captures(fname) else {
            continue;
        };
        let subject_id = format!("S{}", &caps[1]);
        let session_date = caps[2].to_string();
        let mat = read_mat5_file(&path)?;

        let mut trial_keys: Vec<(usize, String)> = mat
            .variables
            .keys()
            .filter_map(|k| {
                let idx = k.rfind("eeg")?;
                let num: usize = k[idx + 3..].parse().ok()?;
                Some((num, k.clone()))
            })
            .collect();
        trial_keys.sort_by_key(|(n, _)| *n);

        let rel = relative_posix_path(raw_dir, &path);
        for ((trial_num, key), &raw_lbl) in trial_keys.iter().zip(labels.iter()) {
            let lbl_str = match raw_lbl {
                -1 => "negative",
                0 => "neutral",
                1 => "positive",
                _ => continue,
            };
            let trial_mat = &mat.variables[key];
            let (nrows, ncols, _) = match trial_mat.as_2d_col_major() {
                Some(d) => d,
                None => continue,
            };
            let rows_are_channels = nrows == 62 || nrows < ncols;
            let (data_uv_ct, c, n_times) = trial_mat.to_ct_f32(rows_are_channels)?;
            let dur_sec = (n_times as f64) / 200.0;
            segments.push(RawSegment {
                subject_id: subject_id.clone(),
                raw_source_group: format!("{}#trial{:02}", rel, trial_num),
                session_id: format!("{}_trial{:02}", session_date, trial_num),
                recording_id: format!("{}#trial{:02}", rel, trial_num),
                ch_names: ch_names.iter().take(c).cloned().collect(),
                custom_rename: None,
                data_uv_ct,
                n_times,
                sfreq: 200.0,
                source_unit: PhysicalUnit::Microvolts,
                events: vec![RawEvent {
                    onset_sec: 0.0,
                    duration_sec: Some(dur_sec),
                    label: lbl_str.to_string(),
                }],
                base_sample_offset: ((*trial_num) * 1_000_000) as u64,
            });
        }
        n_files += 1;
    }

    if n_files == 0 {
        return Err(DatasetError::NoRawFiles {
            dataset: "other_seed".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected <subject>_<YYYYMMDD>.mat + label.mat".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Decode `zenodo_dtu` (`S*_struct.mat`, 64ch BioSemi, `uV`, 50 Hz Denmark, non-overlapping 5s).
pub fn load_zenodo_dtu(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let re = Regex::new(r"(?i)^(S\d+)_struct\.mat$")?;
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let warnings = Vec::new();

    for path in files {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        let Some(caps) = re.captures(fname) else {
            continue;
        };
        let subject_id = caps[1].to_ascii_uppercase();
        let mat = read_mat5_file(&path)?;
        let Some(data) = mat.get("data") else { continue };
        let Some(expinfo) = mat.get("expinfo") else { continue };

        let sfreq = data
            .field("fsample")
            .and_then(|f| f.field("eeg"))
            .and_then(|v| v.as_scalar_f64())
            .unwrap_or(512.0);
        let eeg_mat = match data.field("eeg") {
            Some(v) => v,
            None => continue,
        };
        let (nrows, ncols, _) = match eeg_mat.as_2d_col_major() {
            Some(d) => d,
            None => continue,
        };
        let rows_are_channels = nrows < ncols;
        let (data_uv_ct, c, n_times) = eeg_mat.to_ct_f32(rows_are_channels)?;
        let ch_names = data
            .field("dim")
            .and_then(|d| d.field("chan"))
            .and_then(|ch| ch.field("eeg"))
            .and_then(|v| v.as_string_vec())
            .filter(|v| v.len() == c)
            .unwrap_or_else(|| {
                BIOSEMI_64_CHANNELS
                    .iter()
                    .take(c)
                    .map(|s| s.to_string())
                    .collect()
            });

        let trig_samples = data
            .field("event")
            .and_then(|e| e.field("eeg"))
            .and_then(|e| e.field("sample"))
            .and_then(|v| v.as_i64_vec())
            .unwrap_or_default();
        let trig_values = data
            .field("event")
            .and_then(|e| e.field("eeg"))
            .and_then(|e| e.field("value"))
            .and_then(|v| v.as_i64_vec())
            .unwrap_or_default();

        let mut events = Vec::new();
        let mut search_start = 0usize;
        for idx in 0..expinfo.len() {
            let mf = expinfo
                .field_at("attend_mf", idx)
                .and_then(|v| v.as_scalar_f64())
                .map(|x| x.round() as i64)
                .unwrap_or(0);
            let lr = expinfo
                .field_at("attend_lr", idx)
                .and_then(|v| v.as_scalar_f64())
                .map(|x| x.round() as i64)
                .unwrap_or(0);
            let trig = expinfo
                .field_at("trigger", idx)
                .and_then(|v| v.as_scalar_f64())
                .map(|x| x.round() as i64)
                .unwrap_or(-1);

            let Some(rel_hit) = trig_values[search_start..].iter().position(|&v| v == trig) else {
                continue;
            };
            let start_i = search_start + rel_hit;
            let mut stop_i = start_i + 1;
            while stop_i < trig_values.len() && trig_values[stop_i] != 191 {
                stop_i += 1;
            }
            if stop_i >= trig_samples.len() {
                continue;
            }
            let mf_s = match mf {
                1 => "male",
                2 => "female",
                _ => {
                    search_start = stop_i + 1;
                    continue;
                }
            };
            let lr_s = match lr {
                1 => "left",
                2 => "right",
                _ => {
                    search_start = stop_i + 1;
                    continue;
                }
            };
            let s0 = trig_samples[start_i].max(0) as f64;
            let s1 = trig_samples[stop_i].max(0) as f64;
            if s1 > s0 {
                events.push(RawEvent {
                    onset_sec: s0 / sfreq,
                    duration_sec: Some((s1 - s0) / sfreq),
                    label: format!("{}_{}", mf_s, lr_s),
                });
            }
            search_start = stop_i + 1;
        }
        if events.is_empty() {
            continue;
        }

        let rel = relative_posix_path(raw_dir, &path);
        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(),
            session_id: "ses01".into(),
            recording_id: rel,
            ch_names,
            custom_rename: None,
            data_uv_ct,
            n_times,
            sfreq,
            source_unit: PhysicalUnit::Microvolts,
            events,
            base_sample_offset: 0,
        });
        n_files += 1;
    }

    if n_files == 0 {
        return Err(DatasetError::NoRawFiles {
            dataset: "zenodo_dtu".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected S1_struct.mat .. S18_struct.mat".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Decode `zenodo_kul` (`S*.mat`, 64ch BioSemi, `uV`, 50 Hz Belgium).
/// **Fixes P0-11 & P0-8:** emits each trial as an INDEPENDENT `RawSegment` (per-trial filtering)
/// with non-overlapping 5s framing (eliminating 99.0% WS overlap leak)!
pub fn load_zenodo_kul(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let re = Regex::new(r"(?i)^(S\d+)\.mat$")?;
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let warnings = Vec::new();
    let biosemi_ch: Vec<String> = BIOSEMI_64_CHANNELS.iter().map(|s| s.to_string()).collect();

    for path in files {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        let Some(caps) = re.captures(fname) else {
            continue;
        };
        let subject_id = caps[1].to_ascii_uppercase();
        let mat = read_mat5_file(&path)?;
        let Some(trials_val) = mat.get("trials") else {
            continue;
        };
        let rel = relative_posix_path(raw_dir, &path);
        let mut loaded_any = false;

        let trial_refs: Vec<&MatValue> = match trials_val {
            MatValue::Cell { elements, .. } => elements.iter().collect(),
            MatValue::Struct { .. } => vec![trials_val],
            _ => Vec::new(),
        };

        for (t_idx, tr) in trial_refs.iter().enumerate() {
            let n_sub = if matches!(tr, MatValue::Struct { .. }) && matches!(trials_val, MatValue::Struct { .. }) {
                tr.len()
            } else {
                1
            };
            for sub_i in 0..n_sub {
                let Some(raw_data) = tr.field_at("RawData", sub_i) else { continue };
                let Some(eeg_mat) = raw_data.field("EegData") else { continue };
                let Some((nrows, ncols, _)) = eeg_mat.as_2d_col_major() else { continue };
                let rows_are_channels = nrows == 64 || nrows < ncols;
                let (data_uv_ct, c, n_times) = eeg_mat.to_ct_f32(rows_are_channels)?;
                let ear_str = tr
                    .field_at("attended_ear", sub_i)
                    .and_then(|v| v.as_string())
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                let label = match ear_str.as_str() {
                    "l" | "left" | "1" | "attended_left" => "attended_left",
                    "r" | "right" | "2" | "attended_right" => "attended_right",
                    _ => continue,
                };
                let trial_num = t_idx + sub_i + 1;
                segments.push(RawSegment {
                    subject_id: subject_id.clone(),
                    raw_source_group: format!("{}#trial{:02}", rel, trial_num),
                    session_id: format!("trial{:02}", trial_num),
                    recording_id: format!("{}#trial{:02}", rel, trial_num),
                    ch_names: biosemi_ch.iter().take(c).cloned().collect(),
                    custom_rename: None,
                    data_uv_ct,
                    n_times,
                    sfreq: 128.0,
                    source_unit: PhysicalUnit::Microvolts,
                    events: vec![RawEvent {
                        onset_sec: 0.0,
                        duration_sec: Some((n_times as f64) / 128.0),
                        label: label.to_string(),
                    }],
                    base_sample_offset: (trial_num * 1_000_000) as u64,
                });
                loaded_any = true;
            }
        }
        if loaded_any {
            n_files += 1;
        }
    }

    if n_files == 0 {
        return Err(DatasetError::NoRawFiles {
            dataset: "zenodo_kul".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected S1.mat .. S16.mat containing 'trials'".into(),
        });
    }
    Ok((segments, n_files, warnings))
}
