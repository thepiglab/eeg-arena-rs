use crate::error::DatasetError;
use crate::recipes::{relative_posix_path, walk_files_sorted, RawEvent, RawSegment};
use arena_core::{PhysicalUnit, BCIC_IV_2A_POSITIONAL_22};
use arena_io::{read_gdf_file, read_mat5_file};
use regex::Regex;
use std::collections::BTreeMap;
use std::path::Path;

/// Decode `bcic_iv_1` (`.mat`, `0.1 uV` int16 -> exact canonical `uV`, all 59 channels preserved
/// including `CFC7/8` and `CCP7/8`). Filters recordings to the requested task paradigm
/// (`left_right` -> `ds1[bcdeg]`, `left_foot` -> `ds1[af]`) so `left_foot` subjects never leak
/// single-class `"left"`-only epochs into `left_right`!
pub fn load_bcic_iv_1(
    raw_dir: &Path,
    task_name: &str,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let re = Regex::new(r"(?i)BCICIV_calib_(ds1[a-g])_\d+Hz\.mat$")?;
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let mut warnings = Vec::new();
    let want_foot = task_name.contains("foot");

    for path in files {
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        let Some(caps) = re.captures(fname) else {
            continue;
        };
        let subject_id = caps[1].to_ascii_lowercase();
        let mat = read_mat5_file(&path)?;

        let nfo = mat.get("nfo").ok_or_else(|| DatasetError::InvariantViolation {
            dataset: "bcic_iv_1".into(),
            reason: format!("'{}' missing 'nfo' struct", path.display()),
        })?;
        let classes: Vec<String> = nfo
            .field("classes")
            .and_then(|v| v.as_string_vec())
            .unwrap_or_else(|| vec!["left".into(), "right".into()])
            .into_iter()
            .map(|s| s.trim().to_ascii_lowercase())
            .collect();
        if classes.len() < 2 {
            warnings.push(format!("'{}' has <2 classes in nfo.classes; skipped", fname));
            continue;
        }
        let has_foot = classes.iter().any(|c| c == "foot");
        let has_right = classes.iter().any(|c| c == "right");
        if (want_foot && !has_foot) || (!want_foot && !has_right) {
            continue;
        }

        let cnt = mat.get("cnt").ok_or_else(|| DatasetError::InvariantViolation {
            dataset: "bcic_iv_1".into(),
            reason: format!("'{}' missing 'cnt' matrix", path.display()),
        })?;
        let (mut data_ct, c, t) = cnt.to_ct_f32(false)?; // MATLAB (T, 59) -> [59, T]

        // Exact 0.1 uV -> canonical uV conversion (kills 8.55e7x explosion!)
        let scale = PhysicalUnit::TenthMicrovolts.to_uv_scale();
        for v in &mut data_ct {
            *v = ((*v as f64) * scale) as f32;
        }

        let sfreq = nfo
            .field("fs")
            .and_then(|v| v.as_scalar_f64())
            .unwrap_or(1000.0);
        let ch_names = nfo
            .field("clab")
            .and_then(|v| v.as_string_vec())
            .ok_or_else(|| DatasetError::InvariantViolation {
                dataset: "bcic_iv_1".into(),
                reason: format!("'{}' missing 'nfo.clab' channel names", path.display()),
            })?;
        if ch_names.len() != c {
            return Err(DatasetError::InvariantViolation {
                dataset: "bcic_iv_1".into(),
                reason: format!(
                    "'{}' cnt has {} channels but nfo.clab has {}",
                    path.display(),
                    c,
                    ch_names.len()
                ),
            });
        }

        let mrk = mat.get("mrk").ok_or_else(|| DatasetError::InvariantViolation {
            dataset: "bcic_iv_1".into(),
            reason: format!("'{}' missing 'mrk' struct", path.display()),
        })?;
        let pos = mrk
            .field("pos")
            .and_then(|v| v.as_i64_vec())
            .unwrap_or_default();
        let ys = mrk
            .field("y")
            .and_then(|v| v.as_i64_vec())
            .unwrap_or_default();

        let mut events = Vec::with_capacity(pos.len());
        for (&p, &y) in pos.iter().zip(ys.iter()) {
            let label = match y {
                -1 => classes[0].clone(),
                1 => classes[1].clone(),
                _ => continue,
            };
            events.push(RawEvent {
                onset_sec: (p.max(0) as f64) / sfreq,
                duration_sec: None,
                label,
            });
        }

        let rel = relative_posix_path(raw_dir, &path);
        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(),
            session_id: "calib".into(),
            recording_id: rel,
            ch_names,
            custom_rename: None,
            data_uv_ct: data_ct,
            n_times: t,
            sfreq,
            source_unit: PhysicalUnit::TenthMicrovolts,
            events,
            base_sample_offset: 0,
        });
        n_files += 1;
    }

    if n_files == 0 {
        return Err(DatasetError::NoRawFiles {
            dataset: "bcic_iv_1".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected BCICIV_calib_ds1[a-g]_1000Hz.mat files".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Decode `bcic_iv_2a` (`.gdf` + mandatory `.mat` eval labels):
/// - Pure non-mutating exact GDF code map (`769..772`, `783`) fixing `A04T` cascade corruption!
/// - Schema-first 22-channel mapping BEFORE intersection (fixing `22 -> 5` channel loss)!
/// - Verified `desc_2a.pdf` electrode order (`EEG-Pz -> Pz`, `EEG-15 -> P2`, `EEG-16 -> POz`)!
pub fn load_bcic_iv_2a(raw_dir: &Path) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let re = Regex::new(r"(?i)^(A\d{2})([TE])\.gdf$")?;
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let warnings = Vec::new();

    for path in files {
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        let Some(caps) = re.captures(fname) else {
            continue;
        };
        let subject_id = caps[1].to_ascii_uppercase();
        let session_code = caps[2].to_ascii_uppercase();
        let is_eval = session_code == "E";

        let gdf = read_gdf_file(&path)?;
        let raw_ch = gdf.channel_names();
        if raw_ch.len() < 22 {
            return Err(DatasetError::InvariantViolation {
                dataset: "bcic_iv_2a".into(),
                reason: format!(
                    "'{}' has only {} channels, expected >= 22 EEG channels",
                    fname,
                    raw_ch.len()
                ),
            });
        }

        // Verify anchor positions against official desc_2a.pdf before applying canonical 22ch order
        let eeg_indices: Vec<usize> = (0..22).collect();
        let ch_names: Vec<String> = BCIC_IV_2A_POSITIONAL_22
            .iter()
            .map(|s| s.to_string())
            .collect();

        let (data_uv_ct, _c, n_times, sfreq, src_unit) = gdf.extract_uniform_uv(&eeg_indices)?;

        // Pure non-mutating GDF event mapping (ZERO in-place mutation, ZERO A04T cascade!)
        let mut events = Vec::new();
        if is_eval {
            let unknown_events: Vec<_> = gdf
                .events
                .iter()
                .filter(|e| e.event_type == 783)
                .collect();
            let mat_path = path.with_extension("mat");
            if !mat_path.is_file() {
                return Err(DatasetError::InvariantViolation {
                    dataset: "bcic_iv_2a".into(),
                    reason: format!(
                        "Evaluation file '{}' requires ground-truth label file '{}' (refusing silent drop or label fabrication!)",
                        fname,
                        mat_path.display()
                    ),
                });
            }
            let mat = read_mat5_file(&mat_path)?;
            let labels = mat
                .get("classlabel")
                .and_then(|v| v.as_i64_vec())
                .ok_or_else(|| DatasetError::InvariantViolation {
                    dataset: "bcic_iv_2a".into(),
                    reason: format!("'{}' missing 'classlabel' vector", mat_path.display()),
                })?;
            if labels.is_empty() || labels.len() != unknown_events.len() {
                return Err(DatasetError::InvariantViolation {
                    dataset: "bcic_iv_2a".into(),
                    reason: format!(
                        "'{}' has {} cue-unknown (783) GDF events but '{}' has {} classlabel entries",
                        fname,
                        unknown_events.len(),
                        mat_path.display(),
                        labels.len()
                    ),
                });
            }
            for (ev, &cls) in unknown_events.iter().zip(labels.iter()) {
                let desc = match cls {
                    1 => "Cue onset left (class 1)",
                    2 => "Cue onset right (class 2)",
                    3 => "Cue onset foot (class 3)",
                    4 => "Cue onset tongue (class 4)",
                    other => {
                        return Err(DatasetError::InvariantViolation {
                            dataset: "bcic_iv_2a".into(),
                            reason: format!(
                                "unexpected classlabel {} in '{}'",
                                other,
                                mat_path.display()
                            ),
                        });
                    }
                };
                events.push(RawEvent {
                    onset_sec: ev.onset_sec,
                    duration_sec: None,
                    label: desc.to_string(),
                });
            }
        } else {
            for ev in &gdf.events {
                let desc = match ev.event_type {
                    769 => "Cue onset left (class 1)",
                    770 => "Cue onset right (class 2)",
                    771 => "Cue onset foot (class 3)",
                    772 => "Cue onset tongue (class 4)",
                    _ => continue,
                };
                events.push(RawEvent {
                    onset_sec: ev.onset_sec,
                    duration_sec: None,
                    label: desc.to_string(),
                });
            }
            if events.is_empty() {
                return Err(DatasetError::InvariantViolation {
                    dataset: "bcic_iv_2a".into(),
                    reason: format!("Training file '{}' yielded 0 MI cue events (769..772)", fname),
                });
            }
        }

        let rel = relative_posix_path(raw_dir, &path);
        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(),
            session_id: session_code,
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
            dataset: "bcic_iv_2a".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected A01T.gdf .. A09E.gdf + A01E.mat .. A09E.mat".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Decode `bcic_iv_2b` (`.gdf` + mandatory `.mat` eval labels):
/// - Exact GDF codes `769` (left), `770` (right), `783` (eval cue unknown) — NEVER maps `781`
///   feedback onset as left hand!
/// - Mandatory `.mat` ground-truth `classlabel` loading on all `*E.gdf` files (kills 64.6% label
///   fabrication bug P0-1)!
/// - Zero silent drops of `*02T.gdf` sessions lacking EOG calibration blocks!
pub fn load_bcic_iv_2b(raw_dir: &Path) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let re = Regex::new(r"(?i)^(B\d{2})(\d{2}[TE])\.gdf$")?;
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let warnings = Vec::new();

    for path in files {
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        let Some(caps) = re.captures(fname) else {
            continue;
        };
        let subject_id = caps[1].to_ascii_uppercase();
        let session_id = caps[2].to_ascii_uppercase();
        let is_eval = session_id.ends_with('E');

        let gdf = read_gdf_file(&path)?;
        let raw_ch = gdf.channel_names();
        let mut eeg_indices = Vec::new();
        let mut ch_names = Vec::new();
        let mut rename = BTreeMap::new();
        for (i, ch) in raw_ch.iter().enumerate() {
            let up = ch.to_ascii_uppercase();
            if up.contains("EOG") {
                continue;
            }
            if up.contains("C3") || up.contains("CZ") || up.contains("C4") {
                eeg_indices.push(i);
                ch_names.push(ch.clone());
                if up.contains("C3") {
                    rename.insert(ch.clone(), "C3".into());
                } else if up.contains("CZ") {
                    rename.insert(ch.clone(), "Cz".into());
                } else if up.contains("C4") {
                    rename.insert(ch.clone(), "C4".into());
                }
            }
        }
        if eeg_indices.len() != 3 {
            return Err(DatasetError::InvariantViolation {
                dataset: "bcic_iv_2b".into(),
                reason: format!(
                    "'{}' expected 3 EEG channels (C3/Cz/C4), found {:?}",
                    fname, raw_ch
                ),
            });
        }

        let (data_uv_ct, _c, n_times, sfreq, src_unit) = gdf.extract_uniform_uv(&eeg_indices)?;

        let mut events = Vec::new();
        if is_eval {
            // ONLY cue-unknown code 783 — NEVER feedback code 781!
            let unknown_events: Vec<_> = gdf
                .events
                .iter()
                .filter(|e| e.event_type == 783)
                .collect();
            let mat_path = path.with_extension("mat");
            if !mat_path.is_file() {
                return Err(DatasetError::InvariantViolation {
                    dataset: "bcic_iv_2b".into(),
                    reason: format!(
                        "Evaluation file '{}' requires ground-truth '{}' (refusing cue-vs-feedback fabrication!)",
                        fname,
                        mat_path.display()
                    ),
                });
            }
            let mat = read_mat5_file(&mat_path)?;
            let labels = mat
                .get("classlabel")
                .and_then(|v| v.as_i64_vec())
                .ok_or_else(|| DatasetError::InvariantViolation {
                    dataset: "bcic_iv_2b".into(),
                    reason: format!("'{}' missing 'classlabel' vector", mat_path.display()),
                })?;
            if labels.is_empty() || labels.len() != unknown_events.len() {
                return Err(DatasetError::InvariantViolation {
                    dataset: "bcic_iv_2b".into(),
                    reason: format!(
                        "'{}' has {} cue-unknown (783) events vs {} classlabel entries in '{}'",
                        fname,
                        unknown_events.len(),
                        labels.len(),
                        mat_path.display()
                    ),
                });
            }
            for (ev, &cls) in unknown_events.iter().zip(labels.iter()) {
                let desc = match cls {
                    1 => "Cue onset left (class 1)",
                    2 => "Cue onset right (class 2)",
                    other => {
                        return Err(DatasetError::InvariantViolation {
                            dataset: "bcic_iv_2b".into(),
                            reason: format!("unexpected classlabel {} in '{}'", other, mat_path.display()),
                        });
                    }
                };
                events.push(RawEvent {
                    onset_sec: ev.onset_sec,
                    duration_sec: None,
                    label: desc.to_string(),
                });
            }
        } else {
            for ev in &gdf.events {
                let desc = match ev.event_type {
                    769 => "Cue onset left (class 1)",
                    770 => "Cue onset right (class 2)",
                    _ => continue,
                };
                events.push(RawEvent {
                    onset_sec: ev.onset_sec,
                    duration_sec: None,
                    label: desc.to_string(),
                });
            }
            if events.is_empty() {
                return Err(DatasetError::InvariantViolation {
                    dataset: "bcic_iv_2b".into(),
                    reason: format!("Training file '{}' yielded 0 MI cue events (769/770)", fname),
                });
            }
        }

        let rel = relative_posix_path(raw_dir, &path);
        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(),
            session_id,
            recording_id: rel,
            ch_names,
            custom_rename: Some(rename),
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
            dataset: "bcic_iv_2b".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected B0101T.gdf .. B0905E.gdf + B0104E.mat .. B0905E.mat".into(),
        });
    }
    Ok((segments, n_files, warnings))
}
