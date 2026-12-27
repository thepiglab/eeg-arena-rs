use crate::error::DatasetError;
use crate::recipes::{relative_posix_path, walk_files_sorted, RawEvent, RawSegment};
use arena_core::{classify_auxiliary, PhysicalUnit, CANONICAL_19_NAMES};
use arena_io::{
    read_edf_file, read_tuh_csv_annotations_merged, read_tuh_rec_events_dedup, EdfRecording,
};
use regex::Regex;
use std::path::Path;

/// Extract canonical 19-channel 10-20 EEG signals from a TUH EDF (eliminates unused `EEG 26-REF`
/// auxiliary channels, EOG/EKG/EMG/PHOTIC, and guarantees uniform 19ch across AR/LE montages).
fn extract_tuh_canonical_19(
    rec: &EdfRecording,
) -> Result<(Vec<f32>, Vec<String>, usize, f64, PhysicalUnit), DatasetError> {
    let raw_names = rec.data_channel_names();
    let mut idxs = Vec::new();
    let mut ch_names = Vec::new();

    // Match each canonical 19 channel (honoring legacy T3/T4/T5/T6 -> T7/T8/P7/P8)
    let mut seen_canon = std::collections::BTreeSet::new();
    for (pos, raw_name) in raw_names.iter().enumerate() {
        if classify_auxiliary(raw_name).is_some() {
            continue;
        }
        let cleaned = raw_name
            .trim()
            .trim_start_matches("EEG ")
            .trim_start_matches("EEG-")
            .split('-')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_uppercase();
        let mapped = match cleaned.as_str() {
            "T3" => "T7",
            "T4" => "T8",
            "T5" => "P7",
            "T6" => "P8",
            other => other,
        };
        if let Some(&canon) = CANONICAL_19_NAMES
            .iter()
            .find(|&&c| c.eq_ignore_ascii_case(mapped))
        {
            if seen_canon.insert(canon.to_string()) {
                idxs.push(pos);
                ch_names.push(canon.to_string());
            }
        }
    }

    if idxs.is_empty() {
        return Err(DatasetError::InvariantViolation {
            dataset: "tuh".into(),
            reason: format!("no canonical 10-20 EEG channels matched in {:?}", raw_names),
        });
    }

    let (data_uv_ct, _c, n_times, sfreq, src_unit) =
        rec.extract_uniform_uv_with_fallback(&idxs, Some(PhysicalUnit::Microvolts))?;
    Ok((data_uv_ct, ch_names, n_times, sfreq, src_unit))
}

/// Extract true patient ID for TUEV:
/// - `train/aaaaaaar/aaaaaaar_00000001.edf` -> `"aaaaaaar"`
/// - `eval/004/gped_004_a_3.edf` -> `"eval_004"` (fixes class-named pseudo-subject bug P0-4/P0-7!)
pub fn extract_tuev_subject_id(rel_posix_path: &str) -> String {
    let tuh_re = Regex::new(r"(aaaa[a-z]{4})").unwrap();
    if let Some(caps) = tuh_re.captures(rel_posix_path) {
        return caps[1].to_string();
    }
    let parts: Vec<&str> = rel_posix_path.split('/').collect();
    if parts.len() >= 2 {
        let parent = parts[parts.len() - 2];
        if parent.chars().all(|c| c.is_ascii_digit()) && !parent.is_empty() {
            return format!("eval_{}", parent);
        }
        return parent.to_string();
    }
    // Fallback: strip leading event-class prefix if filename is `bckg_004_a_.edf`
    let stem = Path::new(rel_posix_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");
    let cls_re = Regex::new(r"(?i)^(?:bckg|gped|pled|spsw|artf|eyem)_(\d+)").unwrap();
    if let Some(caps) = cls_re.captures(stem) {
        return format!("eval_{}", &caps[1]);
    }
    stem.to_string()
}

/// Decode `tuh_eeg_events` (TUEV `.edf` + `.rec` per-channel deduplication + true patient IDs).
pub fn load_tuh_eeg_events(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let mut warnings = Vec::new();
    let mut total_channel_conflicts = 0usize;

    for path in files {
        let is_edf = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|e| e.eq_ignore_ascii_case("edf"))
            .unwrap_or(false);
        if !is_edf {
            continue;
        }
        let rec_path = path.with_extension("rec");
        if !rec_path.is_file() {
            continue;
        }

        let (timed, conflicts) = read_tuh_rec_events_dedup(&rec_path)?;
        total_channel_conflicts += conflicts;
        if timed.is_empty() {
            continue;
        }

        let rec = read_edf_file(&path)?;
        let (data_uv_ct, ch_names, n_times, sfreq, src_unit) = extract_tuh_canonical_19(&rec)?;
        let rel = relative_posix_path(raw_dir, &path);
        let subject_id = extract_tuev_subject_id(&rel);
        let session_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("rec")
            .to_string();

        let events = timed
            .into_iter()
            .map(|t| RawEvent {
                onset_sec: t.onset_sec,
                duration_sec: Some(t.duration_sec),
                label: t.label,
            })
            .collect();

        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(),
            session_id,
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

    if total_channel_conflicts > 0 {
        warnings.push(format!(
            "Dropped {} multi-channel conflicting timestamp span(s) while deduplicating TUEV .rec annotations",
            total_channel_conflicts
        ));
    }

    if n_files == 0 {
        return Err(DatasetError::NoRawFiles {
            dataset: "tuh_eeg_events".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected TUEV .edf + .rec file pairs under train/ and/or eval/".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Decode `tuh_eeg_slowing` (TUSL `.edf` + `.csv` per-channel interval union/conflict resolution,
/// non-overlapping 5s framing).
pub fn load_tuh_eeg_slowing(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let tuh_re = Regex::new(r"(aaaa[a-z]{4})")?;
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
        let csv_path = path.with_extension("csv");
        let csv_bi_path = path.with_extension("csv_bi");
        let ann_path = if csv_path.is_file() {
            csv_path
        } else if csv_bi_path.is_file() {
            csv_bi_path
        } else {
            continue;
        };

        let timed = read_tuh_csv_annotations_merged(&ann_path)?;
        if timed.is_empty() {
            continue;
        }

        let rec = read_edf_file(&path)?;
        let (data_uv_ct, ch_names, n_times, sfreq, src_unit) = extract_tuh_canonical_19(&rec)?;
        let rel = relative_posix_path(raw_dir, &path);
        let subject_id = tuh_re
            .captures(&rel)
            .map(|c| c[1].to_string())
            .unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown")
                    .chars()
                    .take(8)
                    .collect()
            });
        let session_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("rec")
            .to_string();

        let events = timed
            .into_iter()
            .map(|t| RawEvent {
                onset_sec: t.onset_sec,
                duration_sec: Some(t.duration_sec),
                label: t.label,
            })
            .collect();

        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(),
            session_id,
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
            dataset: "tuh_eeg_slowing".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected TUSL .edf + .csv (or .csv_bi) file pairs".into(),
        });
    }
    Ok((segments, n_files, warnings))
}
