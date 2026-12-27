use crate::error::IoError;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Canonical time-stamped annotation interval parsed from CSV/TSV/REC/TXT clinical sidecars.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimedAnnotation {
    pub onset_sec: f64,
    pub duration_sec: f64,
    pub label: String,
}

/// Parsed Kaggle INRIA BCI Challenge session CSV (`Data_SXX_SessYY.csv`).
#[derive(Debug, Clone)]
pub struct KaggleInriaSession {
    pub ch_names: Vec<String>,
    /// Flat `[56, T]` EEG samples in microvolts (`uV`).
    pub data_uv_ct: Vec<f32>,
    pub n_times: usize,
    pub sfreq: f64,
    /// 0-based sample indices where `FeedBackEvent == 1`.
    pub feedback_sample_indices: Vec<usize>,
}

/// Canonical 56-channel Kaggle INRIA column order (`P08` typo normalized to `PO8`).
pub const KAGGLE_INRIA_56_CHANNELS: [&str; 56] = [
    "Fp1", "Fp2", "AF7", "AF3", "AF4", "AF8", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6",
    "F8", "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1",
    "Cz", "C2", "C4", "C6", "T8", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", "PO7", "POz", "PO8", "O1", "O2",
];

/// Pure-Rust reader for Kaggle INRIA session CSVs (strips repeated `"Time,..."` headers mid-file,
/// fixes raw `P08 -> PO8` channel typo, and preserves canonical `uV` amplitudes).
pub fn read_kaggle_inria_csv(path: &Path) -> Result<KaggleInriaSession, IoError> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(1 << 20, file);
    let mut lines = reader.lines();

    let header_line = lines
        .next()
        .ok_or_else(|| IoError::CsvParse(format!("empty CSV '{}'", path.display())))??;
    let headers: Vec<String> = header_line
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();

    let mut eeg_col_indices = Vec::with_capacity(56);
    for &wanted in &KAGGLE_INRIA_56_CHANNELS {
        let pos = headers
            .iter()
            .position(|h| h == wanted || (wanted == "PO8" && h == "P08"))
            .ok_or_else(|| {
                IoError::CsvParse(format!(
                    "Kaggle INRIA CSV '{}' missing column '{}'",
                    path.display(),
                    wanted
                ))
            })?;
        eeg_col_indices.push(pos);
    }
    let fb_col = headers
        .iter()
        .position(|h| h == "FeedBackEvent")
        .ok_or_else(|| {
            IoError::CsvParse(format!(
                "Kaggle INRIA CSV '{}' missing FeedBackEvent column",
                path.display()
            ))
        })?;

    let mut per_ch: Vec<Vec<f32>> = (0..56).map(|_| Vec::new()).collect();
    let mut feedback_sample_indices = Vec::new();
    let mut sample_idx = 0usize;

    for line_res in lines {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("Time,") {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').collect();
        if cols.len() <= fb_col {
            continue;
        }
        // Skip any repeated header line gracefully
        if cols[0].eq_ignore_ascii_case("Time") {
            continue;
        }
        for (ch, &col_i) in eeg_col_indices.iter().enumerate() {
            let v: f32 = cols[col_i].trim().parse().map_err(|_| {
                IoError::CsvParse(format!(
                    "non-numeric sample '{}' in '{}' row {}",
                    cols[col_i],
                    path.display(),
                    sample_idx
                ))
            })?;
            per_ch[ch].push(v);
        }
        let fb_val: f64 = cols[fb_col].trim().parse().unwrap_or(0.0);
        if (fb_val - 1.0).abs() < 1e-6 {
            feedback_sample_indices.push(sample_idx);
        }
        sample_idx += 1;
    }

    if sample_idx == 0 {
        return Err(IoError::CsvParse(format!(
            "no data rows parsed from '{}'",
            path.display()
        )));
    }

    let mut data_uv_ct = Vec::with_capacity(56 * sample_idx);
    for ch_vec in &per_ch {
        data_uv_ct.extend_from_slice(ch_vec);
    }

    Ok(KaggleInriaSession {
        ch_names: KAGGLE_INRIA_56_CHANNELS
            .iter()
            .map(|s| s.to_string())
            .collect(),
        data_uv_ct,
        n_times: sample_idx,
        sfreq: 200.0,
        feedback_sample_indices,
    })
}

/// Parse Kaggle INRIA `TrainLabels.csv` (`IdFeedBack,Prediction` -> `Map<IdFeedBack, i32>`).
pub fn read_kaggle_inria_labels(path: &Path) -> Result<BTreeMap<String, i32>, IoError> {
    let txt = std::fs::read_to_string(path)?;
    let mut map = BTreeMap::new();
    for (idx, raw) in txt.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || (idx == 0 && line.to_ascii_lowercase().starts_with("idfeedback")) {
            continue;
        }
        if let Some((id, pred)) = line.split_once(',') {
            if let Ok(p) = pred.trim().parse::<i32>() {
                map.insert(id.trim().to_string(), p);
            }
        }
    }
    Ok(map)
}

/// Map TUEV numeric event code (`1..=6`) to canonical event label string.
pub fn tuev_code_to_label(code: i32) -> Option<&'static str> {
    match code {
        1 => Some("spike and sharp wave"),
        2 => Some("generalized periodic epileptiform discharges"),
        3 => Some("periodic lateralized epileptiform discharges"),
        4 => Some("eye movement"),
        5 => Some("artifact"),
        6 => Some("background"),
        _ => None,
    }
}

/// Parse a TUH EEG Events (`.rec`) file (`channel,start,stop,label_code`) with **per-channel
/// union/deduplication** and **contradictory-label conflict rejection**:
/// - Multiple channels marking the exact same `(start, stop, label)` collapse to ONE clean event.
/// - If two channels mark the exact same `(start, stop)` window with DIFFERENT target labels
///   (contradictory multi-channel annotation!), that ambiguous window is quarantined/dropped.
pub fn read_tuh_rec_events_dedup(path: &Path) -> Result<(Vec<TimedAnnotation>, usize), IoError> {
    let bytes = std::fs::read(path)?;
    let txt = String::from_utf8_lossy(&bytes);

    // Group labels by quantized (start_ms, stop_ms)
    let mut by_span: BTreeMap<(i64, i64), BTreeSet<String>> = BTreeMap::new();
    for line in txt.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').collect();
        if parts.len() != 4 {
            continue;
        }
        let Ok(start) = parts[1].trim().parse::<f64>() else {
            continue;
        };
        let Ok(stop) = parts[2].trim().parse::<f64>() else {
            continue;
        };
        let Ok(code) = parts[3].trim().parse::<i32>() else {
            continue;
        };
        if stop <= start {
            continue;
        }
        let Some(label) = tuev_code_to_label(code) else {
            continue;
        };
        let key = ((start * 1000.0).round() as i64, (stop * 1000.0).round() as i64);
        by_span.entry(key).or_default().insert(label.to_string());
    }

    let mut out = Vec::new();
    let mut n_conflicts_dropped = 0usize;
    for ((start_ms, stop_ms), labels) in by_span {
        if labels.len() == 1 {
            let label = labels.into_iter().next().unwrap();
            let onset_sec = (start_ms as f64) / 1000.0;
            let duration_sec = ((stop_ms - start_ms) as f64) / 1000.0;
            out.push(TimedAnnotation {
                onset_sec,
                duration_sec,
                label,
            });
        } else {
            // Contradictory labels across channels on identical time interval -> drop!
            n_conflicts_dropped += 1;
        }
    }
    Ok((out, n_conflicts_dropped))
}

/// Parse TUH `.csv` / `.csv_bi` annotations (e.g. `tuh_eeg_slowing` TUSL) with **per-channel
/// union/deduplication** and **label-priority / overlap conflict resolution** (eliminates
/// overlapping contradictory `bckg`/`slow`/`seiz` intervals across channels!).
///
/// Priority when channels overlap in TUSL clinical consensus:
/// `seiz` (seizure) > `slow` (slowing) > `bckg` (background).
/// Any non-overlapping disjoint intervals are emitted cleanly sorted by onset!
pub fn read_tuh_csv_annotations_merged(path: &Path) -> Result<Vec<TimedAnnotation>, IoError> {
    let txt = std::fs::read_to_string(path)?;
    let mut header_seen = false;
    let mut start_col = 1usize;
    let mut stop_col = 2usize;
    let mut label_col = 3usize;

    // Collect raw (start, stop, label)
    let mut raw_events: Vec<(f64, f64, String)> = Vec::new();
    for raw_line in txt.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if !header_seen {
            if cols.iter().any(|c| c.eq_ignore_ascii_case("start_time")) {
                start_col = cols
                    .iter()
                    .position(|c| c.eq_ignore_ascii_case("start_time"))
                    .unwrap_or(1);
                stop_col = cols
                    .iter()
                    .position(|c| c.eq_ignore_ascii_case("stop_time"))
                    .unwrap_or(2);
                label_col = cols
                    .iter()
                    .position(|c| c.eq_ignore_ascii_case("label"))
                    .unwrap_or(3);
                header_seen = true;
                continue;
            }
            header_seen = true;
        }
        if cols.len() <= start_col.max(stop_col).max(label_col) {
            continue;
        }
        let Ok(start) = cols[start_col].parse::<f64>() else {
            continue;
        };
        let Ok(stop) = cols[stop_col].parse::<f64>() else {
            continue;
        };
        let label = cols[label_col].to_ascii_lowercase();
        if stop > start && !label.is_empty() {
            raw_events.push((start, stop, label));
        }
    }

    if raw_events.is_empty() {
        return Ok(Vec::new());
    }

    // Partition timeline into elementary non-overlapping spans using all unique endpoints,
    // assigning each span the highest-priority clinical label present (seiz > slow > bckg),
    // then merge adjacent spans with identical labels!
    let mut pts_ms: Vec<i64> = Vec::with_capacity(raw_events.len() * 2);
    for &(s, e, _) in &raw_events {
        pts_ms.push((s * 1000.0).round() as i64);
        pts_ms.push((e * 1000.0).round() as i64);
    }
    pts_ms.sort_unstable();
    pts_ms.dedup();

    let priority = |lbl: &str| -> u8 {
        match lbl {
            "seiz" | "seizure" => 3,
            "slow" | "slowing" => 2,
            "bckg" | "background" => 1,
            _ => 2,
        }
    };

    let mut merged: Vec<TimedAnnotation> = Vec::new();
    for win in pts_ms.windows(2) {
        let a_ms = win[0];
        let b_ms = win[1];
        if b_ms <= a_ms {
            continue;
        }
        let mid = 0.5 * ((a_ms + b_ms) as f64) / 1000.0;
        let mut best: Option<(u8, &str)> = None;
        for (s, e, lbl) in &raw_events {
            if *s <= mid && mid <= *e {
                let p = priority(lbl);
                if best.map_or(true, |(bp, _)| p > bp) {
                    best = Some((p, lbl.as_str()));
                }
            }
        }
        if let Some((_, lbl)) = best {
            let onset_sec = (a_ms as f64) / 1000.0;
            let duration_sec = ((b_ms - a_ms) as f64) / 1000.0;
            if let Some(last) = merged.last_mut() {
                if last.label == lbl
                    && ((last.onset_sec + last.duration_sec) - onset_sec).abs() < 1e-3
                {
                    last.duration_sec += duration_sec;
                    continue;
                }
            }
            merged.push(TimedAnnotation {
                onset_sec,
                duration_sec,
                label: lbl.to_string(),
            });
        }
    }

    Ok(merged)
}

/// Parsed BIDS `*_events.tsv` row.
#[derive(Debug, Clone)]
pub struct BidsEventRow {
    pub onset: f64,
    pub duration: f64,
    pub trial_type: String,
    pub value: Option<String>,
}

/// Parse a BIDS `*_events.tsv` file (handles both headered and headerless SHUDB/Stroke TSVs).
pub fn read_bids_events_tsv(path: &Path) -> Result<Vec<BidsEventRow>, IoError> {
    let txt = std::fs::read_to_string(path)?;
    let mut lines = txt.lines().peekable();
    let Some(first) = lines.peek() else {
        return Ok(Vec::new());
    };
    let first_cols: Vec<&str> = first.split('\t').map(|s| s.trim()).collect();
    let has_header = first_cols
        .first()
        .map(|c| c.eq_ignore_ascii_case("onset"))
        .unwrap_or(false);

    let (onset_i, dur_i, tt_i, val_i) = if has_header {
        let hdr_line = lines.next().unwrap();
        let hdr: Vec<&str> = hdr_line.split('\t').map(|s| s.trim()).collect();
        let oi = hdr
            .iter()
            .position(|c| c.eq_ignore_ascii_case("onset"))
            .unwrap_or(0);
        let di = hdr
            .iter()
            .position(|c| c.eq_ignore_ascii_case("duration"))
            .unwrap_or(1);
        let ti = hdr
            .iter()
            .position(|c| c.eq_ignore_ascii_case("trial_type"))
            .unwrap_or(2);
        let vi = hdr
            .iter()
            .position(|c| c.eq_ignore_ascii_case("value"));
        (oi, di, ti, vi)
    } else {
        // Headerless SHUDB layout: onset, duration, trial_type, response_time, sample, value
        (0, 1, 2, Some(5))
    };

    let mut out = Vec::new();
    for raw in lines {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').map(|s| s.trim()).collect();
        let min_req = onset_i.max(dur_i).max(tt_i);
        if cols.len() <= min_req {
            continue;
        }
        let Ok(onset) = cols[onset_i].parse::<f64>() else {
            continue;
        };
        let Ok(duration) = cols[dur_i].parse::<f64>() else {
            continue;
        };
        let trial_type = cols[tt_i].to_string();
        let value = val_i.and_then(|vi| cols.get(vi).map(|s| s.to_string()));
        out.push(BidsEventRow {
            onset,
            duration,
            trial_type,
            value,
        });
    }
    Ok(out)
}

/// Key-based parser for PhysioNet CHB-MIT `chbXX-summary.txt` files.
///
/// **Fixes P0-11 (`chb24` all 16 seizures mislabeled interictal!):**
/// Upstream `physionet_chbmit.py` hardcoded `lines[file_index + 3]` for `"Number of Seizures in File"`,
/// which completely fails on `chb24-summary.txt` where `File Start Time` / `File End Time` lines are
/// omitted (offset is `+1`, not `+3`). This parser scans by **key name** cleanly across every file block!
///
/// Returns `Map<edf_basename, Vec<(start_sec, end_sec)>>`.
pub fn read_chbmit_summary(path: &Path) -> Result<BTreeMap<String, Vec<(f64, f64)>>, IoError> {
    let txt = std::fs::read_to_string(path)?;
    let mut result: BTreeMap<String, Vec<(f64, f64)>> = BTreeMap::new();
    let mut current_file: Option<String> = None;
    let mut pending_start: Option<f64> = None;

    let parse_seconds = |val: &str| -> Option<f64> {
        let token = val
            .trim()
            .split_whitespace()
            .next()?;
        token.parse::<f64>().ok()
    };

    for raw in txt.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let Some((key_raw, val_raw)) = line.split_once(':') else {
            continue;
        };
        let key = key_raw.trim().to_ascii_lowercase();
        let val = val_raw.trim();

        if key == "file name" {
            current_file = Some(val.to_string());
            result.entry(val.to_string()).or_default();
            pending_start = None;
        } else if let Some(ref fname) = current_file {
            if key.starts_with("seizure") && key.contains("start time") {
                pending_start = parse_seconds(val);
            } else if key.starts_with("seizure") && key.contains("end time") {
                if let (Some(st), Some(en)) = (pending_start.take(), parse_seconds(val)) {
                    if en > st {
                        result.entry(fname.clone()).or_default().push((st, en));
                    }
                }
            }
        }
    }

    Ok(result)
}

/// Parse HH:MM:SS or HH.MM.SS(.fff) clock string into seconds since midnight.
pub fn parse_clock_hms_seconds(s: &str) -> Option<f64> {
    let clean = s.trim();
    let parts: Vec<&str> = if clean.contains(':') {
        clean.split(':').collect()
    } else {
        clean.split('.').collect()
    };
    if parts.len() < 3 {
        return None;
    }
    let h: f64 = parts[0].parse().ok()?;
    let m: f64 = parts[1].parse().ok()?;
    let sec: f64 = parts[2].parse().ok()?;
    let frac: f64 = if parts.len() >= 4 {
        let f_str = format!("0.{}", parts[3]);
        f_str.parse().unwrap_or(0.0)
    } else {
        0.0
    };
    Some(h * 3600.0 + m * 60.0 + sec + frac)
}

/// Parse PhysioNet CAP Sleep Database (`.txt`) hypnogram + CAP annotation file relative to the
/// EDF header's `start_time` (`HH.MM.SS`), wrapping across midnight seamlessly.
pub fn read_capslpdb_hypnogram(
    path: &Path,
    edf_start_time: &str,
    recording_duration_sec: f64,
) -> Result<Vec<TimedAnnotation>, IoError> {
    let txt = std::fs::read_to_string(path)?;
    let start_sec_of_day = parse_clock_hms_seconds(edf_start_time).unwrap_or(0.0);

    let mut out = Vec::new();
    let mut cap_a_spans: Vec<(f64, f64)> = Vec::new();

    for raw in txt.lines() {
        let line = raw.trim();
        if line.is_empty()
            || line.starts_with("Sleep Stage")
            || line.starts_with("Patient")
            || line.starts_with("Recording")
        {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').map(|s| s.trim()).collect();
        let (time_s, event_s, dur_s) = if parts.len() == 5 {
            (parts[1], parts[2], parts[3])
        } else if parts.len() >= 6 {
            (parts[2], parts[3], parts[4])
        } else {
            continue;
        };
        let Ok(dur) = dur_s.parse::<f64>() else {
            continue;
        };
        let Some(ev_tod) = parse_clock_hms_seconds(time_s) else {
            continue;
        };
        let mut onset = ev_tod - start_sec_of_day;
        if onset < -1.0 {
            onset += 86_400.0;
        }
        if onset < 0.0 {
            onset = 0.0;
        }
        if event_s.starts_with("MCAP-A") {
            let label = event_s.trim_start_matches("MCAP-").to_string();
            let adj_onset = (onset - 0.5).max(0.0);
            let adj_dur = dur + 0.5;
            cap_a_spans.push((adj_onset, (adj_onset + adj_dur).min(recording_duration_sec)));
            out.push(TimedAnnotation {
                onset_sec: adj_onset,
                duration_sec: adj_dur,
                label,
            });
        } else if event_s.starts_with("SLEEP-") {
            out.push(TimedAnnotation {
                onset_sec: onset,
                duration_sec: dur,
                label: event_s.to_string(),
            });
        }
    }

    // Build complement CAP background ('B') spans
    cap_a_spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (s, e) in cap_a_spans {
        if e <= s {
            continue;
        }
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    let mut cursor = 0.0;
    for (s, e) in merged {
        if s > cursor {
            out.push(TimedAnnotation {
                onset_sec: cursor,
                duration_sec: s - cursor,
                label: "B".into(),
            });
        }
        cursor = cursor.max(e);
    }
    if cursor < recording_duration_sec {
        out.push(TimedAnnotation {
            onset_sec: cursor,
            duration_sec: recording_duration_sec - cursor,
            label: "B".into(),
        });
    }

    out.sort_by(|a, b| a.onset_sec.total_cmp(&b.onset_sec));
    Ok(out)
}

/// Parse PhysioNet HMC Sleep Staging (`SNxxx_sleepscoring.txt`).
pub fn read_hmc_sleepscoring(
    path: &Path,
    edf_start_time: &str,
) -> Result<Vec<TimedAnnotation>, IoError> {
    let txt = std::fs::read_to_string(path)?;
    let start_tod = parse_clock_hms_seconds(edf_start_time).unwrap_or(0.0);
    let mut out = Vec::new();

    for raw in txt.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("Date") {
            continue;
        }
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 5 {
            continue;
        }
        let label = parts[4].trim().trim_end_matches(',').to_string();
        if !label.starts_with("Sleep stage ") {
            continue;
        }
        let Ok(duration_sec) = parts[3].parse::<f64>() else {
            continue;
        };
        let onset_sec = if let Ok(on) = parts[2].parse::<f64>() {
            on
        } else if let Some(tod) = parse_clock_hms_seconds(parts[1]) {
            let mut d = tod - start_tod;
            if d < -1.0 {
                d += 86_400.0;
            }
            d.max(0.0)
        } else {
            continue;
        };
        out.push(TimedAnnotation {
            onset_sec,
            duration_sec,
            label,
        });
    }
    Ok(out)
}

/// Parse PhysioNet UCDDB (`ucddbXXX_stage.txt`, one integer R&K sleep stage per 30s epoch).
pub fn read_ucddb_stages(path: &Path) -> Result<Vec<TimedAnnotation>, IoError> {
    let txt = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    for (idx, raw) in txt.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(code) = trimmed.parse::<i32>() else {
            continue;
        };
        let label = match code {
            0 => "Sleep stage W",
            1 => "Sleep stage 1",
            2 => "Sleep stage 2",
            3 => "Sleep stage 3",
            4 => "Sleep stage 4",
            5 => "Sleep stage REM",
            _ => continue,
        };
        out.push(TimedAnnotation {
            onset_sec: (idx as f64) * 30.0,
            duration_sec: 30.0,
            label: label.to_string(),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chbmit_key_based_summary_fixes_chb24_offset_bug() {
        let dir = std::env::temp_dir().join(format!("arena_csv_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("chb24-summary.txt");
        // Real chb24-summary.txt format OMITS File Start Time / File End Time (offset +1, not +3!)
        let content = "\
File Name: chb24_01.edf
Number of Seizures in File: 2
Seizure 1 Start Time: 480 seconds
Seizure 1 End Time: 505 seconds
Seizure 2 Start Time: 2451 seconds
Seizure 2 End Time: 2476 seconds

File Name: chb01_03.edf
File Start Time: 13:43:04
File End Time: 14:43:04
Number of Seizures in File: 1
Seizure Start Time: 2996 seconds
Seizure End Time: 3036 seconds
";
        std::fs::write(&p, content).unwrap();
        let parsed = read_chbmit_summary(&p).unwrap();
        assert_eq!(parsed["chb24_01.edf"], vec![(480.0, 505.0), (2451.0, 2476.0)]);
        assert_eq!(parsed["chb01_03.edf"], vec![(2996.0, 3036.0)]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tuh_rec_dedup_and_tusl_csv_conflict_resolution() {
        let dir = std::env::temp_dir().join(format!("arena_tuh_csv_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. TUEV .rec: 3 channels agree on [1.0, 2.0]=spsw, 2 channels disagree on [5.0, 6.0]=gped vs pled
        let rec_p = dir.join("sample.rec");
        std::fs::write(
            &rec_p,
            "0,1.0,2.0,1\n1,1.0,2.0,1\n2,1.0,2.0,1\n0,5.0,6.0,2\n1,5.0,6.0,3\n0,10.0,11.0,6\n",
        )
        .unwrap();
        let (evs, conflicts) = read_tuh_rec_events_dedup(&rec_p).unwrap();
        assert_eq!(conflicts, 1);
        assert_eq!(evs.len(), 2);
        assert_eq!(evs[0].label, "spike and sharp wave");
        assert_eq!(evs[1].label, "background");

        // 2. TUSL .csv: channel 1 says bckg [0, 20], channel 2 says slow [5, 15], channel 3 says seiz [10, 15]
        let csv_p = dir.join("sample.csv");
        std::fs::write(
            &csv_p,
            "# version = csv_v1.0.0\nchannel,start_time,stop_time,label,confidence\n\
             FP1-F7,0.0,20.0,bckg,1.0\nF7-T3,5.0,15.0,slow,1.0\nT3-T5,10.0,15.0,seiz,1.0\n",
        )
        .unwrap();
        let merged = read_tuh_csv_annotations_merged(&csv_p).unwrap();
        assert_eq!(merged.len(), 4);
        assert_eq!((merged[0].onset_sec, merged[0].duration_sec, merged[0].label.as_str()), (0.0, 5.0, "bckg"));
        assert_eq!((merged[1].onset_sec, merged[1].duration_sec, merged[1].label.as_str()), (5.0, 5.0, "slow"));
        assert_eq!((merged[2].onset_sec, merged[2].duration_sec, merged[2].label.as_str()), (10.0, 5.0, "seiz"));
        assert_eq!((merged[3].onset_sec, merged[3].duration_sec, merged[3].label.as_str()), (15.0, 5.0, "bckg"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_kaggle_inria_repeated_header_and_p08_fix() {
        let dir = std::env::temp_dir().join(format!("arena_inria_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("Data_S02_Sess01.csv");
        let hdr = format!(
            "Time,{},EOG,FeedBackEvent\n",
            KAGGLE_INRIA_56_CHANNELS
                .iter()
                .map(|&c| if c == "PO8" { "P08" } else { c })
                .collect::<Vec<_>>()
                .join(",")
        );
        let row0 = format!("0.0,{},1.0,0\n", vec!["15.5"; 56].join(","));
        let row1 = format!("0.005,{},1.0,1\n", vec!["-22.0"; 56].join(","));
        // Repeat header in the middle of the file (real Kaggle INRIA quirk!)
        std::fs::write(&p, format!("{hdr}{row0}{hdr}{row1}")).unwrap();

        let sess = read_kaggle_inria_csv(&p).unwrap();
        assert_eq!(sess.n_times, 2);
        assert_eq!(sess.ch_names[53], "PO8");
        assert_eq!(sess.feedback_sample_indices, vec![1]);
        assert!((sess.data_uv_ct[0] - 15.5).abs() < 1e-5);
        assert!((sess.data_uv_ct[1] - (-22.0)).abs() < 1e-5);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
