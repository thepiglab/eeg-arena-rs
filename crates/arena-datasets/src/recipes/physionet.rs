use crate::error::DatasetError;
use crate::recipes::{relative_posix_path, walk_files_sorted, RawEvent, RawSegment};
use arena_core::{classify_auxiliary, PhysicalUnit};
use arena_io::{
    read_capslpdb_hypnogram, read_chbmit_summary, read_edf_file, read_hmc_sleepscoring,
    read_ucddb_stages, EdfAnnotation, EdfRecording,
};
use regex::Regex;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Extract all non-auxiliary EEG channel indices from an EDF recording matching the dominant EEG sfreq.
fn select_edf_eeg_channels(
    rec: &EdfRecording,
    custom_rename: Option<&BTreeMap<String, String>>,
) -> Vec<(usize, String)> {
    let raw_names = rec.data_channel_names();
    let mut cands = Vec::new();
    for (pos, raw_name) in raw_names.iter().enumerate() {
        let eff = custom_rename
            .and_then(|m| m.get(raw_name))
            .map(|s| s.as_str())
            .unwrap_or(raw_name.as_str());
        if classify_auxiliary(eff).is_some() {
            continue;
        }
        let sig_hdr = &rec.signals[rec.data_signal_indices[pos]];
        // Keep only channels with voltage physical dimension or empty (handled by fallback)
        let dim = sig_hdr.physical_dimension.trim();
        if !dim.is_empty() && PhysicalUnit::parse(dim).is_err() {
            continue;
        }
        cands.push((pos, raw_name.clone(), sig_hdr.sfreq));
    }
    if cands.is_empty() {
        return Vec::new();
    }
    // Keep channels matching the highest EEG sampling frequency (drops low-rate aux channels)
    let max_sf = cands.iter().map(|c| c.2).fold(0.0f64, f64::max);
    cands
        .into_iter()
        .filter(|c| (c.2 - max_sf).abs() < 1e-3)
        .map(|(p, n, _)| (p, n))
        .collect()
}

/// Pure stateful chronological P300 speller parser for `physionet_erpbci`.
///
/// **Fixes ALL THREE P0-5 bugs:**
/// 1. Includes ALL 6 speller rows **INCLUDING Row 2 `"GHIJKL"`** (upstream dropped 1/6 of row flashes!).
/// 2. Tracks `#Tgt<char>` **chronologically** across multi-character runs (upstream took only `[0]`!).
/// 3. Subject ID is extracted from full relative path `s(\d+)/` (NEVER basename `rc01`!).
pub fn parse_erpbci_p300_annotations(annotations: &[EdfAnnotation]) -> Vec<RawEvent> {
    const ROWS: [&str; 6] = ["ABCDEF", "GHIJKL", "MNOPQR", "STUVWX", "YZ1234", "56789_"];
    const COLS: [&str; 6] = ["AGMSY5", "BHNTZ6", "CIOU17", "DJPV28", "EKQW39", "FLRX4_"];

    let mut sorted: Vec<&EdfAnnotation> = annotations.iter().collect();
    sorted.sort_by(|a, b| a.onset_sec.total_cmp(&b.onset_sec));

    let mut active_target: Option<char> = None;
    let mut out = Vec::new();

    for ann in sorted {
        let desc = ann.description.trim();
        if let Some(rest) = desc.strip_prefix("#Tgt") {
            if let Some(ch) = rest.chars().next() {
                active_target = Some(ch);
            }
            continue;
        }
        let Some(tgt) = active_target else {
            continue;
        };
        if ROWS.contains(&desc) {
            let label = if desc.contains(tgt) {
                "seen (row)"
            } else {
                "unseen (row)"
            };
            out.push(RawEvent {
                onset_sec: ann.onset_sec,
                duration_sec: None,
                label: label.to_string(),
            });
        } else if COLS.contains(&desc) {
            let label = if desc.contains(tgt) {
                "seen (column)"
            } else {
                "unseen (column)"
            };
            out.push(RawEvent {
                onset_sec: ann.onset_sec,
                duration_sec: None,
                label: label.to_string(),
            });
        }
    }

    out
}

/// Decode `physionet_erpbci` (EDF+, relative-path subject ID `s01..s12`, all 6 rows incl. `GHIJKL`,
/// stateful multi-char `#Tgt*` parser).
pub fn load_physionet_erpbci(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let path_sub_re = Regex::new(r"(?i)(?:^|/)(s\d{2})(?:/|_)")?;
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
        let rel = relative_posix_path(raw_dir, &path);
        let subject_id = path_sub_re
            .captures(&rel)
            .map(|c| c[1].to_ascii_lowercase())
            .ok_or_else(|| DatasetError::InvariantViolation {
                dataset: "physionet_erpbci".into(),
                reason: format!(
                    "Cannot extract canonical subject directory `sXX/` from relative path '{}' (refusing basename rcXX run-as-subject leakage!)",
                    rel
                ),
            })?;

        let rec = read_edf_file(&path)?;
        let events = parse_erpbci_p300_annotations(&rec.annotations);
        if events.is_empty() {
            continue;
        }
        let selected = select_edf_eeg_channels(&rec, None);
        if selected.is_empty() {
            continue;
        }
        let idxs: Vec<usize> = selected.iter().map(|(i, _)| *i).collect();
        let ch_names: Vec<String> = selected.iter().map(|(_, n)| n.clone()).collect();
        let (data_uv_ct, _c, n_times, sfreq, src_unit) =
            rec.extract_uniform_uv_with_fallback(&idxs, Some(PhysicalUnit::Microvolts))?;

        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("run")
            .to_string();

        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(), // Full relative path s01/rc01.edf (NEVER bare rc01!)
            session_id: stem,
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
            dataset: "physionet_erpbci".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected s01/rc01.edf .. s12/rc*.edf files with EDF+ #Tgt* annotations".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Decode `physionet_eegmmidb` (EDF+ `T0/T1/T2` run-aware annotations, canonical `S\d{3}` subject ID).
pub fn load_physionet_eegmmidb(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let re = Regex::new(r"(?i)^(S\d{3})R(\d{2})\.edf$")?;
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let warnings = Vec::new();

    for path in files {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        let Some(caps) = re.captures(fname) else {
            continue;
        };
        let subject_id = caps[1].to_ascii_uppercase();
        let run_num: u32 = caps[2].parse().unwrap_or(0);
        // Only motor imagery / execution runs contain task events
        let (t1_lbl, t2_lbl) = match run_num {
            3 | 7 | 11 => ("Open Left Fist Movement", "Open Right Fist Movement"),
            5 | 9 | 13 => ("Open Both Fists Movement", "Open Both Feet Movement"),
            4 | 8 | 12 => (
                "Imagine Opening Left Fist Movement",
                "Imagine Opening Right Fist Movement",
            ),
            6 | 10 | 14 => (
                "Imagine Opening Both Fists Movement",
                "Imagine Opening Feet Movement",
            ),
            _ => continue,
        };

        let rec = read_edf_file(&path)?;
        let mut events = Vec::new();
        for ann in &rec.annotations {
            let lbl = match ann.description.trim() {
                "T1" => t1_lbl,
                "T2" => t2_lbl,
                "T0" => "Rest",
                _ => continue,
            };
            events.push(RawEvent {
                onset_sec: ann.onset_sec,
                duration_sec: ann.duration_sec,
                label: lbl.to_string(),
            });
        }
        if events.is_empty() {
            continue;
        }
        let selected = select_edf_eeg_channels(&rec, None);
        let idxs: Vec<usize> = selected.iter().map(|(i, _)| *i).collect();
        let ch_names: Vec<String> = selected.iter().map(|(_, n)| n.clone()).collect();
        let (data_uv_ct, _c, n_times, sfreq, src_unit) =
            rec.extract_uniform_uv_with_fallback(&idxs, Some(PhysicalUnit::Microvolts))?;

        let rel = relative_posix_path(raw_dir, &path);
        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(),
            session_id: format!("R{:02}", run_num),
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
            dataset: "physionet_eegmmidb".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected S001R04.edf .. S109R14.edf files".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Decode `physionet_eegmat` (`SubjectXX_1.edf` rest + `SubjectXX_2.edf` mental arithmetic,
/// canonical 36-subject grouping, non-overlapping 4s framing).
pub fn load_physionet_eegmat(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let re = Regex::new(r"(?i)^(Subject\d+)_([12])\.edf$")?;
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let warnings = Vec::new();

    for path in files {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        let Some(caps) = re.captures(fname) else {
            continue;
        };
        let subject_id = caps[1].to_string();
        let cond = &caps[2];
        let label = if cond == "1" {
            "background_eeg"
        } else {
            "mental_arithmetic"
        };

        let rec = read_edf_file(&path)?;
        let selected = select_edf_eeg_channels(&rec, None);
        if selected.is_empty() {
            continue;
        }
        let idxs: Vec<usize> = selected.iter().map(|(i, _)| *i).collect();
        let ch_names: Vec<String> = selected.iter().map(|(_, n)| n.clone()).collect();
        let (data_uv_ct, _c, n_times, sfreq, src_unit) =
            rec.extract_uniform_uv_with_fallback(&idxs, Some(PhysicalUnit::Microvolts))?;
        let dur_sec = (n_times as f64) / sfreq;

        let rel = relative_posix_path(raw_dir, &path);
        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(),
            session_id: format!("cond_{}", cond),
            recording_id: rel,
            ch_names,
            custom_rename: None,
            data_uv_ct,
            n_times,
            sfreq,
            source_unit: src_unit,
            events: vec![RawEvent {
                onset_sec: 0.0,
                duration_sec: Some(dur_sec),
                label: label.to_string(),
            }],
            base_sample_offset: 0,
        });
        n_files += 1;
    }

    if n_files == 0 {
        return Err(DatasetError::NoRawFiles {
            dataset: "physionet_eegmat".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected Subject00_1.edf, Subject00_2.edf .. Subject35_2.edf".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Decode `physionet_capslpdb` (EDF + `.txt` hypnogram/CAP annotations, case-insensitive subject ID).
pub fn load_physionet_capslpdb(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let re = Regex::new(r"(?i)^([a-z]+\d+)\.edf$")?;
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let mut warnings = Vec::new();

    for path in files {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        let Some(caps) = re.captures(fname) else {
            continue;
        };
        let subject_id = caps[1].to_ascii_lowercase();
        let txt_path = path.with_extension("txt");
        if !txt_path.is_file() {
            warnings.push(format!("Skipping '{}' (missing companion '{}')", fname, txt_path.display()));
            continue;
        }
        let rec = read_edf_file(&path)?;
        let selected = select_edf_eeg_channels(&rec, None);
        if selected.is_empty() {
            continue;
        }
        let idxs: Vec<usize> = selected.iter().map(|(i, _)| *i).collect();
        let ch_names: Vec<String> = selected.iter().map(|(_, n)| n.clone()).collect();
        let (data_uv_ct, _c, n_times, sfreq, src_unit) =
            rec.extract_uniform_uv_with_fallback(&idxs, Some(PhysicalUnit::Microvolts))?;
        let dur_sec = (n_times as f64) / sfreq;
        let timed = read_capslpdb_hypnogram(&txt_path, &rec.start_time, dur_sec)?;
        let events = timed
            .into_iter()
            .map(|t| RawEvent {
                onset_sec: t.onset_sec,
                duration_sec: Some(t.duration_sec),
                label: t.label,
            })
            .collect();

        let rel = relative_posix_path(raw_dir, &path);
        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(),
            session_id: "night1".into(),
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
            dataset: "physionet_capslpdb".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected n1.edf + n1.txt (or rbd1.edf + rbd1.txt, etc.)".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Decode `physionet_hmcsleepstaging` (`SNxxx.edf` + `SNxxx_sleepscoring.txt` OR `_sleepscoring.edf`).
pub fn load_physionet_hmcsleepstaging(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let re = Regex::new(r"(?i)^(SN\d{3})\.edf$")?;
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let mut warnings = Vec::new();

    for path in files {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        let Some(caps) = re.captures(fname) else {
            continue;
        };
        let subject_id = caps[1].to_ascii_uppercase();
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let txt_path = parent.join(format!("{}_sleepscoring.txt", subject_id));
        let edf_ann_path = parent.join(format!("{}_sleepscoring.edf", subject_id));

        let rec = read_edf_file(&path)?;
        let events: Vec<RawEvent> = if txt_path.is_file() {
            read_hmc_sleepscoring(&txt_path, &rec.start_time)?
                .into_iter()
                .map(|t| RawEvent {
                    onset_sec: t.onset_sec,
                    duration_sec: Some(t.duration_sec),
                    label: t.label,
                })
                .collect()
        } else if edf_ann_path.is_file() {
            let ann_rec = read_edf_file(&edf_ann_path)?;
            ann_rec
                .annotations
                .into_iter()
                .filter(|a| a.description.starts_with("Sleep stage "))
                .map(|a| RawEvent {
                    onset_sec: a.onset_sec,
                    duration_sec: a.duration_sec.or(Some(30.0)),
                    label: a.description,
                })
                .collect()
        } else {
            warnings.push(format!("Skipping '{}' (no _sleepscoring.txt/.edf found)", fname));
            continue;
        };

        if events.is_empty() {
            continue;
        }
        let selected = select_edf_eeg_channels(&rec, None);
        if selected.is_empty() {
            continue;
        }
        let idxs: Vec<usize> = selected.iter().map(|(i, _)| *i).collect();
        let ch_names: Vec<String> = selected.iter().map(|(_, n)| n.clone()).collect();
        let (data_uv_ct, _c, n_times, sfreq, src_unit) =
            rec.extract_uniform_uv_with_fallback(&idxs, Some(PhysicalUnit::Microvolts))?;

        let rel = relative_posix_path(raw_dir, &path);
        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(),
            session_id: "night1".into(),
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
            dataset: "physionet_hmcsleepstaging".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected SN001.edf + SN001_sleepscoring.txt (or .edf)".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Decode `physionet_ucddb` (`ucddbXXX.rec`/`.edf` + `ucddbXXX_stage.txt`, strict physical unit
/// calibration fixing `7.46e4x` scaling bug).
pub fn load_physionet_ucddb(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let re = Regex::new(r"(?i)^(ucddb\d{3})\.(?:rec|edf)$")?;
    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let mut warnings = Vec::new();

    for path in files {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        if fname.to_ascii_lowercase().contains("lifecard") {
            continue;
        }
        let Some(caps) = re.captures(fname) else {
            continue;
        };
        let subject_id = caps[1].to_ascii_lowercase();
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let stage_path = parent.join(format!("{}_stage.txt", subject_id));
        if !stage_path.is_file() {
            warnings.push(format!("Skipping '{}' (missing {})", fname, stage_path.display()));
            continue;
        }

        let rec = read_edf_file(&path)?;
        let raw_names = rec.data_channel_names();
        let mut rename = BTreeMap::new();
        let mut idxs = Vec::new();
        let mut ch_names = Vec::new();
        for (pos, raw_name) in raw_names.iter().enumerate() {
            let compact: String = raw_name
                .chars()
                .filter(|c| !c.is_whitespace() && *c != '_' && *c != '-')
                .collect::<String>()
                .to_ascii_lowercase();
            if compact == "c3a2" || compact.ends_with("c3a2") {
                idxs.push(pos);
                ch_names.push(raw_name.clone());
                rename.insert(raw_name.clone(), "C3-A2".into());
            } else if compact == "c4a1" || compact.ends_with("c4a1") {
                idxs.push(pos);
                ch_names.push(raw_name.clone());
                rename.insert(raw_name.clone(), "C4-A1".into());
            }
        }
        if idxs.is_empty() {
            warnings.push(format!("Skipping '{}' (C3A2/C4A1 EEG channels not found)", fname));
            continue;
        }

        // UCDDB Jaeger-Toennies SleepLab EDFs declare `physical_dimension = "NV"` (Normalized
        // Voltage, `[0, 1]` = 1.0 mV full-scale 12-bit ADC -> `PhysicalUnit::Millivolts`).
        let mut sfreq = 0.0f64;
        let mut n_times = 0usize;
        let mut data_uv_ct = Vec::new();
        let mut src_unit = PhysicalUnit::Millivolts;
        for (k, &pos) in idxs.iter().enumerate() {
            let hdr = &rec.signals[rec.data_signal_indices[pos]];
            let samples = &rec.data_by_signal[pos];
            if k == 0 {
                sfreq = hdr.sfreq;
                n_times = samples.len();
                data_uv_ct.reserve(idxs.len() * n_times);
            }
            let dim = hdr.physical_dimension.trim();
            let unit = if dim == "NV" || dim.is_empty() {
                PhysicalUnit::Millivolts
            } else {
                PhysicalUnit::parse(dim).unwrap_or(PhysicalUnit::Millivolts)
            };
            if k == 0 {
                src_unit = unit;
            }
            let scale = unit.to_uv_scale();
            for &v in samples {
                data_uv_ct.push(((v as f64) * scale) as f32);
            }
        }
        let events: Vec<RawEvent> = read_ucddb_stages(&stage_path)?
            .into_iter()
            .map(|t| RawEvent {
                onset_sec: t.onset_sec,
                duration_sec: Some(t.duration_sec),
                label: t.label,
            })
            .collect();

        let rel = relative_posix_path(raw_dir, &path);
        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(),
            session_id: "night1".into(),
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
            dataset: "physionet_ucddb".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected ucddb002.rec + ucddb002_stage.txt".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Canonical CHB-MIT patient normalization merging `chb21 -> chb01` (same patient recorded 1.5 yrs
/// later per official PhysioNet clinical notes) and `chb17a/b/c -> chb17`.
pub fn canonical_chbmit_patient_id(raw_prefix: &str) -> String {
    let low = raw_prefix.to_ascii_lowercase();
    if low == "chb21" {
        "chb01".to_string()
    } else if low.starts_with("chb17") {
        "chb17".to_string()
    } else {
        low
    }
}

/// Decode `physionet_chbmit` (EDF + key-based `*-summary.txt` parser fixing all 16 `chb24` seizures
/// + canonical patient merge `chb21 -> chb01`, `chb17a/b/c -> chb17`).
pub fn load_physionet_chbmit(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    const CHBMIT_17: [&str; 17] = [
        "FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4",
        "F4-C4", "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "FZ-CZ", "CZ-PZ", "P8-O2",
    ];

    let files = walk_files_sorted(raw_dir)?;
    let re = Regex::new(r"(?i)^(chb\d{2}[a-c]?)_\d+(?:\+)?\.edf$")?;

    // Pre-parse all *-summary.txt files found under raw_dir
    let mut summary_map: BTreeMap<String, Vec<(f64, f64)>> = BTreeMap::new();
    for path in &files {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        if fname.to_ascii_lowercase().ends_with("-summary.txt") {
            let parsed = read_chbmit_summary(path)?;
            for (k, v) in parsed {
                summary_map.insert(k.to_ascii_lowercase(), v);
            }
        }
    }

    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let mut warnings = Vec::new();

    for path in &files {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        let Some(caps) = re.captures(fname) else {
            continue;
        };
        let raw_sub = caps[1].to_ascii_lowercase();
        let subject_id = canonical_chbmit_patient_id(&raw_sub);

        let rec = read_edf_file(path)?;
        let raw_names = rec.data_channel_names();

        // Pick canonical 17 unique bipolar channels (or deduplicated EEG subset if synthetic)
        let mut idxs = Vec::new();
        let mut ch_names = Vec::new();
        let mut seen = BTreeSet::new();
        for &wanted in &CHBMIT_17 {
            if let Some(pos) = raw_names.iter().position(|n| {
                n.trim().eq_ignore_ascii_case(wanted)
            }) {
                if seen.insert(wanted.to_string()) {
                    idxs.push(pos);
                    ch_names.push(wanted.to_string());
                }
            }
        }
        if idxs.is_empty() {
            // Fallback for minimal/subset files: keep all unique non-aux channels
            for (pos, name) in select_edf_eeg_channels(&rec, None) {
                let up = name.trim().to_ascii_uppercase();
                if seen.insert(up) {
                    idxs.push(pos);
                    ch_names.push(name);
                }
            }
        }
        if idxs.is_empty() {
            warnings.push(format!("Skipping '{}' (no EEG channels matched)", fname));
            continue;
        }

        let (data_uv_ct, _c, n_times, sfreq, src_unit) =
            rec.extract_uniform_uv_with_fallback(&idxs, Some(PhysicalUnit::Microvolts))?;
        let dur_sec = (n_times as f64) / sfreq;

        let mut seizures = summary_map
            .get(&fname.to_ascii_lowercase())
            .cloned()
            .unwrap_or_default();
        seizures.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Merge overlapping seizure spans
        let mut merged_sz: Vec<(f64, f64)> = Vec::new();
        for (s, e) in seizures {
            let s = s.max(0.0);
            let e = e.min(dur_sec);
            if e <= s {
                continue;
            }
            if let Some(last) = merged_sz.last_mut() {
                if s <= last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged_sz.push((s, e));
        }

        let mut events = Vec::new();
        let mut prev_end = 0.0;
        for (s, e) in &merged_sz {
            if *s - prev_end >= 2.0 - 1e-6 {
                events.push(RawEvent {
                    onset_sec: prev_end,
                    duration_sec: Some(*s - prev_end),
                    label: "interictal".into(),
                });
            }
            events.push(RawEvent {
                onset_sec: *s,
                duration_sec: Some(*e - *s),
                label: "seizure".into(),
            });
            prev_end = *e;
        }
        if dur_sec - prev_end >= 2.0 - 1e-6 {
            events.push(RawEvent {
                onset_sec: prev_end,
                duration_sec: Some(dur_sec - prev_end),
                label: "interictal".into(),
            });
        }

        let rel = relative_posix_path(raw_dir, path);
        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(),
            session_id: raw_sub,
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
            dataset: "physionet_chbmit".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected chbXX_YY.edf + chbXX-summary.txt".into(),
        });
    }
    Ok((segments, n_files, warnings))
}

/// Decode `physionet_sleepedfx` (`*-PSG.edf` + `*-Hypnogram.edf`, canonical `SC4XX`/`ST7XX`
/// subject ID merging Night 1 & Night 2, exact `duration >= 30.0 - 1e-6`).
pub fn load_physionet_sleepedfx(
    raw_dir: &Path,
) -> Result<(Vec<RawSegment>, usize, Vec<String>), DatasetError> {
    let files = walk_files_sorted(raw_dir)?;
    let psg_re = Regex::new(r"(?i)^((?:SC4|ST7)\d{2})(\d)[A-Z]\d-PSG\.edf$")?;

    // Index all *-Hypnogram.edf files by their 6-char recording prefix (e.g. "SC4001")
    let mut hypno_by_prefix: BTreeMap<String, std::path::PathBuf> = BTreeMap::new();
    for p in &files {
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        if fname.to_ascii_lowercase().ends_with("-hypnogram.edf") && fname.len() >= 6 {
            hypno_by_prefix.insert(fname[..6].to_ascii_uppercase(), p.clone());
        }
    }

    let mut segments = Vec::new();
    let mut n_files = 0usize;
    let mut warnings = Vec::new();

    for path in &files {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        let Some(caps) = psg_re.captures(fname) else {
            continue;
        };
        // Exact 5-char true subject ID (SC400, NOT SC4001 -> merges Night 1 & Night 2!)
        let subject_id = caps[1].to_ascii_uppercase();
        let night_digit = &caps[2];
        let rec_prefix = format!("{}{}", subject_id, night_digit);

        let Some(hypno_path) = hypno_by_prefix.get(&rec_prefix) else {
            warnings.push(format!("Skipping '{}' (missing {}-Hypnogram.edf)", fname, rec_prefix));
            continue;
        };

        let rec = read_edf_file(path)?;
        let hypno = read_edf_file(hypno_path)?;
        let events: Vec<RawEvent> = hypno
            .annotations
            .into_iter()
            .filter(|a| a.description.starts_with("Sleep stage "))
            .map(|a| RawEvent {
                onset_sec: a.onset_sec,
                duration_sec: a.duration_sec.or(Some(30.0)),
                label: a.description,
            })
            .collect();
        if events.is_empty() {
            continue;
        }

        // Sleep-EDF PSG channels: "EEG Fpz-Cz", "EEG Pz-Oz"
        let raw_names = rec.data_channel_names();
        let mut idxs = Vec::new();
        let mut ch_names = Vec::new();
        for (pos, raw_name) in raw_names.iter().enumerate() {
            let up = raw_name.to_ascii_uppercase();
            if up.contains("FPZ-CZ") || up.contains("PZ-OZ") {
                idxs.push(pos);
                ch_names.push(raw_name.clone());
            }
        }
        if idxs.is_empty() {
            for (pos, n) in select_edf_eeg_channels(&rec, None) {
                idxs.push(pos);
                ch_names.push(n);
            }
        }
        let (data_uv_ct, _c, n_times, sfreq, src_unit) =
            rec.extract_uniform_uv_with_fallback(&idxs, Some(PhysicalUnit::Microvolts))?;

        let rel = relative_posix_path(raw_dir, path);
        segments.push(RawSegment {
            subject_id,
            raw_source_group: rel.clone(),
            session_id: format!("night_{}", night_digit),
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
            dataset: "physionet_sleepedfx".into(),
            raw_dir: raw_dir.display().to_string(),
            hint: "Expected SC4001E0-PSG.edf + SC4001EC-Hypnogram.edf".into(),
        });
    }
    Ok((segments, n_files, warnings))
}
