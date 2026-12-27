pub mod bcic;
pub mod mat_datasets;
pub mod other;
pub mod physionet;
pub mod tuh;

use crate::error::DatasetError;
use crate::registry::{DatasetSpec, EpochStrategy, ReferencePolicy, TaskSpec};
use arena_core::{
    atomic_write_bytes, audit_signal_units, audit_subject_rms_spread, exact_window_samples,
    resolve_channels, select_channel_system, window_blake3_hex, window_norm_fingerprint,
    ChannelPolicy, ChannelSystem, EegBinManifest, PhysicalUnit, ProvenanceMetadata,
    SubjectRmsSpreadReport, UnitAuditReport, UnitBounds, UnitPolicy, WindowRecord,
};
use arena_dsp::{compute_window_qc, preprocess_recording, DspConfig, LineNoisePolicy};
use arena_io::{EegBinWriter, NewWindowMeta};
use arena_splits::{run_duplicate_gate, DuplicateGateReport, DuplicatePolicy};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// One discrete point-event or long-interval annotation emitted by a dataset recipe.
#[derive(Debug, Clone)]
pub struct RawEvent {
    pub onset_sec: f64,
    pub duration_sec: Option<f64>,
    pub label: String,
}

/// One continuous recording OR one discrete trial produced by a dataset format decoder.
/// For datasets with `per_trial_filtering = true`, each discrete trial is returned as its own
/// `RawSegment` so DSP filters never bleed across trial seams!
#[derive(Debug, Clone)]
pub struct RawSegment {
    pub subject_id: String,
    pub raw_source_group: String,
    pub session_id: String,
    pub recording_id: String,
    pub ch_names: Vec<String>,
    pub custom_rename: Option<BTreeMap<String, String>>,
    /// Flat `[C, T]` signal already converted cleanly to canonical microvolts (`uV`).
    pub data_uv_ct: Vec<f32>,
    pub n_times: usize,
    pub sfreq: f64,
    pub source_unit: PhysicalUnit,
    pub events: Vec<RawEvent>,
    /// Optional explicit sample offset if this segment is a trial inside a session.
    pub base_sample_offset: u64,
}

/// Runtime ingestion options for `ingest_dataset`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestConfig {
    /// Target sampling rate in Hz (default: `200.0`).
    pub target_sfreq: f64,
    /// Bandpass low-cut frequency in Hz (default: `Some(0.5)`).
    pub low_cut_hz: Option<f64>,
    /// Bandpass high-cut frequency in Hz (default: `Some(45.0)`).
    pub high_cut_hz: Option<f64>,
    /// Channel montage selector (default: `ChannelSystem::All`).
    pub channel_system: ChannelSystem,
    /// Optional subject limit (for streaming/smoke verification).
    pub max_subjects: Option<usize>,
    /// Strict benchmark seal mode: hard-fail on incomplete subject count or any missing task class.
    pub strict: bool,
    /// Explicit override allowing partial subject subsets (sets `strict = false` for subject/class completeness).
    pub allow_partial: bool,
    /// Override unit policy (default: `UnitPolicy::StrictFail`).
    pub unit_policy: UnitPolicy,
}

impl Default for IngestConfig {
    fn default() -> Self {
        Self {
            target_sfreq: 200.0,
            low_cut_hz: Some(0.5),
            high_cut_hz: Some(45.0),
            channel_system: ChannelSystem::All,
            max_subjects: None,
            strict: true,
            allow_partial: false,
            unit_policy: UnitPolicy::StrictFail,
        }
    }
}

/// Complete forensic ingestion summary written atomically alongside `.eegbin` + `.meta.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestReport {
    pub dataset_id: String,
    pub task_name: String,
    pub out_meta_path: String,
    pub n_files_processed: usize,
    pub n_segments_processed: usize,
    pub n_subjects: usize,
    pub expected_subjects: usize,
    pub n_channels: usize,
    pub n_times: usize,
    pub sfreq: f64,
    pub n_epochs_extracted: usize,
    pub n_epochs_kept: usize,
    pub n_duplicates_dropped: usize,
    pub n_label_conflicts_dropped: usize,
    pub dropped_flat_channels: Vec<String>,
    pub class_counts: BTreeMap<i32, usize>,
    pub unit_audit: UnitAuditReport,
    pub subject_rms_spread: SubjectRmsSpreadReport,
    pub duplicate_gate: DuplicateGateReport,
    pub warnings: Vec<String>,
    pub overall_pass: bool,
}

/// Recursively walk a directory collecting all files sorted lexicographically by relative path.
pub fn walk_files_sorted(root: &Path) -> Result<Vec<PathBuf>, DatasetError> {
    let mut out = Vec::new();
    fn visit(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), DatasetError> {
        if !dir.exists() {
            return Ok(());
        }
        let mut entries: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                visit(&p, out)?;
            } else if p.is_file() {
                out.push(p);
            }
        }
        Ok(())
    }
    if root.is_file() {
        out.push(root.to_path_buf());
    } else {
        visit(root, &mut out)?;
    }
    out.sort();
    Ok(out)
}

/// Compute stable POSIX-style relative path string (`/`-separated) from `root` to `path`.
pub fn relative_posix_path(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.to_string_lossy().replace('\\', "/")
}

/// Apply in-place Common Average Reference (CAR) per sample across all `c` channels in `[C, T]`.
/// Used BEFORE filtering for reference-free BioSemi `.bdf` recordings (`other_migrainedb`),
/// eliminating floating CMS/DRL potentials and `8,514x` inter-subject RMS spread!
pub fn apply_car_inplace(data_ct: &mut [f32], c: usize, t: usize) {
    if c <= 1 || t == 0 || data_ct.len() != c * t {
        return;
    }
    let inv_c = 1.0 / (c as f64);
    for s in 0..t {
        let mut mean = 0.0f64;
        for ch in 0..c {
            let v = data_ct[ch * t + s];
            if v.is_finite() {
                mean += v as f64;
            }
        }
        mean *= inv_c;
        for ch in 0..c {
            data_ct[ch * t + s] = ((data_ct[ch * t + s] as f64) - mean) as f32;
        }
    }
}

/// Detect channels whose standard deviation is `< 0.05 uV` across a recording `[C, T]`.
fn detect_flat_channel_flags(data_ct: &[f32], c: usize, t: usize) -> Vec<bool> {
    let mut flat = vec![false; c];
    if t == 0 {
        return flat;
    }
    for ch in 0..c {
        let slice = &data_ct[ch * t..(ch + 1) * t];
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for &v in slice {
            if v.is_finite() {
                sum += v as f64;
                cnt += 1;
            }
        }
        if cnt == 0 {
            flat[ch] = true;
            continue;
        }
        let mean = sum / (cnt as f64);
        let mut sq = 0.0f64;
        for &v in slice {
            if v.is_finite() {
                let d = (v as f64) - mean;
                sq += d * d;
            }
        }
        let std = (sq / (cnt as f64)).sqrt();
        if std < 0.05 {
            flat[ch] = true;
        }
    }
    flat
}

struct CandidateEpoch {
    data_ct: Vec<f32>,
    meta: NewWindowMeta,
    record: WindowRecord,
}

/// Unified leak-proof ingestion pipeline shared by all 25 dataset recipes.
#[allow(clippy::too_many_arguments)]
pub fn run_ingestion_pipeline(
    spec: &DatasetSpec,
    task: &TaskSpec,
    segments: Vec<RawSegment>,
    n_files_processed: usize,
    out_dir: &Path,
    cfg: &IngestConfig,
    extra_warnings: Vec<String>,
) -> Result<(EegBinManifest, IngestReport), DatasetError> {
    if segments.is_empty() {
        return Err(DatasetError::ZeroEpochs {
            dataset: spec.id.clone(),
            task: task.name.clone(),
            reason: "decoder produced 0 raw segments".into(),
        });
    }

    let mut warnings = extra_warnings;
    if let Some(ref w) = task.cs_warning {
        warnings.push(format!("CS_WARNING: {}", w));
    }

    // Subject cap & completeness verification
    let mut all_subjects: BTreeSet<String> = BTreeSet::new();
    for seg in &segments {
        all_subjects.insert(seg.subject_id.clone());
    }
    let allowed_subjects: Option<BTreeSet<String>> = cfg.max_subjects.map(|max_s| {
        all_subjects.iter().take(max_s).cloned().collect()
    });
    let segments: Vec<RawSegment> = match allowed_subjects {
        Some(ref set) => segments
            .into_iter()
            .filter(|s| set.contains(&s.subject_id))
            .collect(),
        None => segments,
    };

    let unique_subjects: BTreeSet<String> =
        segments.iter().map(|s| s.subject_id.clone()).collect();
    let enforce_complete = cfg.strict && !cfg.allow_partial && cfg.max_subjects.is_none();
    if enforce_complete && unique_subjects.len() < spec.expected_subjects {
        return Err(DatasetError::IncompleteSubjects {
            dataset: spec.id.clone(),
            found: unique_subjects.len(),
            expected: spec.expected_subjects,
        });
    }
    if unique_subjects.len() < spec.expected_subjects {
        warnings.push(format!(
            "Partial subject subset: {}/{} expected subjects present",
            unique_subjects.len(),
            spec.expected_subjects
        ));
    }

    // Exact half-open window length T = round((tmax - tmin) * target_sfreq)
    let window_sec = task.window_sec();
    let n_times_win = exact_window_samples(cfg.target_sfreq, window_sec)?;

    // Resolve channels schema-first for every segment, intersect common EEG channels across segments
    struct ResolvedSegment {
        seg: RawSegment,
        ch_names: Vec<String>,
        raw_indices: Vec<usize>,
        coords6: Vec<[f32; 6]>,
        flat_flags: Vec<bool>,
    }

    let mut resolved_segs = Vec::with_capacity(segments.len());
    let mut common_order: Option<Vec<String>> = None;
    let mut common_set: Option<BTreeSet<String>> = None;

    for seg in segments {
        let rep = resolve_channels(
            &seg.ch_names,
            seg.custom_rename.as_ref(),
            ChannelPolicy::WarnUnmapped,
        )?;
        let selected = select_channel_system(&rep, &cfg.channel_system);
        if selected.is_empty() {
            continue;
        }
        let ch_names: Vec<String> = selected.iter().map(|c| c.canonical_name.clone()).collect();
        let raw_indices: Vec<usize> = selected.iter().map(|c| c.raw_index).collect();
        let coords6: Vec<[f32; 6]> = selected.iter().map(|c| c.coords6).collect();
        let flat_all = detect_flat_channel_flags(&seg.data_uv_ct, seg.ch_names.len(), seg.n_times);
        let flat_flags: Vec<bool> = raw_indices.iter().map(|&i| flat_all[i]).collect();

        let seg_set: BTreeSet<String> = ch_names.iter().cloned().collect();
        match (&mut common_order, &mut common_set) {
            (None, None) => {
                common_order = Some(ch_names.clone());
                common_set = Some(seg_set);
            }
            (Some(_), Some(cset)) => {
                *cset = cset.intersection(&seg_set).cloned().collect();
            }
            _ => {}
        }

        resolved_segs.push(ResolvedSegment {
            seg,
            ch_names,
            raw_indices,
            coords6,
            flat_flags,
        });
    }

    if resolved_segs.is_empty() {
        return Err(DatasetError::ZeroEpochs {
            dataset: spec.id.clone(),
            task: task.name.clone(),
            reason: "no segments retained after channel resolution".into(),
        });
    }

    let mut final_ch_names: Vec<String> = common_order
        .unwrap()
        .into_iter()
        .filter(|c| common_set.as_ref().unwrap().contains(c))
        .collect();

    // Optionally drop channels that are always-flat (>= 90% of segments, e.g. figshare_stroke!)
    let mut dropped_flat_channels = Vec::new();
    if spec.drop_flat_channels && !final_ch_names.is_empty() {
        let mut flat_counts: BTreeMap<String, usize> = BTreeMap::new();
        for rs in &resolved_segs {
            for (pos, cname) in rs.ch_names.iter().enumerate() {
                if rs.flat_flags[pos] {
                    *flat_counts.entry(cname.clone()).or_insert(0) += 1;
                }
            }
        }
        let n_segs = resolved_segs.len() as f64;
        final_ch_names.retain(|cname| {
            let frac = (flat_counts.get(cname).copied().unwrap_or(0) as f64) / n_segs;
            if frac >= 0.90 {
                dropped_flat_channels.push(cname.clone());
                false
            } else {
                true
            }
        });
        if !dropped_flat_channels.is_empty() {
            warnings.push(format!(
                "Automatically dropped always-flat channel(s): {:?}",
                dropped_flat_channels
            ));
        }
    }

    if final_ch_names.is_empty() {
        return Err(DatasetError::InvariantViolation {
            dataset: spec.id.clone(),
            reason: "common EEG channel intersection is empty".into(),
        });
    }

    // Extract canonical coordinates for `final_ch_names` from the first segment
    let first_coord_map: BTreeMap<&str, [f32; 6]> = resolved_segs[0]
        .ch_names
        .iter()
        .zip(resolved_segs[0].coords6.iter())
        .map(|(n, &co)| (n.as_str(), co))
        .collect();
    let final_coords6: Vec<[f32; 6]> = final_ch_names
        .iter()
        .map(|n| first_coord_map[n.as_str()])
        .collect();
    let n_ch = final_ch_names.len();

    // Process each segment: extract canonical channels -> optional BioSemi CAR -> dataset-owned DSP -> epoching
    let mut candidates: Vec<CandidateEpoch> = Vec::new();
    let mut applied_notches_summary: Vec<f64> = Vec::new();
    let mut first_source_unit = PhysicalUnit::Microvolts;
    let n_segments_processed = resolved_segs.len();

    for (seg_idx, rs) in resolved_segs.into_iter().enumerate() {
        if seg_idx == 0 {
            first_source_unit = rs.seg.source_unit;
        }
        let name_to_raw_idx: BTreeMap<&str, usize> = rs
            .ch_names
            .iter()
            .zip(rs.raw_indices.iter())
            .map(|(n, &idx)| (n.as_str(), idx))
            .collect();

        let t_raw = rs.seg.n_times;
        let mut seg_uv = Vec::with_capacity(n_ch * t_raw);
        for cname in &final_ch_names {
            let raw_ch = name_to_raw_idx[cname.as_str()];
            let base = raw_ch * t_raw;
            seg_uv.extend_from_slice(&rs.seg.data_uv_ct[base..base + t_raw]);
        }

        // Mandatory BioSemi CAR BEFORE bandpass/highpass filtering (fixes 8,514x MigraineDB spread!)
        if spec.reference_policy == ReferencePolicy::CommonAverageBeforeFilter {
            apply_car_inplace(&mut seg_uv, n_ch, t_raw);
        }

        // Dataset-owned Nyquist-safe power-line notch (fixes 50/60 Hz mismatch & 49 Hz @ 100 Hz bug!)
        let nyq = 0.5 * rs.seg.sfreq;
        let line_hz = spec.line_freq.hz();
        let line_noise = if line_hz < nyq - 2.0 {
            LineNoisePolicy::Fixed {
                freq_hz: line_hz,
                include_harmonics: true,
                q_factor: 30.0,
            }
        } else {
            LineNoisePolicy::Disabled
        };

        // Clamp high_cut safely below both input Nyquist and target Nyquist
        let effective_hi = cfg.high_cut_hz.map(|h| {
            let max_safe = (0.5 * rs.seg.sfreq).min(0.5 * cfg.target_sfreq) - 1.0;
            h.min(max_safe)
        });
        let dsp_cfg = DspConfig {
            filter_order: 4,
            low_cut_hz: cfg.low_cut_hz,
            high_cut_hz: effective_hi.filter(|&h| h > cfg.low_cut_hz.unwrap_or(0.0) + 0.5),
            line_noise,
            target_sfreq: Some(cfg.target_sfreq),
            common_average_ref: false, // Already applied pre-filter when required
        };

        let proc = preprocess_recording(&seg_uv, n_ch, t_raw, rs.seg.sfreq, &dsp_cfg)?;
        if applied_notches_summary.is_empty() && !proc.line_noise.applied_notches_hz.is_empty() {
            applied_notches_summary = proc.line_noise.applied_notches_hz.clone();
        }

        // Extract exact half-open epochs [start, start + n_times_win)
        let mut push_epoch = |start_samp: isize, label_int: i32| {
            if start_samp < 0 {
                return;
            }
            let st = start_samp as usize;
            if st + n_times_win > proc.n_times {
                return;
            }
            let mut win_buf = Vec::with_capacity(n_ch * n_times_win);
            for ch in 0..n_ch {
                let base = ch * proc.n_times + st;
                win_buf.extend_from_slice(&proc.data[base..base + n_times_win]);
            }
            let blake3_hash = window_blake3_hex(&win_buf);
            let norm_fingerprint = window_norm_fingerprint(&win_buf, n_ch, n_times_win);
            let qc = compute_window_qc(&win_buf, n_ch, n_times_win, cfg.target_sfreq);
            let idx = candidates.len();
            let meta = NewWindowMeta {
                subject_id: rs.seg.subject_id.clone(),
                raw_source_group: rs.seg.raw_source_group.clone(),
                session_id: rs.seg.session_id.clone(),
                recording_id: rs.seg.recording_id.clone(),
                start_sample: rs.seg.base_sample_offset + (st as u64),
                label_int: Some(label_int),
                label_float: None,
                quarantined: false,
            };
            let record = WindowRecord {
                index: idx,
                subject_id: meta.subject_id.clone(),
                raw_source_group: meta.raw_source_group.clone(),
                session_id: meta.session_id.clone(),
                recording_id: meta.recording_id.clone(),
                start_sample: meta.start_sample,
                label_int: meta.label_int,
                label_float: meta.label_float,
                blake3_hash,
                norm_fingerprint,
                qc,
                quarantined: false,
            };
            candidates.push(CandidateEpoch {
                data_ct: win_buf,
                meta,
                record,
            });
        };

        for ev in &rs.seg.events {
            // Exact match only (zero substring matching!)
            let Some(&label_int) = task.event_map.get(&ev.label) else {
                continue;
            };
            match task.strategy {
                EpochStrategy::PointEvent => {
                    let start_sec = ev.onset_sec + task.tmin_sec;
                    let start_samp = (start_sec * cfg.target_sfreq).round() as isize;
                    push_epoch(start_samp, label_int);
                }
                EpochStrategy::LongIntervalNonOverlapping => {
                    let dur = ev.duration_sec.unwrap_or(window_sec);
                    // Inclusive tolerance `duration >= window_sec - 1e-6` kills exact-length drops!
                    if dur + 1e-6 < window_sec {
                        continue;
                    }
                    let n_sub = ((dur + 1e-6) / window_sec).floor() as usize;
                    let base_samp = ((ev.onset_sec + task.tmin_sec) * cfg.target_sfreq).round() as isize;
                    for k in 0..n_sub {
                        let st = base_samp + (k * n_times_win) as isize;
                        push_epoch(st, label_int);
                    }
                }
            }
        }
    }

    let n_epochs_extracted = candidates.len();
    if n_epochs_extracted == 0 {
        return Err(DatasetError::ZeroEpochs {
            dataset: spec.id.clone(),
            task: task.name.clone(),
            reason: "no events matched task schema within recording bounds".into(),
        });
    }

    // Built-in BLAKE3 exact + scale-invariant duplicate gate (drops duplicates & both halves of label conflicts!)
    let cand_records: Vec<WindowRecord> = candidates.iter().map(|c| c.record.clone()).collect();
    let (kept_indices, dup_report) =
        run_duplicate_gate(&cand_records, DuplicatePolicy::DropDuplicates)?;
    let n_duplicates_dropped = dup_report.dropped_indices.len();
    let n_label_conflicts_dropped = dup_report.n_label_conflict_clusters;

    if !dup_report.identical_recordings.is_empty() {
        warnings.push(format!(
            "Quarantined {} cross-subject identical recording pair(s) via BLAKE3 dedup (e.g. {} == {})",
            dup_report.identical_recordings.len(),
            dup_report.identical_recordings[0].subject_a,
            dup_report.identical_recordings[0].subject_b
        ));
    }
    if n_duplicates_dropped > 0 {
        warnings.push(format!(
            "Deduplication gate removed {} duplicate/conflicting epoch(s) ({} exact clusters, {} label-conflict clusters)",
            n_duplicates_dropped, dup_report.n_exact_clusters, n_label_conflicts_dropped
        ));
    }

    if kept_indices.is_empty() {
        return Err(DatasetError::ZeroEpochs {
            dataset: spec.id.clone(),
            task: task.name.clone(),
            reason: "all extracted epochs were dropped as contradictory duplicates".into(),
        });
    }

    // Collect kept epochs, verify non-empty classes, audit physical units & inter-subject RMS spread
    let mut flat_all = Vec::with_capacity(kept_indices.len() * n_ch * n_times_win);
    let mut kept_subjects = Vec::with_capacity(kept_indices.len());
    let mut class_counts: BTreeMap<i32, usize> = BTreeMap::new();
    for cls in 0..(task.num_classes as i32) {
        class_counts.insert(cls, 0);
    }

    for &idx in &kept_indices {
        flat_all.extend_from_slice(&candidates[idx].data_ct);
        kept_subjects.push(candidates[idx].meta.subject_id.clone());
        if let Some(y) = candidates[idx].meta.label_int {
            *class_counts.entry(y).or_insert(0) += 1;
        }
    }

    let missing_classes: Vec<i32> = class_counts
        .iter()
        .filter(|(_, &cnt)| cnt == 0)
        .map(|(&c, _)| c)
        .collect();
    if !missing_classes.is_empty() {
        if enforce_complete {
            return Err(DatasetError::InvariantViolation {
                dataset: spec.id.clone(),
                reason: format!(
                    "task '{}' has 0 epochs for class(es) {:?} (phantom-class guard!)",
                    task.name, missing_classes
                ),
            });
        } else {
            warnings.push(format!(
                "Partial-subset warning: class(es) {:?} have 0 epochs in this subset",
                missing_classes
            ));
        }
    }

    let bounds = UnitBounds::default();
    let unit_audit = audit_signal_units(
        &flat_all,
        kept_indices.len(),
        n_ch,
        n_times_win,
        PhysicalUnit::Microvolts,
        &bounds,
    )?;
    if cfg.unit_policy == UnitPolicy::StrictFail && !unit_audit.passed {
        return Err(DatasetError::InvariantViolation {
            dataset: spec.id.clone(),
            reason: format!("Unit audit failed: {}", unit_audit.message),
        });
    }

    let subject_rms_spread = audit_subject_rms_spread(
        &flat_all,
        &kept_subjects,
        n_ch,
        n_times_win,
        PhysicalUnit::Microvolts,
        &bounds,
        100.0,
    )?;
    if cfg.unit_policy == UnitPolicy::StrictFail && !subject_rms_spread.passed {
        return Err(DatasetError::InvariantViolation {
            dataset: spec.id.clone(),
            reason: format!("Inter-subject RMS spread audit failed: {}", subject_rms_spread.message),
        });
    }

    // Write atomic `.eegbin` + `.meta.json` + `.ingest_report.json`
    std::fs::create_dir_all(out_dir)?;
    let stem = out_dir.join(format!("{}__{}", spec.id, task.name));
    let mut notes = vec![
        format!("line_freq_hz={}", spec.line_freq.hz()),
        format!("reference_policy={:?}", spec.reference_policy),
        format!("per_trial_filtering={}", spec.per_trial_filtering),
        format!("duplicates_dropped={}", n_duplicates_dropped),
    ];
    notes.extend(warnings.iter().cloned());

    let prov = ProvenanceMetadata {
        generator: format!("eeg-arena-rs v{} (arena-datasets)", env!("CARGO_PKG_VERSION")),
        mode: "clean_raw_ingest".into(),
        source_unit: first_source_unit,
        unit_scale_applied: first_source_unit.to_uv_scale(),
        bandpass_hz: match (cfg.low_cut_hz, cfg.high_cut_hz) {
            (Some(lo), Some(hi)) => Some((lo, hi)),
            _ => None,
        },
        notch_applied_hz: applied_notches_summary,
        detected_line_noise_hz: Some(spec.line_freq.hz()),
        off_by_one_stripped: false,
        notes,
    };

    let mut writer = EegBinWriter::create(
        &stem,
        spec.id.clone(),
        task.name.clone(),
        task.task_type,
        n_ch,
        n_times_win,
        cfg.target_sfreq,
        final_ch_names,
        final_coords6,
        task.label_names.clone(),
        PhysicalUnit::Microvolts,
        prov,
    )?;

    for &idx in &kept_indices {
        writer.push_window(&candidates[idx].data_ct, candidates[idx].meta.clone())?;
    }
    let manifest = writer.finish()?;

    let kept_unique_subs: BTreeSet<&str> =
        kept_subjects.iter().map(|s| s.as_str()).collect();
    let overall_pass = unit_audit.passed
        && subject_rms_spread.passed
        && (missing_classes.is_empty() || !enforce_complete);

    let report = IngestReport {
        dataset_id: spec.id.clone(),
        task_name: task.name.clone(),
        out_meta_path: stem.with_extension("meta.json").display().to_string(),
        n_files_processed,
        n_segments_processed,
        n_subjects: kept_unique_subs.len(),
        expected_subjects: spec.expected_subjects,
        n_channels: n_ch,
        n_times: n_times_win,
        sfreq: cfg.target_sfreq,
        n_epochs_extracted,
        n_epochs_kept: kept_indices.len(),
        n_duplicates_dropped,
        n_label_conflicts_dropped,
        dropped_flat_channels,
        class_counts,
        unit_audit,
        subject_rms_spread,
        duplicate_gate: dup_report,
        warnings,
        overall_pass,
    };

    let report_path = out_dir.join(format!("{}__{}.ingest_report.json", spec.id, task.name));
    let report_json = serde_json::to_string_pretty(&report)?;
    atomic_write_bytes(&report_path, report_json.as_bytes())?;

    Ok((manifest, report))
}
