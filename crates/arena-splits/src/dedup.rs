use crate::subject::SplitError;
use arena_core::WindowRecord;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Policy for handling detected exact or scale-invariant duplicate waveforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DuplicatePolicy {
    /// Fail on ANY duplicate cluster (even intra-subject).
    StrictFail,
    /// Fail immediately on any cross-subject duplicate or label-conflict duplicate (default!).
    FailOnCrossSubject,
    /// Deterministically keep the first canonical occurrence of every duplicate cluster and
    /// exclude duplicates from all splits, recording every dropped index in the audit report.
    DropDuplicates,
    /// Diagnostic reporting only (for `eeg-arena audit`).
    ReportOnly,
}

impl Default for DuplicatePolicy {
    fn default() -> Self {
        Self::FailOnCrossSubject
    }
}

/// Classification of a duplicate waveform cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DuplicateKind {
    ExactBlake3,
    NormalizedQuantizedFingerprint,
}

/// A cluster of two or more windows sharing an identical or near-identical waveform.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuplicateCluster {
    pub kind: DuplicateKind,
    pub key: String,
    pub window_indices: Vec<usize>,
    pub subject_ids: Vec<String>,
    pub is_cross_subject: bool,
    pub has_label_conflict: bool,
}

/// Cross-subject identical / near-identical recording pair (catches `capslpdb` `rbd10==rbd11`
/// and `figshare_stroke` `sub-04==sub-05` whole-recording cross-subject contamination!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuplicateRecordingPair {
    pub subject_a: String,
    pub recording_a: String,
    pub subject_b: String,
    pub recording_b: String,
    pub shared_windows: usize,
    pub overlap_fraction: f64,
}

/// Full report produced by the Built-In Duplicate Waveform Gate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuplicateGateReport {
    pub n_windows_scanned: usize,
    pub n_exact_clusters: usize,
    pub n_norm_only_clusters: usize,
    pub n_cross_subject_clusters: usize,
    pub n_label_conflict_clusters: usize,
    pub n_intra_subject_clusters: usize,
    pub n_duplicate_windows_total: usize,
    pub identical_recordings: Vec<DuplicateRecordingPair>,
    pub dropped_indices: Vec<usize>,
    pub clusters: Vec<DuplicateCluster>,
    pub passed: bool,
}

/// Scan all non-quarantined windows for BOTH exact Blake3 duplicates AND scale/offset-invariant
/// normalized quantized fingerprint duplicates (catching `TUEV v2.0.1`-style cross-subject leaks!).
///
/// Returns `(eligible_indices, report)` or `Err(SplitError::DuplicateGateBlocked)` when
/// policy forbids proceeding.
pub fn run_duplicate_gate(
    windows: &[WindowRecord],
    policy: DuplicatePolicy,
) -> Result<(Vec<usize>, DuplicateGateReport), SplitError> {
    let mut exact_groups: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    let mut norm_groups: BTreeMap<u64, Vec<usize>> = BTreeMap::new();

    for (pos, w) in windows.iter().enumerate() {
        if w.quarantined {
            continue;
        }
        exact_groups.entry(w.blake3_hash.as_str()).or_default().push(pos);
        norm_groups.entry(w.norm_fingerprint).or_default().push(pos);
    }

    let mut clusters = Vec::new();
    let mut exact_covered_sets: BTreeSet<Vec<usize>> = BTreeSet::new();
    let mut n_exact_clusters = 0usize;
    let mut n_norm_only_clusters = 0usize;

    let build_cluster = |kind: DuplicateKind, key: String, idxs: Vec<usize>| -> DuplicateCluster {
        let mut subs = BTreeSet::new();
        let mut int_labels = BTreeSet::new();
        for &i in &idxs {
            subs.insert(windows[i].subject_id.clone());
            if let Some(y) = windows[i].label_int {
                int_labels.insert(y);
            }
        }
        let subject_ids: Vec<String> = subs.into_iter().collect();
        let is_cross_subject = subject_ids.len() > 1;
        let has_label_conflict = int_labels.len() > 1;
        DuplicateCluster {
            kind,
            key,
            window_indices: idxs,
            subject_ids,
            is_cross_subject,
            has_label_conflict,
        }
    };

    for (hash, mut idxs) in exact_groups {
        if idxs.len() > 1 {
            idxs.sort_unstable();
            exact_covered_sets.insert(idxs.clone());
            clusters.push(build_cluster(
                DuplicateKind::ExactBlake3,
                hash.to_string(),
                idxs,
            ));
            n_exact_clusters += 1;
        }
    }

    for (fp, mut idxs) in norm_groups {
        if idxs.len() > 1 {
            idxs.sort_unstable();
            if !exact_covered_sets.contains(&idxs) {
                clusters.push(build_cluster(
                    DuplicateKind::NormalizedQuantizedFingerprint,
                    format!("{:016x}", fp),
                    idxs,
                ));
                n_norm_only_clusters += 1;
            }
        }
    }

    let n_cross_subject_clusters = clusters.iter().filter(|c| c.is_cross_subject).count();
    let n_label_conflict_clusters = clusters.iter().filter(|c| c.has_label_conflict).count();
    let n_intra_subject_clusters = clusters.iter().filter(|c| !c.is_cross_subject).count();

    // Detect whole-recording cross-subject duplicates (e.g. rbd10 == rbd11, sub-04 == sub-05):
    // count shared duplicate fingerprints between distinct (subject, recording) pairs across subjects!
    let mut rec_totals: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for w in windows.iter().filter(|w| !w.quarantined) {
        *rec_totals
            .entry((w.subject_id.as_str(), w.recording_id.as_str()))
            .or_insert(0) += 1;
    }
    let mut cross_rec_shared: BTreeMap<((&str, &str), (&str, &str)), usize> = BTreeMap::new();
    for c in &clusters {
        if !c.is_cross_subject {
            continue;
        }
        let mut recs_in_cluster: Vec<(&str, &str)> = c
            .window_indices
            .iter()
            .map(|&i| (windows[i].subject_id.as_str(), windows[i].recording_id.as_str()))
            .collect();
        recs_in_cluster.sort_unstable();
        recs_in_cluster.dedup();
        for a in 0..recs_in_cluster.len() {
            for b in (a + 1)..recs_in_cluster.len() {
                if recs_in_cluster[a].0 != recs_in_cluster[b].0 {
                    *cross_rec_shared
                        .entry((recs_in_cluster[a], recs_in_cluster[b]))
                        .or_insert(0) += 1;
                }
            }
        }
    }
    let mut identical_recordings = Vec::new();
    for ((ra, rb), shared) in cross_rec_shared {
        let min_len = rec_totals
            .get(&ra)
            .copied()
            .unwrap_or(1)
            .min(rec_totals.get(&rb).copied().unwrap_or(1))
            .max(1);
        let frac = (shared as f64) / (min_len as f64);
        if frac >= 0.50 && shared >= 2 {
            identical_recordings.push(DuplicateRecordingPair {
                subject_a: ra.0.to_string(),
                recording_a: ra.1.to_string(),
                subject_b: rb.0.to_string(),
                recording_b: rb.1.to_string(),
                shared_windows: shared,
                overlap_fraction: frac,
            });
        }
    }

    // Determine duplicate windows to drop (every window after the first canonical index in a cluster)
    let mut dup_drop_set: BTreeSet<usize> = BTreeSet::new();
    for c in &clusters {
        // For label conflicts under DropDuplicates, drop ALL conflicting instances!
        if c.has_label_conflict {
            for &i in &c.window_indices {
                dup_drop_set.insert(i);
            }
        } else {
            for &i in c.window_indices.iter().skip(1) {
                dup_drop_set.insert(i);
            }
        }
    }
    let n_duplicate_windows_total = dup_drop_set.len();

    let blocked = match policy {
        DuplicatePolicy::StrictFail => !clusters.is_empty(),
        DuplicatePolicy::FailOnCrossSubject => {
            n_cross_subject_clusters > 0 || n_label_conflict_clusters > 0
        }
        DuplicatePolicy::DropDuplicates | DuplicatePolicy::ReportOnly => false,
    };

    if blocked {
        return Err(SplitError::DuplicateGateBlocked {
            cross_subject: n_cross_subject_clusters,
            label_conflicts: n_label_conflict_clusters,
            intra_subject: n_intra_subject_clusters,
        });
    }

    let dropped_indices: Vec<usize> = if policy == DuplicatePolicy::DropDuplicates {
        dup_drop_set.iter().copied().collect()
    } else {
        Vec::new()
    };

    let eligible_indices: Vec<usize> = (0..windows.len())
        .filter(|i| {
            !windows[*i].quarantined
                && (policy != DuplicatePolicy::DropDuplicates || !dup_drop_set.contains(i))
        })
        .collect();

    let passed = n_cross_subject_clusters == 0
        && n_label_conflict_clusters == 0
        && identical_recordings.is_empty();
    let report = DuplicateGateReport {
        n_windows_scanned: windows.iter().filter(|w| !w.quarantined).count(),
        n_exact_clusters,
        n_norm_only_clusters,
        n_cross_subject_clusters,
        n_label_conflict_clusters,
        n_intra_subject_clusters,
        n_duplicate_windows_total,
        identical_recordings,
        dropped_indices,
        clusters,
        passed,
    };

    Ok((eligible_indices, report))
}
