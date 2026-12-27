use crate::dedup::{run_duplicate_gate, DuplicateGateReport, DuplicatePolicy};
use crate::rng::SplitRng;
use crate::subject::SplitError;
use arena_core::{atomic_write_bytes, WindowRecord};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Evaluation split protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitMode {
    /// Stratified K-Fold Cross-Subject (evaluates ALL K folds by default; zero subject overlap!).
    CrossSubject,
    /// Leave-One-Subject-Out with deterministic validation subject selection.
    Loso,
    /// Recording/Session-Blocked Within-Subject with temporal guard gap (NEVER shuffles adjacent epochs!).
    WithinSubjectBlocked,
}

/// Complete configuration for generating a leak-proof split manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitConfig {
    pub mode: SplitMode,
    /// Number of folds for CrossSubject or WithinSubjectBlocked (default: 5; evaluates ALL folds!).
    pub k_folds: usize,
    /// Deterministic Blake3 seed.
    pub seed: u64,
    /// Fraction of non-test subjects used as validation in LOSO (default: 0.15, min 1 subject).
    pub loso_val_ratio: f64,
    /// Guard gap in windows dropped between adjacent train/val/test temporal blocks in WS mode.
    pub ws_guard_gap_windows: usize,
    /// Duplicate waveform gate enforcement policy (default: `FailOnCrossSubject`).
    pub duplicate_policy: DuplicatePolicy,
    /// Require every class present in the dataset to appear in `train`, `val`, and `test` of
    /// every fold (for `CrossSubject` & `WithinSubjectBlocked`; for `Loso` enforced on `train`).
    /// Prevents zero-class folds (`other_migrainedb` Fold 4 `kappa=NaN`!). Default: `true`.
    #[serde(default = "default_true_flag")]
    pub require_all_classes_in_every_split: bool,
    /// Optional declared class vocabulary: hard-fails if ANY declared class has 0 samples
    /// (prevents `other_highgammadataset` 0-epoch phantom `tongue` class!).
    #[serde(default)]
    pub expected_classes: Option<Vec<i32>>,
}

fn default_true_flag() -> bool {
    true
}

impl Default for SplitConfig {
    fn default() -> Self {
        Self {
            mode: SplitMode::CrossSubject,
            k_folds: 5,
            seed: 42,
            loso_val_ratio: 0.15,
            ws_guard_gap_windows: 2,
            duplicate_policy: DuplicatePolicy::FailOnCrossSubject,
            require_all_classes_in_every_split: true,
            expected_classes: None,
        }
    }
}

/// A single leak-proof train / val / test fold over window indices.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoldSplit {
    pub fold_index: usize,
    pub label: String,
    pub train_indices: Vec<usize>,
    pub val_indices: Vec<usize>,
    pub test_indices: Vec<usize>,
    pub train_subjects: Vec<String>,
    pub val_subjects: Vec<String>,
    pub test_subjects: Vec<String>,
}

/// Atomic serialized split manifest guaranteeing reproducibility and zero leakage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitManifest {
    pub schema_version: String,
    pub dataset_name: String,
    pub config: SplitConfig,
    pub n_total_windows: usize,
    pub n_eligible_windows: usize,
    pub n_unique_subjects: usize,
    pub duplicate_gate: DuplicateGateReport,
    pub folds: Vec<FoldSplit>,
    pub integrity_verified: bool,
    /// Cryptographic Blake3 certificate over canonical sorted fold assignments & config.
    #[serde(default)]
    pub certificate_blake3: String,
}

impl SplitManifest {
    pub fn save_json_atomic(&self, path: &Path) -> Result<(), SplitError> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| SplitError::Core(arena_core::CoreError::Json(e)))?;
        atomic_write_bytes(path, json.as_bytes())?;
        Ok(())
    }

    pub fn load_json(path: &Path) -> Result<Self, SplitError> {
        let txt = std::fs::read_to_string(path)
            .map_err(|e| SplitError::Core(arena_core::CoreError::Io(e)))?;
        let m: Self = serde_json::from_str(&txt)
            .map_err(|e| SplitError::Core(arena_core::CoreError::Json(e)))?;
        Ok(m)
    }
}

/// Generate a verified, leak-proof `SplitManifest` from `windows`.
pub fn generate_splits(
    dataset_name: &str,
    windows: &[WindowRecord],
    config: &SplitConfig,
) -> Result<SplitManifest, SplitError> {
    // Step 1: Mandatory Duplicate Waveform Gate BEFORE any splitting!
    let (eligible, dup_report) = run_duplicate_gate(windows, config.duplicate_policy)?;
    if eligible.is_empty() {
        return Err(SplitError::InvalidConfig(
            "no eligible windows remain after quarantine/dedup".into(),
        ));
    }

    // Group eligible windows deterministically by canonical subject_id (BTreeMap -> sorted keys!)
    let mut by_subject: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for &idx in &eligible {
        by_subject
            .entry(windows[idx].subject_id.clone())
            .or_default()
            .push(idx);
    }
    let n_unique_subjects = by_subject.len();

    let folds = match config.mode {
        SplitMode::CrossSubject => build_stratified_cs_folds(
            dataset_name,
            windows,
            &by_subject,
            config.k_folds,
            config.seed,
        )?,
        SplitMode::Loso => build_loso_folds(
            dataset_name,
            windows,
            &by_subject,
            config.loso_val_ratio,
            config.seed,
        )?,
        SplitMode::WithinSubjectBlocked => build_blocked_ws_folds(
            windows,
            &by_subject,
            config.k_folds,
            config.ws_guard_gap_windows,
        )?,
    };

    // Step 2: Hard integrity verification across EVERY emitted fold!
    verify_split_integrity(windows, &eligible, &folds, config)?;

    // Compute cryptographic SplitCertificate over all verified folds
    let mut cert = blake3::Hasher::new();
    cert.update(b"arena-split-cert-v1:");
    cert.update(dataset_name.as_bytes());
    cert.update(&config.seed.to_le_bytes());
    for f in &folds {
        cert.update(&(f.fold_index as u64).to_le_bytes());
        for &i in &f.train_indices { cert.update(&(i as u64).to_le_bytes()); }
        cert.update(b"|V|");
        for &i in &f.val_indices { cert.update(&(i as u64).to_le_bytes()); }
        cert.update(b"|T|");
        for &i in &f.test_indices { cert.update(&(i as u64).to_le_bytes()); }
        cert.update(b"|F|");
    }
    let certificate_blake3 = cert.finalize().to_hex().to_string();

    Ok(SplitManifest {
        schema_version: "arena-splits/v1".into(),
        dataset_name: dataset_name.to_string(),
        config: config.clone(),
        n_total_windows: windows.len(),
        n_eligible_windows: eligible.len(),
        n_unique_subjects,
        duplicate_gate: dup_report,
        folds,
        integrity_verified: true,
        certificate_blake3,
    })
}

/// Stratified K-Fold Cross-Subject splitting:
/// Assigns each subject to exactly one of `k` folds using greedy class-distribution balancing
/// (with deterministic Blake3-seeded tie breaking), then generates ALL `k` folds where:
///   test = fold f, val = fold (f + 1) % k, train = all other k - 2 folds.
fn build_stratified_cs_folds(
    dataset_name: &str,
    windows: &[WindowRecord],
    by_subject: &BTreeMap<String, Vec<usize>>,
    k_folds: usize,
    seed: u64,
) -> Result<Vec<FoldSplit>, SplitError> {
    if k_folds < 3 {
        return Err(SplitError::InvalidConfig(format!(
            "CrossSubject requires k_folds >= 3 (for disjoint train/val/test), got {}",
            k_folds
        )));
    }
    if by_subject.len() < k_folds {
        return Err(SplitError::InvalidConfig(format!(
            "CrossSubject k_folds={} exceeds unique subjects {}",
            k_folds,
            by_subject.len()
        )));
    }

    // Collect global class vocabulary
    let mut class_set = BTreeSet::new();
    for idxs in by_subject.values() {
        for &i in idxs {
            if let Some(y) = windows[i].label_int {
                class_set.insert(y);
            }
        }
    }
    let classes: Vec<i32> = class_set.into_iter().collect();
    let class_to_pos: BTreeMap<i32, usize> = classes
        .iter()
        .enumerate()
        .map(|(p, &c)| (c, p))
        .collect();
    let n_cls = classes.len();

    // Build subject summary sorted deterministically, then shuffle ties via SplitRng
    struct SubInfo {
        sub_id: String,
        total: usize,
        hist: Vec<usize>,
        tie_key: u64,
    }
    let mut rng = SplitRng::from_seed("stratified-cs", seed, dataset_name);
    let mut subjects: Vec<SubInfo> = by_subject
        .iter()
        .map(|(sub_id, idxs)| {
            let mut hist = vec![0usize; n_cls];
            for &i in idxs {
                if let Some(y) = windows[i].label_int {
                    hist[class_to_pos[&y]] += 1;
                }
            }
            SubInfo {
                sub_id: sub_id.clone(),
                total: idxs.len(),
                hist,
                tie_key: rng.next_u64(),
            }
        })
        .collect();

    // Sort descending by total window count (largest subjects placed first for optimal balance),
    // breaking ties deterministically with Blake3 PRNG.
    subjects.sort_by(|a, b| b.total.cmp(&a.total).then(a.tie_key.cmp(&b.tie_key)));

    // Target per-fold totals & class histograms
    let total_windows: usize = subjects.iter().map(|s| s.total).sum();
    let target_per_fold = (total_windows as f64) / (k_folds as f64);
    let target_subs_per_fold = (subjects.len() as f64) / (k_folds as f64);
    let mut global_hist = vec![0usize; n_cls];
    for s in &subjects {
        for c in 0..n_cls {
            global_hist[c] += s.hist[c];
        }
    }
    let target_hist: Vec<f64> = global_hist
        .iter()
        .map(|&cnt| (cnt as f64) / (k_folds as f64))
        .collect();

    let mut fold_subs: Vec<Vec<String>> = vec![Vec::new(); k_folds];
    let mut fold_totals = vec![0usize; k_folds];
    let mut fold_hists = vec![vec![0usize; n_cls]; k_folds];

    // Greedy minimum-L2-imbalance placement ensuring every fold gets at least 1 subject
    let mut max_subs_cap = subjects.len().div_ceil(k_folds);
    if max_subs_cap == 0 {
        max_subs_cap = 1;
    }

    for sub in subjects {
        let mut best_f = 0usize;
        let mut best_cost = f64::INFINITY;
        for f in 0..k_folds {
            if fold_subs[f].len() >= max_subs_cap {
                continue;
            }
            // Compute normalized class-distribution + subject-count cost if `sub` goes to fold `f`
            let mut cost = 0.0f64;
            for c in 0..n_cls {
                let after = (fold_hists[f][c] + sub.hist[c]) as f64;
                let denom = target_hist[c].max(1.0);
                let diff = (after - target_hist[c]) / denom;
                cost += diff * diff;
            }
            let tot_diff = ((fold_totals[f] + sub.total) as f64 - target_per_fold)
                / target_per_fold.max(1.0);
            let sub_diff = ((fold_subs[f].len() + 1) as f64 - target_subs_per_fold)
                / target_subs_per_fold.max(1.0);
            cost += tot_diff * tot_diff + 0.5 * sub_diff * sub_diff;

            if cost < best_cost {
                best_cost = cost;
                best_f = f;
            }
        }
        fold_subs[best_f].push(sub.sub_id);
        fold_totals[best_f] += sub.total;
        for c in 0..n_cls {
            fold_hists[best_f][c] += sub.hist[c];
        }
    }

    // Sort subjects inside each fold deterministically
    for fs in &mut fold_subs {
        fs.sort();
    }

    // Emit ALL k_folds (0..k_folds) — never just a single fold!
    let mut folds = Vec::with_capacity(k_folds);
    for test_f in 0..k_folds {
        let val_f = (test_f + 1) % k_folds;
        let mut train_subs = Vec::new();
        let mut val_subs = fold_subs[val_f].clone();
        let mut test_subs = fold_subs[test_f].clone();

        for f in 0..k_folds {
            if f != test_f && f != val_f {
                train_subs.extend(fold_subs[f].iter().cloned());
            }
        }
        train_subs.sort();
        val_subs.sort();
        test_subs.sort();

        let collect_indices = |subs: &[String]| -> Vec<usize> {
            let mut out = Vec::new();
            for s in subs {
                out.extend(by_subject[s].iter().copied());
            }
            out.sort_unstable();
            out
        };

        folds.push(FoldSplit {
            fold_index: test_f,
            label: format!("cs_fold_{}", test_f),
            train_indices: collect_indices(&train_subs),
            val_indices: collect_indices(&val_subs),
            test_indices: collect_indices(&test_subs),
            train_subjects: train_subs,
            val_subjects: val_subs,
            test_subjects: test_subs,
        });
    }

    Ok(folds)
}

/// Leave-One-Subject-Out (LOSO) with deterministic validation subject selection from remaining S-1.
fn build_loso_folds(
    dataset_name: &str,
    _windows: &[WindowRecord],
    by_subject: &BTreeMap<String, Vec<usize>>,
    val_ratio: f64,
    seed: u64,
) -> Result<Vec<FoldSplit>, SplitError> {
    let all_subs: Vec<String> = by_subject.keys().cloned().collect();
    if all_subs.len() < 3 {
        return Err(SplitError::InvalidConfig(format!(
            "LOSO requires >= 3 unique subjects (for disjoint train/val/test), got {}",
            all_subs.len()
        )));
    }
    let n_val = (((all_subs.len() - 1) as f64) * val_ratio.clamp(0.05, 0.5))
        .round()
        .max(1.0)
        .min((all_subs.len() - 2) as f64) as usize;

    let mut folds = Vec::with_capacity(all_subs.len());
    for (fold_idx, test_sub) in all_subs.iter().enumerate() {
        let mut pool: Vec<String> = all_subs
            .iter()
            .filter(|s| *s != test_sub)
            .cloned()
            .collect();
        let mut rng = SplitRng::from_seed("loso-val", seed, &format!("{}|{}", dataset_name, test_sub));
        rng.shuffle(&mut pool);

        let mut val_subs = pool[..n_val].to_vec();
        let mut train_subs = pool[n_val..].to_vec();
        val_subs.sort();
        train_subs.sort();
        let test_subs = vec![test_sub.clone()];

        let collect_indices = |subs: &[String]| -> Vec<usize> {
            let mut out = Vec::new();
            for s in subs {
                out.extend(by_subject[s].iter().copied());
            }
            out.sort_unstable();
            out
        };

        folds.push(FoldSplit {
            fold_index: fold_idx,
            label: format!("loso_{}", test_sub),
            train_indices: collect_indices(&train_subs),
            val_indices: collect_indices(&val_subs),
            test_indices: collect_indices(&test_subs),
            train_subjects: train_subs,
            val_subjects: val_subs,
            test_subjects: test_subs,
        });
    }
    Ok(folds)
}

/// Recording/Session-Blocked Within-Subject (WS) splitting:
/// For every subject and every continuous `(session_id, recording_id)`, orders windows strictly by
/// `start_sample` and partitions into `k_folds` contiguous temporal blocks — NEVER shuffling
/// adjacent epochs! Drops `guard_gap_windows` boundary windows whenever train/val/test blocks
/// touch inside the same continuous recording.
fn build_blocked_ws_folds(
    windows: &[WindowRecord],
    by_subject: &BTreeMap<String, Vec<usize>>,
    k_folds: usize,
    guard_gap_windows: usize,
) -> Result<Vec<FoldSplit>, SplitError> {
    if k_folds < 3 {
        return Err(SplitError::InvalidConfig(format!(
            "WithinSubjectBlocked requires k_folds >= 3, got {}",
            k_folds
        )));
    }

    // Group each subject's windows into ordered continuous recordings
    // Key: (subject_id, session_id, recording_id) -> temporally sorted window indices
    let mut recordings: BTreeMap<(String, String, String), Vec<usize>> = BTreeMap::new();
    for (sub_id, idxs) in by_subject {
        for &i in idxs {
            let w = &windows[i];
            recordings
                .entry((sub_id.clone(), w.session_id.clone(), w.recording_id.clone()))
                .or_default()
                .push(i);
        }
    }
    for idxs in recordings.values_mut() {
        idxs.sort_by_key(|&i| (windows[i].start_sample, i));
    }

    let mut folds = Vec::with_capacity(k_folds);
    let all_subs: Vec<String> = by_subject.keys().cloned().collect();

    for test_f in 0..k_folds {
        let val_f = (test_f + 1) % k_folds;
        let mut train_indices = Vec::new();
        let mut val_indices = Vec::new();
        let mut test_indices = Vec::new();

        for rec_idxs in recordings.values() {
            let n = rec_idxs.len();
            if n < k_folds {
                // Too short to divide into k blocks; assign entire recording cleanly to one block
                let hash_slot = rec_idxs[0] % k_folds;
                if hash_slot == test_f {
                    test_indices.extend(rec_idxs.iter().copied());
                } else if hash_slot == val_f {
                    val_indices.extend(rec_idxs.iter().copied());
                } else {
                    train_indices.extend(rec_idxs.iter().copied());
                }
                continue;
            }

            // Compute contiguous block boundaries [start_b..end_b) for b in 0..k_folds
            let block_bounds = |b: usize| -> (usize, usize) {
                let s = (b * n) / k_folds;
                let e = ((b + 1) * n) / k_folds;
                (s, e)
            };

            // Assign role per position in recording: 0=train, 1=val, 2=test
            let mut roles = vec![0u8; n];
            for b in 0..k_folds {
                let (s, e) = block_bounds(b);
                let role = if b == test_f {
                    2u8
                } else if b == val_f {
                    1u8
                } else {
                    0u8
                };
                for r in &mut roles[s..e] {
                    *r = role;
                }
            }

            // Enforce guard gap around EVERY role transition boundary inside this recording!
            // Specifically: keep test intact, and drop any non-test window within `guard_gap_windows`
            // of a different role (and drop val windows within `guard_gap_windows` of train/test).
            for pos in 0..n {
                let r = roles[pos];
                let mut too_close = false;
                if guard_gap_windows > 0 && r != 2 {
                    let lo = pos.saturating_sub(guard_gap_windows);
                    let hi = (pos + guard_gap_windows).min(n - 1);
                    for q in lo..=hi {
                        if roles[q] != r {
                            // If a train window is near val or test, or val is near test, drop it!
                            if r == 0 || (r == 1 && roles[q] == 2) {
                                too_close = true;
                                break;
                            }
                        }
                    }
                }
                if too_close {
                    continue;
                }
                match r {
                    0 => train_indices.push(rec_idxs[pos]),
                    1 => val_indices.push(rec_idxs[pos]),
                    2 => test_indices.push(rec_idxs[pos]),
                    _ => unreachable!(),
                }
            }
        }

        train_indices.sort_unstable();
        val_indices.sort_unstable();
        test_indices.sort_unstable();

        folds.push(FoldSplit {
            fold_index: test_f,
            label: format!("ws_blocked_fold_{}", test_f),
            train_indices,
            val_indices,
            test_indices,
            train_subjects: all_subs.clone(),
            val_subjects: all_subs.clone(),
            test_subjects: all_subs.clone(),
        });
    }

    Ok(folds)
}

/// Hard-invariant integrity auditor run automatically on every split before returning.
pub fn verify_split_integrity(
    windows: &[WindowRecord],
    eligible: &[usize],
    folds: &[FoldSplit],
    config: &SplitConfig,
) -> Result<(), SplitError> {
    if folds.is_empty() {
        return Err(SplitError::InvalidConfig("no folds produced".into()));
    }

    // Global class vocabulary & non-empty expected class schema check (kills P0-6 phantom class!)
    let global_classes: BTreeSet<i32> = eligible
        .iter()
        .filter_map(|&i| windows[i].label_int)
        .collect();
    if let Some(ref exp_cls) = config.expected_classes {
        let missing: Vec<i32> = exp_cls
            .iter()
            .copied()
            .filter(|c| !global_classes.contains(c))
            .collect();
        if !missing.is_empty() {
            return Err(SplitError::EmptyClassInSchema {
                missing_classes: missing,
            });
        }
    }

    let mut all_test_covered: BTreeSet<usize> = BTreeSet::new();

    for fold in folds {
        let tr: BTreeSet<usize> = fold.train_indices.iter().copied().collect();
        let va: BTreeSet<usize> = fold.val_indices.iter().copied().collect();
        let te: BTreeSet<usize> = fold.test_indices.iter().copied().collect();

        if tr.is_empty() || te.is_empty() {
            return Err(SplitError::IntegrityViolation {
                fold: fold.fold_index,
                reason: format!(
                    "empty partition (train={}, val={}, test={})",
                    tr.len(),
                    va.len(),
                    te.len()
                ),
            });
        }

        // 0. Zero-class / single-class fold guard (kills P0-4 `other_migrainedb` Fold 4 kappa=NaN!)
        if config.require_all_classes_in_every_split && global_classes.len() >= 2 {
            let check_part = |name: &str, idxs: &BTreeSet<usize>| -> Result<(), SplitError> {
                if idxs.is_empty() {
                    return Ok(());
                }
                let present: BTreeSet<i32> = idxs
                    .iter()
                    .filter_map(|&i| windows[i].label_int)
                    .collect();
                let missing: Vec<i32> = global_classes
                    .difference(&present)
                    .copied()
                    .collect();
                if !missing.is_empty() {
                    return Err(SplitError::MissingClassInSplit {
                        fold: fold.fold_index,
                        partition: name.to_string(),
                        missing_classes: missing,
                    });
                }
                Ok(())
            };
            check_part("train", &tr)?;
            if config.mode != SplitMode::Loso {
                check_part("val", &va)?;
                check_part("test", &te)?;
            }
        }

        // 1. Disjoint window indices
        if tr.intersection(&va).next().is_some()
            || tr.intersection(&te).next().is_some()
            || va.intersection(&te).next().is_some()
        {
            return Err(SplitError::IntegrityViolation {
                fold: fold.fold_index,
                reason: "window index overlap between train/val/test".into(),
            });
        }

        // 2. Zero subject overlap for CrossSubject and LOSO
        if matches!(config.mode, SplitMode::CrossSubject | SplitMode::Loso) {
            let sub_tr: BTreeSet<&str> =
                tr.iter().map(|&i| windows[i].subject_id.as_str()).collect();
            let sub_va: BTreeSet<&str> =
                va.iter().map(|&i| windows[i].subject_id.as_str()).collect();
            let sub_te: BTreeSet<&str> =
                te.iter().map(|&i| windows[i].subject_id.as_str()).collect();

            if sub_tr.intersection(&sub_va).next().is_some()
                || sub_tr.intersection(&sub_te).next().is_some()
                || sub_va.intersection(&sub_te).next().is_some()
            {
                return Err(SplitError::IntegrityViolation {
                    fold: fold.fold_index,
                    reason: "SUBJECT LEAKAGE across train/val/test!".into(),
                });
            }
        }

        // 3. Zero exact or normalized waveform leakage between train and test
        if config.duplicate_policy != DuplicatePolicy::ReportOnly {
            let tr_hashes: BTreeSet<&str> = tr
                .iter()
                .map(|&i| windows[i].blake3_hash.as_str())
                .collect();
            let tr_fps: BTreeSet<u64> = tr
                .iter()
                .map(|&i| windows[i].norm_fingerprint)
                .collect();
            for &i in &te {
                if tr_hashes.contains(windows[i].blake3_hash.as_str())
                    || tr_fps.contains(&windows[i].norm_fingerprint)
                {
                    return Err(SplitError::IntegrityViolation {
                        fold: fold.fold_index,
                        reason: format!(
                            "WAVEFORM LEAKAGE: test window {} matches a training waveform!",
                            i
                        ),
                    });
                }
            }
        }

        // 4. Temporal guard gap verification for WithinSubjectBlocked
        if config.mode == SplitMode::WithinSubjectBlocked && config.ws_guard_gap_windows > 0 {
            let mut rec_positions: BTreeMap<(&str, &str, &str), Vec<(usize, u8)>> = BTreeMap::new();
            let mut all_rec: BTreeMap<(&str, &str, &str), Vec<usize>> = BTreeMap::new();
            for &i in eligible {
                let w = &windows[i];
                all_rec
                    .entry((&w.subject_id, &w.session_id, &w.recording_id))
                    .or_default()
                    .push(i);
            }
            for (k, mut idxs) in all_rec {
                idxs.sort_by_key(|&i| (windows[i].start_sample, i));
                for (pos, idx) in idxs.into_iter().enumerate() {
                    if tr.contains(&idx) {
                        rec_positions.entry(k).or_default().push((pos, 0));
                    } else if va.contains(&idx) {
                        rec_positions.entry(k).or_default().push((pos, 1));
                    } else if te.contains(&idx) {
                        rec_positions.entry(k).or_default().push((pos, 2));
                    }
                }
            }
            for (_k, entries) in rec_positions {
                for pair in entries.windows(2) {
                    let (p1, r1) = pair[0];
                    let (p2, r2) = pair[1];
                    if r1 != r2 && (p2 - p1) <= config.ws_guard_gap_windows {
                        return Err(SplitError::IntegrityViolation {
                            fold: fold.fold_index,
                            reason: format!(
                                "WS temporal guard gap violated: pos {} (role {}) and pos {} (role {}) separated by {} <= gap {}",
                                p1, r1, p2, r2, p2 - p1, config.ws_guard_gap_windows
                            ),
                        });
                    }
                }
            }
        }

        for &i in &te {
            if !all_test_covered.insert(i) {
                return Err(SplitError::IntegrityViolation {
                    fold: fold.fold_index,
                    reason: format!("window {} appears in multiple test folds", i),
                });
            }
        }
    }

    // 5. Complete coverage: union of all test folds equals ALL eligible windows!
    let eligible_set: BTreeSet<usize> = eligible.iter().copied().collect();
    if all_test_covered != eligible_set {
        return Err(SplitError::IntegrityViolation {
            fold: 0,
            reason: format!(
                "test folds cover {} windows, expected all {} eligible windows",
                all_test_covered.len(),
                eligible_set.len()
            ),
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arena_core::WindowQc;

    fn make_synthetic_windows(n_subs: usize, wins_per_sub: usize, n_classes: i32) -> Vec<WindowRecord> {
        let mut out = Vec::new();
        let mut idx = 0usize;
        for s in 0..n_subs {
            for w in 0..wins_per_sub {
                let hash = blake3::hash(format!("win-{}-{}", s, w).as_bytes())
                    .to_hex()
                    .to_string();
                let fp = ((s as u64 + 1) << 32) | (w as u64);
                out.push(WindowRecord {
                    index: idx,
                    subject_id: format!("S{:03}", s),
                    raw_source_group: format!("S{:03}_run1", s),
                    session_id: "ses1".into(),
                    recording_id: format!("rec_{}", s),
                    start_sample: (w as u64) * 200,
                    label_int: Some(((s + w) as i32) % n_classes),
                    label_float: None,
                    blake3_hash: hash,
                    norm_fingerprint: fp,
                    qc: WindowQc::default(),
                    quarantined: false,
                });
                idx += 1;
            }
        }
        out
    }

    #[test]
    fn test_stratified_5fold_cs_covers_all_folds_zero_leakage() {
        let wins = make_synthetic_windows(15, 20, 3);
        let cfg = SplitConfig::default();
        let manifest = generate_splits("synth", &wins, &cfg).unwrap();
        assert_eq!(manifest.folds.len(), 5);
        assert!(manifest.integrity_verified);

        let mut total_test = 0;
        for f in &manifest.folds {
            total_test += f.test_indices.len();
            assert_eq!(f.test_subjects.len(), 3);
            assert_eq!(f.val_subjects.len(), 3);
            assert_eq!(f.train_subjects.len(), 9);
        }
        assert_eq!(total_test, wins.len());
    }

    #[test]
    fn test_duplicate_gate_blocks_cross_subject_tuev_leakage() {
        let mut wins = make_synthetic_windows(10, 10, 2);
        // Case A: Inject TUEV v2.0.1-style cross-subject CONTRADICTORY-label duplicate (wins[0] label=0, wins[70] label=1!)
        wins[70].blake3_hash = wins[0].blake3_hash.clone();
        wins[70].norm_fingerprint = wins[0].norm_fingerprint;

        let err = generate_splits("tuev_leak", &wins, &SplitConfig::default()).unwrap_err();
        assert!(matches!(
            err,
            SplitError::DuplicateGateBlocked {
                cross_subject: 1,
                label_conflicts: 1,
                ..
            }
        ));

        // Under DropDuplicates, BOTH contradictory-label windows (0 and 70) are purged!
        let mut cfg_drop = SplitConfig::default();
        cfg_drop.duplicate_policy = DuplicatePolicy::DropDuplicates;
        let m = generate_splits("tuev_clean", &wins, &cfg_drop).unwrap();
        assert_eq!(m.n_eligible_windows, wins.len() - 2);
        assert_eq!(m.duplicate_gate.dropped_indices, vec![0, 70]);
        assert!(m.integrity_verified);
        assert!(!m.certificate_blake3.is_empty());

        // Case B: Whole-recording cross-subject duplicate (like capslpdb rbd10==rbd11 / stroke sub-04==sub-05!)
        let mut wins2 = make_synthetic_windows(10, 10, 2);
        for w in 0..10 {
            wins2[50 + w].blake3_hash = wins2[40 + w].blake3_hash.clone();
            wins2[50 + w].norm_fingerprint = wins2[40 + w].norm_fingerprint;
            wins2[50 + w].label_int = wins2[40 + w].label_int;
        }
        let (_, rep) = crate::dedup::run_duplicate_gate(&wins2, DuplicatePolicy::ReportOnly).unwrap();
        assert_eq!(rep.identical_recordings.len(), 1);
        assert!((rep.identical_recordings[0].overlap_fraction - 1.0).abs() < 1e-9);
        assert!(!rep.passed);
    }

    #[test]
    fn test_zero_class_fold_guard_and_alphabetical_cohort_stratification() {
        // Reproduces `other_migrainedb` P0-4 bug: alphabetical cohort prefixes Control_00..09 (y=0)
        // vs Migraine_00..09 (y=1). Alphabetical contiguous split gives Fold 4 100% Migraine (0 Controls)!
        let mut wins = Vec::new();
        let mut idx = 0usize;
        for (cohort, cls) in [("Control", 0i32), ("Migraine", 1i32)] {
            for s in 0..10usize {
                for w in 0..6usize {
                    let hash = blake3::hash(format!("{}-{}-{}", cohort, s, w).as_bytes())
                        .to_hex()
                        .to_string();
                    wins.push(WindowRecord {
                        index: idx,
                        subject_id: format!("{}_{:02}", cohort, s),
                        raw_source_group: format!("{}_{:02}", cohort, s),
                        session_id: "ses1".into(),
                        recording_id: format!("{}_{:02}", cohort, s),
                        start_sample: (w as u64) * 400,
                        label_int: Some(cls),
                        label_float: None,
                        blake3_hash: hash,
                        norm_fingerprint: ((cls as u64 + 1) << 40) | ((s as u64) << 16) | (w as u64),
                        qc: WindowQc::default(),
                        quarantined: false,
                    });
                    idx += 1;
                }
            }
        }

        // Our stratified CS engine MUST place BOTH Control and Migraine subjects in EVERY fold!
        let mut cfg = SplitConfig::default();
        cfg.expected_classes = Some(vec![0, 1]);
        let m = generate_splits("migraine_cohort", &wins, &cfg).unwrap();
        assert_eq!(m.folds.len(), 5);
        assert!(m.integrity_verified);

        // And verify_split_integrity MUST hard-fail if a corrupted fold has 0 Controls in test!
        let mut bad_folds = m.folds.clone();
        bad_folds[4]
            .test_indices
            .retain(|&i| wins[i].label_int == Some(1));
        let eligible: Vec<usize> = (0..wins.len()).collect();
        let err = verify_split_integrity(&wins, &eligible, &bad_folds, &cfg).unwrap_err();
        assert!(matches!(
            err,
            SplitError::MissingClassInSplit { fold: 4, .. }
        ));

        // And expected_classes MUST catch phantom missing class (HGD 0-epoch tongue class 2)!
        let mut cfg_phantom = SplitConfig::default();
        cfg_phantom.expected_classes = Some(vec![0, 1, 2]);
        let err_ph = generate_splits("hgd_phantom", &wins, &cfg_phantom).unwrap_err();
        assert!(matches!(err_ph, SplitError::EmptyClassInSchema { .. }));
    }

    #[test]
    fn test_loso_and_ws_blocked_guard_gap() {
        let wins = make_synthetic_windows(5, 30, 2);
        let loso_cfg = SplitConfig {
            mode: SplitMode::Loso,
            ..Default::default()
        };
        let loso = generate_splits("synth_loso", &wins, &loso_cfg).unwrap();
        assert_eq!(loso.folds.len(), 5);
        assert!(loso.integrity_verified);

        let ws_cfg = SplitConfig {
            mode: SplitMode::WithinSubjectBlocked,
            k_folds: 5,
            ws_guard_gap_windows: 2,
            ..Default::default()
        };
        let ws = generate_splits("synth_ws", &wins, &ws_cfg).unwrap();
        assert_eq!(ws.folds.len(), 5);
        assert!(ws.integrity_verified);
    }
}
