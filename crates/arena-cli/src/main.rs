use arena_core::{
    atomic_write_bytes, audit_signal_units, audit_subject_rms_spread, convert_to_uv_checked,
    detect_sliding_window_overlap, diagnose_mne_off_by_one, exact_window_samples,
    resolve_channels, select_channel_system, summarize_qc, ChannelPolicy, ChannelSystem,
    DatasetQcSummary, OffByOneDiagnosis, PhysicalUnit, ProvenanceMetadata, SlidingOverlapReport,
    SubjectRmsSpreadReport, TaskType, UnitAuditReport, UnitBounds, UnitPolicy,
};
use arena_datasets::{
    catalog as dataset_catalog, find_dataset, ingest_dataset, IngestConfig, ProtocolTier,
};
use arena_dsp::{preprocess_recording, DspConfig, LineNoisePolicy};
use arena_io::{
    read_edf_file, read_feature_matrix_f32, read_labels_1d, EegBinStore, EegBinWriter,
    NewWindowMeta,
};
use arena_probe::{
    evaluate_classification_folds, evaluate_regression_folds, fit_logistic_lbfgs, ClassWeight,
    LogisticConfig, ProbeConfig, StandardScaler, ValSelectionMetric,
};
use arena_splits::{
    generate_splits, normalize_and_validate_subjects, run_duplicate_gate, DuplicateGateReport,
    DuplicatePolicy, FoldSplit, SplitConfig, SplitManifest, SplitMode, SplitRng, SubjectRule,
    SubjectValidationSpec,
};
use clap::{Parser, Subcommand};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "eeg-arena",
    version,
    about = "Leak-proof, high-throughput Rust EEG benchmark engine (audit, preprocess, split, probe, bench)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Display the catalog of all 25 supported EEG-Arena datasets (68 tasks), sources, units & bug fixes
    Catalog {
        /// Output complete catalog as machine-readable JSON
        #[arg(long)]
        json: bool,
        /// Optional dataset ID to inspect in full detail (including all tasks and upstream bugs fixed)
        #[arg(long)]
        dataset: Option<String>,
    },

    /// Ingest raw files for any of the 25 supported EEG-Arena datasets into a verified .eegbin store
    Ingest {
        /// Dataset ID (e.g. `bcic_iv_2a`, `bcic_iv_2b`, `physionet_erpbci`, `tuh_eeg_events`)
        #[arg(long)]
        dataset: String,
        /// Directory containing raw dataset files (read-only)
        #[arg(long)]
        raw_dir: PathBuf,
        /// Output directory for `<dataset>__<task>.eegbin`, `.meta.json`, and `.ingest_report.json`
        #[arg(long)]
        out: PathBuf,
        /// Specific task name to extract (defaults to dataset's primary task)
        #[arg(long)]
        task: Option<String>,
        /// Optional maximum number of subjects to ingest (implies partial mode for smoke/stream tests)
        #[arg(long)]
        max_subjects: Option<usize>,
        /// Target sampling rate in Hz (default: 200.0)
        #[arg(long, default_value_t = 200.0)]
        sfreq: f64,
        /// Bandpass highpass cutoff in Hz (0 to disable)
        #[arg(long, default_value_t = 0.5)]
        low_cut: f64,
        /// Bandpass lowpass cutoff in Hz (0 to disable)
        #[arg(long, default_value_t = 45.0)]
        high_cut: f64,
        /// Channel montage selector: `all`, `19`, `10-20`, `10-10`, `10-5`
        #[arg(long, default_value = "all")]
        channel_system: String,
        /// Enforce strict benchmark completeness (full subject count & non-empty classes)
        #[arg(long, default_value_t = false)]
        strict: bool,
        /// Allow partial subject subsets (e.g. single-subject stream verification)
        #[arg(long, default_value_t = false)]
        allow_partial: bool,
        /// Unit policy: `strict` or `quarantine`
        #[arg(long, default_value = "strict")]
        unit_policy: String,
    },

    /// Forensic audit of an .eegbin store (checksum, unit scale, off-by-one framing, channels, QC, duplicates)
    Audit {
        /// Path to `.meta.json` manifest
        meta: PathBuf,
        /// Optional path to write full JSON audit report atomically
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Skip full Blake3 binary file checksum verification
        #[arg(long)]
        skip_checksum: bool,
    },

    /// Preprocess EDF/EDF+/BDF recording(s) into a clean .eegbin + .meta.json store
    Preprocess {
        /// Input EDF/BDF file or directory containing .edf/.bdf files
        #[arg(long)]
        input: PathBuf,
        /// Output stem path (writes `<stem>.eegbin` and `<stem>.meta.json`)
        #[arg(long)]
        out_stem: PathBuf,
        /// Dataset name recorded in manifest
        #[arg(long, default_value = "custom_dataset")]
        dataset: String,
        /// Task name recorded in manifest
        #[arg(long, default_value = "default_task")]
        task: String,
        /// Target sampling rate in Hz (anti-aliased Kaiser-sinc resampling)
        #[arg(long, default_value_t = 200.0)]
        sfreq: f64,
        /// Exact window duration in seconds (`T = round(sfreq * window_sec)`)
        #[arg(long, default_value_t = 4.0)]
        window_sec: f64,
        /// Window stride in seconds (defaults to non-overlapping `window_sec`)
        #[arg(long)]
        step_sec: Option<f64>,
        /// Bandpass highpass cutoff in Hz
        #[arg(long, default_value_t = 0.5)]
        low_cut: f64,
        /// Bandpass lowpass cutoff in Hz
        #[arg(long, default_value_t = 45.0)]
        high_cut: f64,
        /// Line-noise notch policy: `auto`, `50`, `60`, or `off`
        #[arg(long, default_value = "auto")]
        notch: String,
        /// Channel montage selector: `all`, `19`, `10-20`, `10-10`, `10-5`
        #[arg(long, default_value = "all")]
        channel_system: String,
        /// Optional subject normalization preset (`bcic_iv_2a`, `tuh`, `sleepedfx`, `chbmit`, `seed`, `eegmmidb`, `bids`, `hgd`)
        #[arg(long)]
        subject_preset: Option<String>,
        /// Optional subject extraction regex with capture group 1
        #[arg(long)]
        subject_regex: Option<String>,
        /// Unit policy: `strict` or `quarantine`
        #[arg(long, default_value = "strict")]
        unit_policy: String,
        /// Apply common average reference (CAR)
        #[arg(long)]
        car: bool,
    },

    /// Generate and verify leak-proof CS / LOSO / blocked-WS splits with built-in duplicate gate
    Split {
        /// Input `.meta.json` manifest
        #[arg(long)]
        meta: PathBuf,
        /// Output split manifest JSON path
        #[arg(long)]
        out: PathBuf,
        /// Split mode: `cs`, `loso`, or `ws`
        #[arg(long, default_value = "cs")]
        mode: String,
        /// Number of folds for `cs` or `ws` (evaluates ALL folds!)
        #[arg(long, default_value_t = 5)]
        k_folds: usize,
        /// Blake3 deterministic PRNG seed
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Optional subject normalization preset
        #[arg(long)]
        subject_preset: Option<String>,
        /// Optional subject normalization regex (capture group 1)
        #[arg(long)]
        subject_regex: Option<String>,
        /// Optional exact expected unique subject count (hard-fails if mismatched!)
        #[arg(long)]
        expected_subjects: Option<usize>,
        /// Temporal guard gap in windows between blocks for `ws` mode
        #[arg(long, default_value_t = 2)]
        guard_gap: usize,
        /// Duplicate gate policy: `fail-cross-subject`, `strict`, `drop`, or `report-only`
        #[arg(long, default_value = "fail-cross-subject")]
        dedup_policy: String,
    },

    /// Run multi-threaded Rust linear probe (L-BFGS LogisticRegression or Ridge) on [N, D] features
    Probe {
        /// Path to feature matrix (`.npy` or raw `.f32`)
        #[arg(long)]
        features: PathBuf,
        /// Path to 1D labels (`.npy` or newline-separated text)
        #[arg(long)]
        labels: PathBuf,
        /// Optional pre-generated leak-proof split manifest (`splits.json`)
        #[arg(long)]
        splits: Option<PathBuf>,
        /// Feature dimension `D` (required only for raw `.f32` files)
        #[arg(long)]
        dim: Option<usize>,
        /// Task type: `binary`, `multiclass`, or `regression`
        #[arg(long, default_value = "multiclass")]
        task: String,
        /// Comma-separated L2 `C` grid for LogisticRegression
        #[arg(long, default_value = "0.01,0.1,1.0,10.0")]
        c_grid: String,
        /// Comma-separated L2 `alpha` grid for Ridge regression
        #[arg(long, default_value = "0.01,0.1,1.0,10.0,100.0,1000.0")]
        alpha_grid: String,
        /// Class weight for classification: `balanced` or `none`
        #[arg(long, default_value = "balanced")]
        class_weight: String,
        /// Inner-val hyperparameter selection metric: `balanced_accuracy`, `auroc`, `f1_macro`, `r2`, `neg_rmse`
        #[arg(long, default_value = "balanced_accuracy")]
        val_metric: String,
        /// Max L-BFGS iterations
        #[arg(long, default_value_t = 500)]
        max_iter: usize,
        /// L-BFGS gradient infinity-norm tolerance
        #[arg(long, default_value_t = 1e-4)]
        tol: f64,
        /// Fallback K-fold count if `--splits` is omitted
        #[arg(long, default_value_t = 5)]
        k_folds: usize,
        /// Fallback deterministic seed if `--splits` is omitted
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Number of Rayon worker threads (default: all physical/logical cores)
        #[arg(long)]
        threads: Option<usize>,
        /// Optional atomic JSON output path
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Optional atomic CSV output path
        #[arg(long)]
        csv_out: Option<PathBuf>,
    },

    /// Run built-in solver & throughput benchmarks (default: N=20,000 x D=4,096 x K=5 multinomial L-BFGS)
    Bench {
        /// Number of samples `N`
        #[arg(long, default_value_t = 20_000)]
        n: usize,
        /// Feature dimension `D`
        #[arg(long, default_value_t = 4_096)]
        dim: usize,
        /// Number of classes `K`
        #[arg(long, default_value_t = 5)]
        classes: usize,
        /// L2 inverse regularization `C`
        #[arg(long, default_value_t = 1.0)]
        c: f64,
        /// Worker threads
        #[arg(long)]
        threads: Option<usize>,
    },
}

#[derive(Serialize)]
struct AuditReport {
    meta_path: String,
    dataset_name: String,
    task_name: String,
    shape: [usize; 3],
    sfreq: f64,
    checksum_verified: Option<bool>,
    unit_audit: UnitAuditReport,
    subject_rms_spread: SubjectRmsSpreadReport,
    off_by_one: Option<OffByOneDiagnosis>,
    sliding_overlap: SlidingOverlapReport,
    unmapped_channels: Vec<String>,
    duplicate_channels: Vec<String>,
    qc_summary: DatasetQcSummary,
    duplicate_gate: DuplicateGateReport,
    overall_pass: bool,
}

fn configure_threads(threads: Option<usize>) {
    if let Some(t) = threads {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(t.max(1))
            .build_global();
    }
}

fn parse_csv_f64(s: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    for tok in s.split(',') {
        let t = tok.trim();
        if !t.is_empty() {
            let v = t
                .parse::<f64>()
                .map_err(|_| format!("invalid float in list: '{}'", t))?;
            out.push(v);
        }
    }
    if out.is_empty() {
        return Err("empty numeric list".into());
    }
    Ok(out)
}

fn build_fallback_stratified_folds(y: &[usize], k_folds: usize, seed: u64) -> Vec<FoldSplit> {
    let mut by_class: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, &c) in y.iter().enumerate() {
        by_class.entry(c).or_default().push(i);
    }
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); k_folds];
    for (cls, mut idxs) in by_class {
        let mut rng = SplitRng::from_seed("fallback-probe-strat", seed, &cls.to_string());
        rng.shuffle(&mut idxs);
        for (pos, idx) in idxs.into_iter().enumerate() {
            buckets[pos % k_folds].push(idx);
        }
    }
    let mut folds = Vec::with_capacity(k_folds);
    for test_f in 0..k_folds {
        let val_f = (test_f + 1) % k_folds;
        let mut train_indices = Vec::new();
        for f in 0..k_folds {
            if f != test_f && f != val_f {
                train_indices.extend(buckets[f].iter().copied());
            }
        }
        let mut val_indices = buckets[val_f].clone();
        let mut test_indices = buckets[test_f].clone();
        train_indices.sort_unstable();
        val_indices.sort_unstable();
        test_indices.sort_unstable();
        folds.push(FoldSplit {
            fold_index: test_f,
            label: format!("strat_fold_{}", test_f),
            train_indices,
            val_indices,
            test_indices,
            train_subjects: Vec::new(),
            val_subjects: Vec::new(),
            test_subjects: Vec::new(),
        });
    }
    folds
}

fn build_fallback_reg_folds(n: usize, k_folds: usize, seed: u64) -> Vec<FoldSplit> {
    let mut idxs: Vec<usize> = (0..n).collect();
    let mut rng = SplitRng::from_seed("fallback-probe-reg", seed, "reg");
    rng.shuffle(&mut idxs);
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); k_folds];
    for (pos, idx) in idxs.into_iter().enumerate() {
        buckets[pos % k_folds].push(idx);
    }
    let mut folds = Vec::with_capacity(k_folds);
    for test_f in 0..k_folds {
        let val_f = (test_f + 1) % k_folds;
        let mut train_indices = Vec::new();
        for f in 0..k_folds {
            if f != test_f && f != val_f {
                train_indices.extend(buckets[f].iter().copied());
            }
        }
        let mut val_indices = buckets[val_f].clone();
        let mut test_indices = buckets[test_f].clone();
        train_indices.sort_unstable();
        val_indices.sort_unstable();
        test_indices.sort_unstable();
        folds.push(FoldSplit {
            fold_index: test_f,
            label: format!("reg_fold_{}", test_f),
            train_indices,
            val_indices,
            test_indices,
            train_subjects: Vec::new(),
            val_subjects: Vec::new(),
            test_subjects: Vec::new(),
        });
    }
    folds
}

fn collect_edf_paths(input: &Path) -> Result<Vec<PathBuf>, String> {
    if input.is_file() {
        return Ok(vec![input.to_path_buf()]);
    }
    if input.is_dir() {
        let mut paths = Vec::new();
        for entry in std::fs::read_dir(input).map_err(|e| e.to_string())? {
            let p = entry.map_err(|e| e.to_string())?.path();
            if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                if ext.eq_ignore_ascii_case("edf") || ext.eq_ignore_ascii_case("bdf") {
                    paths.push(p);
                }
            }
        }
        paths.sort();
        if paths.is_empty() {
            return Err(format!("no .edf/.bdf files found in '{}'", input.display()));
        }
        return Ok(paths);
    }
    Err(format!("input path '{}' not found", input.display()))
}

fn main() {
    if let Err(err) = run() {
        eprintln!("ERROR: {}", err);
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Catalog { json, dataset } => {
            if let Some(ds_id) = dataset {
                let spec = find_dataset(&ds_id)
                    .ok_or_else(|| format!("unknown dataset '{}' (run `eeg-arena catalog`)", ds_id))?;
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&spec).map_err(|e| e.to_string())?
                    );
                } else {
                    println!("=== {} ({}) ===", spec.id, spec.display_name);
                    println!(
                        "Tier: {:?} | Paradigm: {} | Format: {:?}",
                        spec.tier, spec.paradigm, spec.format_family
                    );
                    println!(
                        "Source: {} | License/Auth: {}",
                        spec.official_url, spec.license_and_auth
                    );
                    println!(
                        "Unit: {} | Line Freq: {:.0} Hz | Ref: {:?} | Per-Trial Filter: {} | Native Fs: {:.0} Hz",
                        spec.declared_unit.symbol(),
                        spec.line_freq.hz(),
                        spec.reference_policy,
                        spec.per_trial_filtering,
                        spec.native_sfreq_hz
                    );
                    println!(
                        "Expected: {} subjects, {} EEG channels | Subject Rule: {}",
                        spec.expected_subjects, spec.expected_channels, spec.subject_id_strategy
                    );
                    println!("Upstream Bugs Fixed:");
                    for bug in &spec.upstream_bugs_fixed {
                        println!("  - {}", bug);
                    }
                    println!("Tasks ({}):", spec.tasks.len());
                    for t in &spec.tasks {
                        println!(
                            "  - {} ({:?}, {} classes, [{:.2}, {:.2})s, {:?})",
                            t.name, t.task_type, t.num_classes, t.tmin_sec, t.tmax_sec, t.strategy
                        );
                        if let Some(ref w) = t.cs_warning {
                            println!("      WARNING: {}", w);
                        }
                    }
                }
            } else {
                let all = dataset_catalog();
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&all).map_err(|e| e.to_string())?
                    );
                } else {
                    let n_tasks: usize = all.iter().map(|d| d.tasks.len()).sum();
                    println!(
                        "eeg-arena-rs Dataset Catalog — {} datasets ({} tasks)",
                        all.len(),
                        n_tasks
                    );
                    println!(
                        "{:<26} {:<9} {:<16} {:<6} {:<5} {:>4} {:>5} {:>5}  {}",
                        "DATASET", "TIER", "FORMAT", "UNIT", "MAINS", "CH", "SUBJ", "TASKS", "SOURCE"
                    );
                    println!("{}", "-".repeat(120));
                    for d in &all {
                        let tier = match d.tier {
                            ProtocolTier::ProtocolI => "Proto-I",
                            ProtocolTier::Extended => "Extended",
                        };
                        println!(
                            "{:<26} {:<9} {:<16} {:<6} {:<5} {:>4} {:>5} {:>5}  {}",
                            d.id,
                            tier,
                            format!("{:?}", d.format_family),
                            d.declared_unit.symbol(),
                            format!("{:.0}Hz", d.line_freq.hz()),
                            d.expected_channels,
                            d.expected_subjects,
                            d.tasks.len(),
                            d.official_url
                        );
                    }
                    println!("\nRun `eeg-arena catalog --dataset <id>` for task schemas & upstream bug fixes.");
                }
            }
        }

        Commands::Ingest {
            dataset,
            raw_dir,
            out,
            task,
            max_subjects,
            sfreq,
            low_cut,
            high_cut,
            channel_system,
            strict,
            allow_partial,
            unit_policy,
        } => {
            let ch_sys = match channel_system.to_ascii_lowercase().as_str() {
                "all" => ChannelSystem::All,
                "19" => ChannelSystem::Canonical19,
                "10-20" | "1020" => ChannelSystem::Standard1020,
                "10-10" | "1010" => ChannelSystem::Standard1010,
                "10-5" | "1005" => ChannelSystem::Standard1005,
                other => return Err(format!("invalid --channel-system '{}'", other)),
            };
            let upolicy = match unit_policy.to_ascii_lowercase().as_str() {
                "strict" => UnitPolicy::StrictFail,
                "quarantine" => UnitPolicy::Quarantine,
                other => return Err(format!("invalid --unit-policy '{}'", other)),
            };
            // Default to strict unless --allow-partial or --max-subjects was explicitly requested
            let effective_strict = strict || (!allow_partial && max_subjects.is_none());
            let effective_partial = allow_partial || max_subjects.is_some();
            let cfg = IngestConfig {
                target_sfreq: sfreq,
                low_cut_hz: if low_cut > 0.0 { Some(low_cut) } else { None },
                high_cut_hz: if high_cut > 0.0 { Some(high_cut) } else { None },
                channel_system: ch_sys,
                max_subjects,
                strict: effective_strict && !effective_partial,
                allow_partial: effective_partial,
                unit_policy: upolicy,
            };

            let t0 = Instant::now();
            let (manifest, report) =
                ingest_dataset(&dataset, &raw_dir, &out, task.as_deref(), &cfg)
                    .map_err(|e| e.to_string())?;
            println!(
                "=== eeg-arena ingest: {} ({}) ===",
                report.dataset_id, report.task_name
            );
            println!(
                "Files: {} | Segments: {} | Subjects: {}/{} | Shape: [N={}, C={}, T={}] @ {:.1} Hz",
                report.n_files_processed,
                report.n_segments_processed,
                report.n_subjects,
                report.expected_subjects,
                manifest.n_windows,
                manifest.n_channels,
                manifest.n_times,
                manifest.sfreq
            );
            println!(
                "Extracted: {} | Kept: {} | Dedup Dropped: {} | Label Conflicts: {} | Flat Ch Dropped: {:?}",
                report.n_epochs_extracted,
                report.n_epochs_kept,
                report.n_duplicates_dropped,
                report.n_label_conflicts_dropped,
                report.dropped_flat_channels
            );
            println!("Class Counts:    {:?}", report.class_counts);
            println!("Unit Audit:      {}", report.unit_audit.message);
            println!("Subject Spread:  {}", report.subject_rms_spread.message);
            for w in &report.warnings {
                println!("Warning:         {}", w);
            }
            println!(
                "Committed:       {} (Blake3={}..., {:.2}s) | STATUS: {}",
                report.out_meta_path,
                &manifest.data_blake3[..16],
                t0.elapsed().as_secs_f64(),
                if report.overall_pass { "PASS" } else { "FAIL" }
            );
        }

        Commands::Audit {
            meta,
            json_out,
            skip_checksum,
        } => {
            let store = EegBinStore::open(&meta).map_err(|e| e.to_string())?;
            let m = &store.manifest;
            let checksum_verified = if skip_checksum {
                None
            } else {
                store.verify_checksum().map_err(|e| e.to_string())?;
                Some(true)
            };

            let data = store.as_f32_slice();
            let unit_audit = audit_signal_units(
                data,
                m.n_windows,
                m.n_channels,
                m.n_times,
                m.physical_unit,
                &UnitBounds::default(),
            )
            .map_err(|e| e.to_string())?;

            let subject_ids: Vec<String> = m.windows.iter().map(|w| w.subject_id.clone()).collect();
            let recording_ids: Vec<String> =
                m.windows.iter().map(|w| w.recording_id.clone()).collect();
            let subject_rms_spread = audit_subject_rms_spread(
                data,
                &subject_ids,
                m.n_channels,
                m.n_times,
                m.physical_unit,
                &UnitBounds::default(),
                100.0,
            )
            .map_err(|e| e.to_string())?;

            let off_by_one =
                diagnose_mne_off_by_one(Some(data), m.n_windows, m.n_channels, m.n_times, m.sfreq);
            let sliding_overlap =
                detect_sliding_window_overlap(data, &recording_ids, m.n_channels, m.n_times);

            let ch_rep = resolve_channels(&m.ch_names, None, ChannelPolicy::WarnUnmapped)
                .map_err(|e| e.to_string())?;
            let unmapped_channels: Vec<String> = ch_rep
                .unmapped_channels
                .iter()
                .map(|(_, s)| s.clone())
                .collect();
            let duplicate_channels: Vec<String> = ch_rep
                .duplicate_canonical
                .iter()
                .map(|(s, _)| s.clone())
                .collect();

            let qcs: Vec<_> = m.windows.iter().map(|w| w.qc).collect();
            let qc_summary = summarize_qc(&qcs);

            let (_, dup_report) =
                run_duplicate_gate(&m.windows, DuplicatePolicy::ReportOnly).map_err(|e| e.to_string())?;

            let overall_pass = unit_audit.passed
                && subject_rms_spread.passed
                && off_by_one.is_none()
                && unmapped_channels.is_empty()
                && duplicate_channels.is_empty()
                && dup_report.passed;

            println!("=== eeg-arena audit: {} ({}) ===", m.dataset_name, m.task_name);
            println!(
                "Shape: [N={}, C={}, T={}] @ {:.1} Hz ({:.2}s) | Unit: {}",
                m.n_windows,
                m.n_channels,
                m.n_times,
                m.sfreq,
                m.window_sec,
                m.physical_unit.symbol()
            );
            println!(
                "Blake3 Checksum: {}",
                match checksum_verified {
                    Some(true) => "VERIFIED",
                    _ => "SKIPPED",
                }
            );
            println!("Unit Audit:      {}", unit_audit.message);
            println!("Subject Spread:  {}", subject_rms_spread.message);
            println!(
                "Window Framing:  {}",
                match &off_by_one {
                    Some(d) => format!(
                        "FAIL — MNE off-by-one +1 detected (T={} vs exact {}, {:.1}% trailing zeros)",
                        d.observed_t,
                        d.expected_exact_t,
                        d.trailing_zero_fraction * 100.0
                    ),
                    None => "PASS (exact window framing)".to_string(),
                }
            );
            println!(
                "Sliding Overlap: {}",
                sliding_overlap
                    .warning
                    .as_deref()
                    .unwrap_or("PASS (no consecutive sliding-window sample overlap detected)")
            );
            println!(
                "Channels:        {} resolved, {} unmapped, {} duplicate",
                ch_rep.resolved_eeg.len(),
                unmapped_channels.len(),
                duplicate_channels.len()
            );
            println!(
                "Window QC: {}/{} clean | flatline={} | clip={} | nan={} | med_RMS={:.2} uV | 50Hz={:.2}x | 60Hz={:.2}x | 1/f={:.2}",
                qc_summary.n_clean_windows,
                qc_summary.n_windows,
                qc_summary.n_flatline_flagged,
                qc_summary.n_clipping_flagged,
                qc_summary.n_non_finite_flagged,
                qc_summary.median_rms_uv,
                qc_summary.median_line_50hz_ratio,
                qc_summary.median_line_60hz_ratio,
                qc_summary.median_aperiodic_slope
            );
            println!(
                "Duplicate Gate:  {} | exact_clusters={} | norm_only={} | cross_subject={} | label_conflicts={} | identical_recordings={}",
                if dup_report.passed { "PASS" } else { "FAIL" },
                dup_report.n_exact_clusters,
                dup_report.n_norm_only_clusters,
                dup_report.n_cross_subject_clusters,
                dup_report.n_label_conflict_clusters,
                dup_report.identical_recordings.len()
            );
            println!(
                "OVERALL STATUS:  {}",
                if overall_pass { "PASS" } else { "FAIL" }
            );

            if let Some(out) = json_out {
                let rep = AuditReport {
                    meta_path: meta.display().to_string(),
                    dataset_name: m.dataset_name.clone(),
                    task_name: m.task_name.clone(),
                    shape: [m.n_windows, m.n_channels, m.n_times],
                    sfreq: m.sfreq,
                    checksum_verified,
                    unit_audit,
                    subject_rms_spread,
                    off_by_one,
                    sliding_overlap,
                    unmapped_channels,
                    duplicate_channels,
                    qc_summary,
                    duplicate_gate: dup_report,
                    overall_pass,
                };
                let json = serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?;
                atomic_write_bytes(&out, json.as_bytes()).map_err(|e| e.to_string())?;
                println!("Wrote atomic audit JSON: {}", out.display());
            }
        }

        Commands::Preprocess {
            input,
            out_stem,
            dataset,
            task,
            sfreq,
            window_sec,
            step_sec,
            low_cut,
            high_cut,
            notch,
            channel_system,
            subject_preset,
            subject_regex,
            unit_policy,
            car,
        } => {
            let paths = collect_edf_paths(&input)?;
            let n_times = exact_window_samples(sfreq, window_sec).map_err(|e| e.to_string())?;
            let step_samples = match step_sec {
                Some(s) => exact_window_samples(sfreq, s).map_err(|e| e.to_string())?,
                None => n_times,
            };

            let line_noise = match notch.to_ascii_lowercase().as_str() {
                "auto" => LineNoisePolicy::default(),
                "50" | "50hz" => LineNoisePolicy::Fixed {
                    freq_hz: 50.0,
                    include_harmonics: true,
                    q_factor: 30.0,
                },
                "60" | "60hz" => LineNoisePolicy::Fixed {
                    freq_hz: 60.0,
                    include_harmonics: true,
                    q_factor: 30.0,
                },
                "off" | "none" | "disabled" => LineNoisePolicy::Disabled,
                other => return Err(format!("invalid --notch value '{}'", other)),
            };

            let ch_sys = match channel_system.to_ascii_lowercase().as_str() {
                "all" => ChannelSystem::All,
                "19" => ChannelSystem::Canonical19,
                "10-20" | "1020" => ChannelSystem::Standard1020,
                "10-10" | "1010" => ChannelSystem::Standard1010,
                "10-5" | "1005" => ChannelSystem::Standard1005,
                other => return Err(format!("invalid --channel-system '{}'", other)),
            };

            let upolicy = match unit_policy.to_ascii_lowercase().as_str() {
                "strict" => UnitPolicy::StrictFail,
                "quarantine" => UnitPolicy::Quarantine,
                other => return Err(format!("invalid --unit-policy '{}'", other)),
            };

            let sub_rule = if let Some(preset) = subject_preset {
                SubjectRule::preset(&preset)
                    .ok_or_else(|| format!("unknown subject preset '{}'", preset))?
            } else if let Some(pat) = subject_regex {
                SubjectRule::Regex {
                    pattern: pat,
                    group: 1,
                }
            } else {
                SubjectRule::Identity
            };

            let dsp_cfg = DspConfig {
                filter_order: 4,
                low_cut_hz: if low_cut > 0.0 { Some(low_cut) } else { None },
                high_cut_hz: if high_cut > 0.0 { Some(high_cut) } else { None },
                line_noise,
                target_sfreq: Some(sfreq),
                common_average_ref: car,
            };

            let mut writer: Option<EegBinWriter> = None;
            let mut canonical_ch_names: Vec<String> = Vec::new();
            let mut total_windows = 0usize;

            for edf_path in &paths {
                let rec = read_edf_file(edf_path).map_err(|e| e.to_string())?;
                let raw_names = rec.data_channel_names();
                let ch_rep =
                    resolve_channels(&raw_names, None, ChannelPolicy::Strict).map_err(|e| e.to_string())?;
                let selected = select_channel_system(&ch_rep, &ch_sys);
                if selected.is_empty() {
                    return Err(format!(
                        "no channels matched channel_system '{}' in '{}'",
                        channel_system,
                        edf_path.display()
                    ));
                }

                let raw_idxs: Vec<usize> = selected.iter().map(|c| c.raw_index).collect();
                let ch_names: Vec<String> =
                    selected.iter().map(|c| c.canonical_name.clone()).collect();
                let coords6: Vec<[f32; 6]> = selected.iter().map(|c| c.coords6).collect();

                let (mut uv_data, c, t_raw, sfreq_in, src_unit) =
                    rec.extract_uniform_uv(&raw_idxs).map_err(|e| e.to_string())?;

                let unit_rep = convert_to_uv_checked(
                    &mut uv_data,
                    1,
                    c,
                    t_raw,
                    PhysicalUnit::Microvolts,
                    &UnitBounds::default(),
                    upolicy,
                )
                .map_err(|e| e.to_string())?;

                let proc =
                    preprocess_recording(&uv_data, c, t_raw, sfreq_in, &dsp_cfg).map_err(|e| e.to_string())?;

                if writer.is_none() {
                    canonical_ch_names = ch_names.clone();
                    let prov = ProvenanceMetadata {
                        generator: format!("eeg-arena-rs v{}", env!("CARGO_PKG_VERSION")),
                        mode: "native_dsp".into(),
                        source_unit: src_unit,
                        unit_scale_applied: src_unit.to_uv_scale(),
                        bandpass_hz: Some((low_cut, high_cut)),
                        notch_applied_hz: proc.line_noise.applied_notches_hz.clone(),
                        detected_line_noise_hz: proc.line_noise.detected_hz,
                        off_by_one_stripped: false,
                        notes: vec![format!("channel_system={}", channel_system)],
                    };
                    writer = Some(
                        EegBinWriter::create(
                            &out_stem,
                            &dataset,
                            &task,
                            TaskType::Multiclass,
                            c,
                            n_times,
                            sfreq,
                            ch_names,
                            coords6,
                            Vec::new(),
                            PhysicalUnit::Microvolts,
                            prov,
                        )
                        .map_err(|e| e.to_string())?,
                    );
                } else if ch_names != canonical_ch_names {
                    return Err(format!(
                        "channel mismatch across recordings: '{}' has {:?}, expected {:?}",
                        edf_path.display(),
                        ch_names,
                        canonical_ch_names
                    ));
                }

                let stem = edf_path
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string();
                let subject_id = sub_rule.apply(&stem).map_err(|e| e.to_string())?;

                let w = writer.as_mut().unwrap();
                let mut start = 0usize;
                while start + n_times <= proc.n_times {
                    let mut win_buf = Vec::with_capacity(c * n_times);
                    for ch in 0..c {
                        let base = ch * proc.n_times + start;
                        win_buf.extend_from_slice(&proc.data[base..base + n_times]);
                    }
                    w.push_window(
                        &win_buf,
                        NewWindowMeta {
                            subject_id: subject_id.clone(),
                            raw_source_group: stem.clone(),
                            session_id: "ses_0".into(),
                            recording_id: stem.clone(),
                            start_sample: start as u64,
                            label_int: Some(0),
                            label_float: None,
                            quarantined: !unit_rep.passed,
                        },
                    )
                    .map_err(|e| e.to_string())?;
                    total_windows += 1;
                    start += step_samples;
                }
            }

            let manifest = writer.unwrap().finish().map_err(|e| e.to_string())?;
            println!(
                "Preprocessed {} recording(s) -> {} windows [C={}, T={} @ {:.1} Hz] | Blake3={}",
                paths.len(),
                total_windows,
                manifest.n_channels,
                manifest.n_times,
                manifest.sfreq,
                &manifest.data_blake3[..16]
            );
        }

        Commands::Split {
            meta,
            out,
            mode,
            k_folds,
            seed,
            subject_preset,
            subject_regex,
            expected_subjects,
            guard_gap,
            dedup_policy,
        } => {
            let store = EegBinStore::open(&meta).map_err(|e| e.to_string())?;
            let mut windows = store.manifest.windows.clone();

            // Optional subject re-normalization + expected subject count verification
            if subject_preset.is_some() || subject_regex.is_some() || expected_subjects.is_some() {
                let rule = if let Some(preset) = subject_preset {
                    SubjectRule::preset(&preset)
                        .ok_or_else(|| format!("unknown subject preset '{}'", preset))?
                } else if let Some(pat) = subject_regex {
                    SubjectRule::Regex {
                        pattern: pat,
                        group: 1,
                    }
                } else {
                    SubjectRule::Identity
                };
                let raw_ids: Vec<String> = windows
                    .iter()
                    .map(|w| {
                        if matches!(rule, SubjectRule::Identity) {
                            w.subject_id.clone()
                        } else {
                            w.raw_source_group.clone()
                        }
                    })
                    .collect();
                let spec = SubjectValidationSpec {
                    expected_subjects,
                    disallow_session_patterns: true,
                    ..Default::default()
                };
                let normalized =
                    normalize_and_validate_subjects(&raw_ids, &rule, &spec).map_err(|e| e.to_string())?;
                for (w, sub) in windows.iter_mut().zip(normalized.into_iter()) {
                    w.subject_id = sub;
                }
            }

            let split_mode = match mode.to_ascii_lowercase().as_str() {
                "cs" | "cross_subject" => SplitMode::CrossSubject,
                "loso" => SplitMode::Loso,
                "ws" | "within_subject" => SplitMode::WithinSubjectBlocked,
                other => return Err(format!("invalid --mode '{}' (expected cs|loso|ws)", other)),
            };

            let dup_pol = match dedup_policy.to_ascii_lowercase().as_str() {
                "strict" => DuplicatePolicy::StrictFail,
                "fail-cross-subject" | "fail_cross_subject" => DuplicatePolicy::FailOnCrossSubject,
                "drop" | "drop_duplicates" => DuplicatePolicy::DropDuplicates,
                "report-only" | "report_only" => DuplicatePolicy::ReportOnly,
                other => return Err(format!("invalid --dedup-policy '{}'", other)),
            };

            let cfg = SplitConfig {
                mode: split_mode,
                k_folds,
                seed,
                loso_val_ratio: 0.15,
                ws_guard_gap_windows: guard_gap,
                duplicate_policy: dup_pol,
                ..Default::default()
            };

            let manifest =
                generate_splits(&store.manifest.dataset_name, &windows, &cfg).map_err(|e| e.to_string())?;
            manifest.save_json_atomic(&out).map_err(|e| e.to_string())?;

            println!(
                "Generated leak-proof {:?} split manifest: {} folds | {} eligible windows | {} subjects | integrity_verified={}",
                split_mode,
                manifest.folds.len(),
                manifest.n_eligible_windows,
                manifest.n_unique_subjects,
                manifest.integrity_verified
            );
            println!("Saved atomically: {}", out.display());
        }

        Commands::Probe {
            features,
            labels,
            splits,
            dim,
            task,
            c_grid,
            alpha_grid,
            class_weight,
            val_metric,
            max_iter,
            tol,
            k_folds,
            seed,
            threads,
            json_out,
            csv_out,
        } => {
            configure_threads(threads);
            let mat = read_feature_matrix_f32(&features, dim).map_err(|e| e.to_string())?;
            let lbl = read_labels_1d(&labels).map_err(|e| e.to_string())?;
            if mat.rows != lbl.as_i64.len() {
                return Err(format!(
                    "feature rows {} != label count {}",
                    mat.rows,
                    lbl.as_i64.len()
                ));
            }

            let cw = match class_weight.to_ascii_lowercase().as_str() {
                "balanced" => ClassWeight::Balanced,
                "none" => ClassWeight::None,
                other => return Err(format!("invalid --class-weight '{}'", other)),
            };
            let vm = match val_metric.to_ascii_lowercase().as_str() {
                "balanced_accuracy" | "bacc" => ValSelectionMetric::BalancedAccuracy,
                "auroc" | "roc_auc" => ValSelectionMetric::Auroc,
                "f1_macro" => ValSelectionMetric::F1Macro,
                "r2" => ValSelectionMetric::R2,
                "neg_rmse" | "rmse" => ValSelectionMetric::NegRmse,
                other => return Err(format!("invalid --val-metric '{}'", other)),
            };

            let cfg = ProbeConfig {
                c_grid: parse_csv_f64(&c_grid)?,
                alpha_grid: parse_csv_f64(&alpha_grid)?,
                class_weight: cw,
                max_iter,
                tol,
                val_metric: vm,
                warm_start: true,
            };

            if task.eq_ignore_ascii_case("regression") {
                let folds = match splits {
                    Some(sp) => SplitManifest::load_json(&sp)
                        .map_err(|e| e.to_string())?
                        .folds,
                    None => build_fallback_reg_folds(mat.rows, k_folds, seed),
                };
                let summary = evaluate_regression_folds(
                    &mat.data,
                    &lbl.as_f64,
                    mat.rows,
                    mat.cols,
                    &folds,
                    &cfg,
                )
                .map_err(|e| e.to_string())?;

                println!(
                    "=== eeg-arena probe (Ridge, {} folds, N={}, D={}) ===",
                    summary.n_folds, mat.rows, mat.cols
                );
                println!(
                    "Pearson r: {:.4} ± {:.4} (95% CI [{:.4}, {:.4}])",
                    summary.pearson_r_ci95.mean,
                    summary.pearson_r_ci95.std,
                    summary.pearson_r_ci95.ci_low,
                    summary.pearson_r_ci95.ci_high
                );
                println!(
                    "R²:        {:.4} ± {:.4} (95% CI [{:.4}, {:.4}])",
                    summary.r2_ci95.mean,
                    summary.r2_ci95.std,
                    summary.r2_ci95.ci_low,
                    summary.r2_ci95.ci_high
                );
                println!(
                    "RMSE:      {:.4} ± {:.4} | Wall time: {:.1} ms",
                    summary.rmse_ci95.mean, summary.rmse_ci95.std, summary.total_wall_ms
                );

                if let Some(jo) = json_out {
                    let s = serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?;
                    atomic_write_bytes(&jo, s.as_bytes()).map_err(|e| e.to_string())?;
                }
                if let Some(co) = csv_out {
                    let mut csv = String::from("fold_index,fold_label,best_alpha,pearson_r,r2,rmse,mae,fit_ms\n");
                    for f in &summary.folds {
                        csv.push_str(&format!(
                            "{},{},{},{:.6},{:.6},{:.6},{:.6},{:.2}\n",
                            f.fold_index,
                            f.fold_label,
                            f.best_alpha,
                            f.test_metrics.pearson_r,
                            f.test_metrics.r2,
                            f.test_metrics.rmse,
                            f.test_metrics.mae,
                            f.fit_ms
                        ));
                    }
                    atomic_write_bytes(&co, csv.as_bytes()).map_err(|e| e.to_string())?;
                }
            } else {
                // Classification: map labels deterministically to 0..K
                let mut uniq: Vec<i64> = lbl.as_i64.clone();
                uniq.sort_unstable();
                uniq.dedup();
                let n_classes = uniq.len();
                let y: Vec<usize> = lbl
                    .as_i64
                    .iter()
                    .map(|v| uniq.binary_search(v).unwrap())
                    .collect();

                let folds = match splits {
                    Some(sp) => SplitManifest::load_json(&sp)
                        .map_err(|e| e.to_string())?
                        .folds,
                    None => build_fallback_stratified_folds(&y, k_folds, seed),
                };

                let summary = evaluate_classification_folds(
                    &mat.data,
                    &y,
                    mat.rows,
                    mat.cols,
                    n_classes,
                    &folds,
                    &cfg,
                )
                .map_err(|e| e.to_string())?;

                println!(
                    "=== eeg-arena probe (L-BFGS, {} folds, N={}, D={}, K={}) ===",
                    summary.n_folds, mat.rows, mat.cols, n_classes
                );
                for f in &summary.folds {
                    println!(
                        "  Fold {:>2} ({}): C={:<5} | BalAcc={:.4} | AUROC={:.4} | F1m={:.4} | Kappa={:.4} | {:.1} ms ({} iters)",
                        f.fold_index,
                        f.fold_label,
                        f.best_c,
                        f.test_metrics.balanced_accuracy,
                        f.test_metrics.auroc.unwrap_or(f64::NAN),
                        f.test_metrics.f1_macro,
                        f.test_metrics.cohen_kappa,
                        f.fit_ms,
                        f.total_lbfgs_iters
                    );
                }
                println!(
                    "MEAN BalAcc: {:.4} ± {:.4} (95% CI [{:.4}, {:.4}])",
                    summary.balanced_accuracy_ci95.mean,
                    summary.balanced_accuracy_ci95.std,
                    summary.balanced_accuracy_ci95.ci_low,
                    summary.balanced_accuracy_ci95.ci_high
                );
                if let Some(ref auc) = summary.auroc_ci95 {
                    println!(
                        "MEAN AUROC:  {:.4} ± {:.4} (95% CI [{:.4}, {:.4}])",
                        auc.mean, auc.std, auc.ci_low, auc.ci_high
                    );
                }
                println!(
                    "MEAN F1-mac: {:.4} ± {:.4} | Kappa: {:.4} ± {:.4} | Wall time: {:.1} ms",
                    summary.f1_macro_ci95.mean,
                    summary.f1_macro_ci95.std,
                    summary.cohen_kappa_ci95.mean,
                    summary.cohen_kappa_ci95.std,
                    summary.total_wall_ms
                );

                if let Some(jo) = json_out {
                    let s = serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?;
                    atomic_write_bytes(&jo, s.as_bytes()).map_err(|e| e.to_string())?;
                }
                if let Some(co) = csv_out {
                    let mut csv = String::from(
                        "fold_index,fold_label,best_c,balanced_accuracy,accuracy,auroc,f1_macro,f1_weighted,cohen_kappa,fit_ms,iters\n",
                    );
                    for f in &summary.folds {
                        csv.push_str(&format!(
                            "{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.2},{}\n",
                            f.fold_index,
                            f.fold_label,
                            f.best_c,
                            f.test_metrics.balanced_accuracy,
                            f.test_metrics.accuracy,
                            f.test_metrics.auroc.unwrap_or(f64::NAN),
                            f.test_metrics.f1_macro,
                            f.test_metrics.f1_weighted,
                            f.test_metrics.cohen_kappa,
                            f.fit_ms,
                            f.total_lbfgs_iters
                        ));
                    }
                    atomic_write_bytes(&co, csv.as_bytes()).map_err(|e| e.to_string())?;
                }
            }
        }

        Commands::Bench {
            n,
            dim,
            classes,
            c,
            threads,
        } => {
            configure_threads(threads);
            println!(
                "=== eeg-arena bench: N={}, D={}, K={}, C={}, threads={} ===",
                n,
                dim,
                classes,
                c,
                rayon::current_num_threads()
            );
            let t_gen = Instant::now();
            let mut x = vec![0.0f32; n * dim];
            let mut y = vec![0usize; n];
            let mut state: u64 = 0x517c_c1b7_2722_0a95;
            for i in 0..n {
                let cls = i % classes;
                y[i] = cls;
                let base = i * dim;
                for j in 0..dim {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = (((state >> 33) as f32) / (u32::MAX as f32) - 0.5) * 2.0;
                    let sig = if j < 64 && (j % classes == cls) {
                        0.45f32
                    } else {
                        0.0
                    };
                    x[base + j] = u + sig;
                }
            }
            println!(
                "Generated synthetic matrix ({:.1} MB) in {:.2}s",
                (x.len() * 4) as f64 / (1024.0 * 1024.0),
                t_gen.elapsed().as_secs_f64()
            );

            let train_idx: Vec<usize> = (0..n).collect();
            let t_sc = Instant::now();
            let scaler = StandardScaler::fit(&x, n, dim, &train_idx).map_err(|e| e.to_string())?;
            let x_std = scaler.transform_subset(&x, &train_idx);
            println!(
                "StandardScaler fit+transform: {:.3}s",
                t_sc.elapsed().as_secs_f64()
            );

            let cfg = LogisticConfig {
                c,
                class_weight: ClassWeight::Balanced,
                max_iter: 200,
                tol: 1e-4,
                history_m: 10,
            };
            let t_fit = Instant::now();
            let model = fit_logistic_lbfgs(&x_std, &y, classes, dim, &cfg, None)
                .map_err(|e| e.to_string())?;
            let fit_s = t_fit.elapsed().as_secs_f64();
            let preds = model.predict(&x_std, n);
            let acc = preds
                .iter()
                .zip(y.iter())
                .filter(|(a, b)| a == b)
                .count() as f64
                / (n as f64);
            println!(
                "L-BFGS converged={} in {} iters | wall={:.3}s ({:.1} ms/iter) | train_acc={:.4} | grad_inf={:.2e}",
                model.converged,
                model.n_iter,
                fit_s,
                fit_s * 1000.0 / (model.n_iter.max(1) as f64),
                acc,
                model.final_grad_inf
            );
        }
    }

    Ok(())
}
