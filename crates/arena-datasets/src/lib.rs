//! `arena-datasets`: Declarative registry and leak-proof pure-Rust raw ingestion recipes for
//! ALL 25 EEG-Arena datasets (22 Protocol-I + 3 Extended = 68 tasks), structurally preventing
//! every P0/P1 upstream data-corruption bug.

pub mod error;
pub mod recipes;
pub mod registry;

pub use error::DatasetError;
pub use recipes::{IngestConfig, IngestReport, RawEvent, RawSegment};
pub use registry::{
    catalog, find_dataset, DatasetSpec, EpochStrategy, FormatFamily, LineFreq, ProtocolTier,
    ReferencePolicy, TaskSpec,
};

use arena_core::EegBinManifest;
use std::path::Path;

/// End-to-end pure-Rust ingestion entry point for any of the 25 supported EEG-Arena datasets.
///
/// Pipeline stages:
/// 1. Dataset-specific pure-Rust raw decoder (EDF/EDF+/BDF, GDF+MAT, MAT5, BrainVision, CSV, NPY)
/// 2. Explicit physical unit canonicalization -> `uV`
/// 3. Schema-first channel mapping + optional always-flat channel quarantine
/// 4. Pre-filter CAR for reference-free BioSemi recordings (`other_migrainedb`)
/// 5. Per-segment / per-trial dataset-owned Nyquist-safe DSP (50 vs 60 Hz notch + Butterworth + Kaiser-sinc)
/// 6. Exact half-open `[tmin, tmax)` & non-overlapping framing (`duration >= window - 1e-6`)
/// 7. BLAKE3 exact + normalized fingerprint deduplication & contradictory-label quarantine
/// 8. Unit sanity, inter-subject RMS spread, and non-empty class schema verification
/// 9. Atomic `.eegbin` + `.meta.json` + `.ingest_report.json` commit
pub fn ingest_dataset(
    dataset_id: &str,
    raw_dir: &Path,
    out_dir: &Path,
    task_name: Option<&str>,
    cfg: &IngestConfig,
) -> Result<(EegBinManifest, IngestReport), DatasetError> {
    let spec = find_dataset(dataset_id)
        .ok_or_else(|| DatasetError::UnknownDataset(dataset_id.to_string()))?;

    let task = match task_name {
        Some(tname) => spec
            .find_task(tname)
            .ok_or_else(|| DatasetError::UnknownTask {
                dataset: spec.id.clone(),
                task: tname.to_string(),
            })?
            .clone(),
        None => spec.default_task().clone(),
    };

    let (segments, n_files, warnings) = match spec.id.as_str() {
        "bcic_iv_1" => recipes::bcic::load_bcic_iv_1(raw_dir, &task.name)?,
        "bcic_iv_2a" => recipes::bcic::load_bcic_iv_2a(raw_dir)?,
        "bcic_iv_2b" => recipes::bcic::load_bcic_iv_2b(raw_dir)?,
        "figshare_largemi" => recipes::mat_datasets::load_figshare_largemi(raw_dir)?,
        "figshare_meng2019" => recipes::mat_datasets::load_figshare_meng2019(raw_dir)?,
        "figshare_shudb" => recipes::mat_datasets::load_figshare_shudb(raw_dir)?,
        "figshare_stroke" => recipes::mat_datasets::load_figshare_stroke(raw_dir)?,
        "kaggle_inria" => recipes::other::load_kaggle_inria(raw_dir)?,
        "other_faced" => recipes::other::load_other_faced(raw_dir)?,
        "other_highgammadataset" => recipes::other::load_other_highgammadataset(raw_dir)?,
        "other_migrainedb" => recipes::other::load_other_migrainedb(raw_dir)?,
        "other_openbmi" => recipes::mat_datasets::load_other_openbmi(raw_dir)?,
        "other_seed" => recipes::mat_datasets::load_other_seed(raw_dir)?,
        "physionet_capslpdb" => recipes::physionet::load_physionet_capslpdb(raw_dir)?,
        "physionet_chbmit" => recipes::physionet::load_physionet_chbmit(raw_dir)?,
        "physionet_eegmat" => recipes::physionet::load_physionet_eegmat(raw_dir)?,
        "physionet_eegmmidb" => recipes::physionet::load_physionet_eegmmidb(raw_dir)?,
        "physionet_erpbci" => recipes::physionet::load_physionet_erpbci(raw_dir)?,
        "physionet_hmcsleepstaging" => recipes::physionet::load_physionet_hmcsleepstaging(raw_dir)?,
        "physionet_sleepedfx" => recipes::physionet::load_physionet_sleepedfx(raw_dir)?,
        "physionet_ucddb" => recipes::physionet::load_physionet_ucddb(raw_dir)?,
        "tuh_eeg_events" => recipes::tuh::load_tuh_eeg_events(raw_dir)?,
        "tuh_eeg_slowing" => recipes::tuh::load_tuh_eeg_slowing(raw_dir)?,
        "zenodo_dtu" => recipes::mat_datasets::load_zenodo_dtu(raw_dir)?,
        "zenodo_kul" => recipes::mat_datasets::load_zenodo_kul(raw_dir)?,
        other => return Err(DatasetError::UnknownDataset(other.to_string())),
    };

    recipes::run_ingestion_pipeline(&spec, &task, segments, n_files, out_dir, cfg, warnings)
}
