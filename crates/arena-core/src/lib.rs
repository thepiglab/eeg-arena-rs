//! `arena-core`: Canonical data model, physical unit contract, exact window framing,
//! verified 10-5 / 10-20 / 10-10 channel resolver, per-window QC schema, and `.eegbin` manifest.

pub mod channels;
pub mod error;
pub mod events;
pub mod framing;
pub mod qc;
pub mod store;
pub mod units;

pub use channels::{
    bcic_iv_2a_channel_map, classify_auxiliary, resolve_channels, select_channel_system,
    ChannelKind, ChannelPolicy, ChannelResolutionReport, ChannelSystem, ResolvedChannel,
    BCIC_IV_2A_POSITIONAL_22, CANONICAL_19_NAMES,
};
pub use error::CoreError;
pub use events::remap_events_pure;
pub use framing::{
    detect_sliding_window_overlap, diagnose_mne_off_by_one, enforce_exact_frame,
    exact_window_samples, OffByOneDiagnosis, SlidingOverlapReport, WindowSpec,
};
pub use qc::{
    summarize_qc, DatasetQcSummary, WindowQc, QC_FLAG_CLIPPING, QC_FLAG_FLATLINE,
    QC_FLAG_HIGH_EMG, QC_FLAG_HIGH_LINE_NOISE, QC_FLAG_NONE, QC_FLAG_NON_FINITE,
    QC_FLAG_UNIT_OUT_OF_RANGE,
};
pub use store::{
    atomic_write_bytes, window_blake3_hex, window_norm_fingerprint, EegBinManifest,
    ProvenanceMetadata, TaskType, WindowRecord, EEGBIN_SCHEMA_VERSION,
};
pub use units::{
    audit_signal_units, audit_subject_rms_spread, convert_to_uv_checked, PhysicalUnit,
    SubjectRmsSpreadReport, UnitAuditReport, UnitBounds, UnitPolicy,
};
