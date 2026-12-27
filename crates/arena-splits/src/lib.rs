//! `arena-splits`: Leak-proof deterministic split engine (CS / LOSO / blocked-WS),
//! canonical subject-ID normalizer, and built-in duplicate waveform integrity gate.

pub mod dedup;
pub mod engine;
pub mod rng;
pub mod subject;

pub use dedup::{
    run_duplicate_gate, DuplicateCluster, DuplicateGateReport, DuplicateKind, DuplicatePolicy,
    DuplicateRecordingPair,
};
pub use engine::{
    generate_splits, verify_split_integrity, FoldSplit, SplitConfig, SplitManifest, SplitMode,
};
pub use rng::SplitRng;
pub use subject::{
    normalize_and_validate_subjects, SplitError, SubjectRule, SubjectValidationSpec,
};
