//! `arena-io`: Pure-Rust EDF/EDF+/BDF, GDF, MATLAB Level-5 `.mat`, BrainVision, and CSV/TSV
//! readers, zero-copy `.eegbin` mmap store, NumPy `.npy` reader/writer, generic `FeatureExtractor`
//! trait, and C-ABI FFI.

pub mod brainvision;
pub mod csv_eeg;
pub mod edf;
pub mod eegbin;
pub mod error;
pub mod extractor;
pub mod ffi;
pub mod gdf;
pub mod mat5;
pub mod npy;

pub use brainvision::{
    read_brainvision_file, write_brainvision_files, BrainVisionBinaryFormat, BrainVisionChannel,
    BrainVisionMarker, BrainVisionOrientation, BrainVisionRecording,
};
pub use csv_eeg::{
    parse_clock_hms_seconds, read_bids_events_tsv, read_capslpdb_hypnogram, read_chbmit_summary,
    read_hmc_sleepscoring, read_kaggle_inria_csv, read_kaggle_inria_labels,
    read_tuh_csv_annotations_merged, read_tuh_rec_events_dedup, read_ucddb_stages,
    tuev_code_to_label, BidsEventRow, KaggleInriaSession, TimedAnnotation,
    KAGGLE_INRIA_56_CHANNELS,
};
pub use edf::{
    read_edf_file, write_bdf_file, write_edf_file, write_edf_plus_file, EdfAnnotation, EdfFormat,
    EdfRecording, EdfSignalHeader,
};
pub use eegbin::{EegBinStore, EegBinWriter, NewWindowMeta};
pub use error::IoError;
pub use extractor::FeatureExtractor;
pub use gdf::{read_gdf_file, write_gdf_file, GdfEvent, GdfRecording, GdfSignalHeader};
pub use mat5::{read_mat5_bytes, read_mat5_file, write_mat5_file, MatFile, MatValue};
pub use npy::{
    read_feature_matrix_f32, read_labels_1d, read_npy_tensor_f32, write_npy_i64_1d,
    write_npy_matrix_f32, write_npy_tensor_f32, NpyArray1D, NpyMatrixF32, NpyTensorF32,
};
