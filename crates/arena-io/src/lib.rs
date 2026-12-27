//! `arena-io`: Pure-Rust EDF/EDF+/BDF reader, zero-copy `.eegbin` mmap store,
//! NumPy `.npy` reader/writer, generic `FeatureExtractor` trait, and C-ABI FFI.

pub mod edf;
pub mod eegbin;
pub mod error;
pub mod extractor;
pub mod ffi;
pub mod npy;

pub use edf::{read_edf_file, write_edf_file, EdfAnnotation, EdfFormat, EdfRecording, EdfSignalHeader};
pub use eegbin::{EegBinStore, EegBinWriter, NewWindowMeta};
pub use error::IoError;
pub use extractor::FeatureExtractor;
pub use npy::{
    read_feature_matrix_f32, read_labels_1d, write_npy_i64_1d, write_npy_matrix_f32, NpyArray1D,
    NpyMatrixF32,
};
