//! `arena-dsp`: Pure-Rust, zero-dependency, deterministic EEG signal processing pipeline.

pub mod butterworth;
pub mod fft;
pub mod notch;
pub mod pipeline;
pub mod qc;
pub mod resample;

pub use butterworth::{
    butter_bandpass_sos, butter_highpass_sos, butter_lowpass_sos, iir_notch_sos,
    sos_magnitude_response, sosfilt_into, sosfiltfilt, DspError, Sos,
};
pub use fft::{fft_radix2_inplace, welch_psd_real, C64};
pub use notch::{
    apply_notches_zero_phase, detect_line_noise, narrowband_line_ratio, LineNoiseDetection,
    LineNoisePolicy,
};
pub use pipeline::{preprocess_recording, DspConfig, PreprocessedRecording};
pub use qc::compute_window_qc;
pub use resample::resample_sinc;
