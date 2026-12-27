use crate::error::CoreError;
use crate::qc::WindowQc;
use crate::units::PhysicalUnit;
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const EEGBIN_SCHEMA_VERSION: &str = "eegbin/v1";

/// Supported supervised learning task types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TaskType {
    Binary,
    Multiclass,
    Regression,
}

/// Per-window provenance, label, cryptographic fingerprint, and quality-control record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowRecord {
    pub index: usize,
    /// Canonical normalized subject identifier (session/run suffixes stripped!).
    pub subject_id: String,
    /// Original source group / recording stem prior to subject normalization.
    pub raw_source_group: String,
    /// Session identifier within the subject (for session-blocked WS splits).
    pub session_id: String,
    /// Recording/run identifier within the session (for temporal-blocked WS splits).
    pub recording_id: String,
    /// Starting sample offset within `recording_id` (monotonic temporal ordering).
    pub start_sample: u64,
    /// Discrete class label for binary/multiclass tasks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label_int: Option<i32>,
    /// Continuous target for regression tasks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label_float: Option<f64>,
    /// Exact Blake3 hex digest of canonicalized little-endian f32 window bytes (`-0.0 -> +0.0`).
    pub blake3_hash: String,
    /// Scale-invariant quantized waveform fingerprint (64-bit Blake3 prefix of z-scored i8 waveform).
    pub norm_fingerprint: u64,
    /// Per-window EEG quality telemetry.
    pub qc: WindowQc,
    /// Optional quarantine flag (if `UnitPolicy::Quarantine` or QC quarantine was active).
    #[serde(default)]
    pub quarantined: bool,
}

/// Processing & ingestion provenance captured atomically in `.meta.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvenanceMetadata {
    pub generator: String,
    pub mode: String, // "clean" | "compat" | "native_dsp"
    pub source_unit: PhysicalUnit,
    pub unit_scale_applied: f64,
    pub bandpass_hz: Option<(f64, f64)>,
    pub notch_applied_hz: Vec<f64>,
    pub detected_line_noise_hz: Option<f64>,
    pub off_by_one_stripped: bool,
    pub notes: Vec<String>,
}

/// Canonical `.meta.json` manifest accompanying a flat little-endian `f32` `[N, C, T]` `.eegbin` file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EegBinManifest {
    pub schema_version: String,
    pub dataset_name: String,
    pub task_name: String,
    pub task_type: TaskType,
    pub n_windows: usize,
    pub n_channels: usize,
    pub n_times: usize,
    pub sfreq: f64,
    pub window_sec: f64,
    pub physical_unit: PhysicalUnit,
    pub ch_names: Vec<String>,
    pub coords6: Vec<[f32; 6]>,
    pub label_names: Vec<String>,
    pub data_file: String,
    pub data_bytes: u64,
    pub data_blake3: String,
    pub provenance: ProvenanceMetadata,
    pub windows: Vec<WindowRecord>,
}

impl EegBinManifest {
    pub fn expected_data_bytes(&self) -> u64 {
        (self.n_windows as u64)
            .saturating_mul(self.n_channels as u64)
            .saturating_mul(self.n_times as u64)
            .saturating_mul(4)
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        if self.schema_version != EEGBIN_SCHEMA_VERSION {
            return Err(CoreError::InvalidManifest(format!(
                "unsupported schema_version '{}' (expected '{}')",
                self.schema_version, EEGBIN_SCHEMA_VERSION
            )));
        }
        if self.ch_names.len() != self.n_channels {
            return Err(CoreError::InvalidManifest(format!(
                "ch_names len {} != n_channels {}",
                self.ch_names.len(),
                self.n_channels
            )));
        }
        if self.coords6.len() != self.n_channels {
            return Err(CoreError::InvalidManifest(format!(
                "coords6 len {} != n_channels {}",
                self.coords6.len(),
                self.n_channels
            )));
        }
        if self.windows.len() != self.n_windows {
            return Err(CoreError::InvalidManifest(format!(
                "windows len {} != n_windows {}",
                self.windows.len(),
                self.n_windows
            )));
        }
        if self.data_bytes != self.expected_data_bytes() {
            return Err(CoreError::InvalidManifest(format!(
                "data_bytes {} != expected {} (N={}, C={}, T={})",
                self.data_bytes,
                self.expected_data_bytes(),
                self.n_windows,
                self.n_channels,
                self.n_times
            )));
        }
        Ok(())
    }

    pub fn load_json(path: &Path) -> Result<Self, CoreError> {
        let txt = std::fs::read_to_string(path)?;
        let manifest: Self = serde_json::from_str(&txt)?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Atomic JSON write (`<path>.tmp.<pid>` -> fsync -> rename) eliminating registry races.
    pub fn save_json_atomic(&self, path: &Path) -> Result<(), CoreError> {
        self.validate()?;
        let json = serde_json::to_string_pretty(self)?;
        atomic_write_bytes(path, json.as_bytes())
    }
}

/// Write bytes atomically via temporary file in the same directory + `sync_all()` + rename.
pub fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<(), CoreError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "file".to_string());
    let tmp_path = path.with_file_name(format!(".{}.tmp.{}", file_name, pid));
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp_path, path)?;
    Ok(())
}

/// Compute exact Blake3 hex hash of a `[C, T]` window (canonicalizing `-0.0` to `+0.0` in LE bytes).
pub fn window_blake3_hex(window: &[f32]) -> String {
    let mut hasher = blake3::Hasher::new();
    let mut chunk = [0u8; 4096];
    let mut pos = 0usize;
    for &v in window {
        let canon = if v == 0.0 { 0.0f32 } else { v };
        let b = canon.to_le_bytes();
        chunk[pos..pos + 4].copy_from_slice(&b);
        pos += 4;
        if pos == chunk.len() {
            hasher.update(&chunk);
            pos = 0;
        }
    }
    if pos > 0 {
        hasher.update(&chunk[..pos]);
    }
    hasher.finalize().to_hex().to_string()
}

/// Compute a scale- and offset-invariant quantized waveform fingerprint (`u64`) for a `[C, T]`
/// window. Detects duplicated waveforms even if rescaled (e.g. V vs uV) or slightly DC-shifted.
pub fn window_norm_fingerprint(window: &[f32], c: usize, t: usize) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"arena-norm-fp-v1:");
    hasher.update(&(c as u64).to_le_bytes());
    hasher.update(&(t as u64).to_le_bytes());
    let mut qbuf = vec![0u8; t];

    for ch in 0..c {
        let slice = &window[ch * t..(ch + 1) * t];
        let mut sum = 0.0f64;
        for &v in slice {
            if v.is_finite() {
                sum += v as f64;
            }
        }
        let mean = sum / (t.max(1) as f64);
        let mut var = 0.0f64;
        for &v in slice {
            if v.is_finite() {
                let d = (v as f64) - mean;
                var += d * d;
            }
        }
        let std = (var / (t.max(1) as f64)).sqrt();
        if std < 1e-12 {
            qbuf.fill(0u8);
        } else {
            let inv_std = 1.0 / std;
            for (k, &v) in slice.iter().enumerate() {
                let z = if v.is_finite() {
                    ((v as f64) - mean) * inv_std
                } else {
                    0.0
                };
                // Quantize z in [-4, 4] to 16 bins per sigma -> i8 in [-64, 64]
                let q = (z.clamp(-4.0, 4.0) * 16.0).round() as i8;
                qbuf[k] = q as u8;
            }
        }
        hasher.update(&qbuf);
    }

    let hash = hasher.finalize();
    let bytes = hash.as_bytes();
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_norm_fingerprint_is_scale_and_offset_invariant() {
        let c = 4;
        let t = 200;
        let mut w1 = vec![0.0f32; c * t];
        for i in 0..w1.len() {
            w1[i] = 25.0 * ((i as f32) * 0.17).sin() + 10.0 * ((i as f32) * 0.05).cos();
        }
        // Same waveform scaled by 1e-6 (Volts instead of uV) + DC offset
        let w2: Vec<f32> = w1.iter().map(|&v| v * 1e-6 + 0.003).collect();
        // Different waveform
        let w3: Vec<f32> = w1.iter().enumerate().map(|(i, &v)| v + if i % 7 == 0 { 15.0 } else { 0.0 }).collect();

        assert_ne!(window_blake3_hex(&w1), window_blake3_hex(&w2));
        assert_eq!(window_norm_fingerprint(&w1, c, t), window_norm_fingerprint(&w2, c, t));
        assert_ne!(window_norm_fingerprint(&w1, c, t), window_norm_fingerprint(&w3, c, t));
    }
}
