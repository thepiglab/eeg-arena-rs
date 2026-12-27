use crate::error::IoError;
use arena_core::{
    window_blake3_hex, window_norm_fingerprint, EegBinManifest, PhysicalUnit, ProvenanceMetadata,
    TaskType, WindowRecord, EEGBIN_SCHEMA_VERSION,
};
use arena_dsp::compute_window_qc;
use memmap2::Mmap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Metadata supplied per window when streaming into an `.eegbin` store.
#[derive(Debug, Clone)]
pub struct NewWindowMeta {
    pub subject_id: String,
    pub raw_source_group: String,
    pub session_id: String,
    pub recording_id: String,
    pub start_sample: u64,
    pub label_int: Option<i32>,
    pub label_float: Option<f64>,
    pub quarantined: bool,
}

/// Atomic streaming writer for flat little-endian `f32` `[N, C, T]` `.eegbin` + `.meta.json`.
/// Writes to temporary files, fsyncs both, and atomically renames `.eegbin` before committing `.meta.json`.
pub struct EegBinWriter {
    bin_final: PathBuf,
    bin_tmp: PathBuf,
    meta_final: PathBuf,
    writer: BufWriter<File>,
    file_hasher: blake3::Hasher,
    dataset_name: String,
    task_name: String,
    task_type: TaskType,
    n_channels: usize,
    n_times: usize,
    sfreq: f64,
    window_sec: f64,
    physical_unit: PhysicalUnit,
    ch_names: Vec<String>,
    coords6: Vec<[f32; 6]>,
    label_names: Vec<String>,
    provenance: ProvenanceMetadata,
    windows: Vec<WindowRecord>,
}

impl EegBinWriter {
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        stem_path: &Path,
        dataset_name: impl Into<String>,
        task_name: impl Into<String>,
        task_type: TaskType,
        n_channels: usize,
        n_times: usize,
        sfreq: f64,
        ch_names: Vec<String>,
        coords6: Vec<[f32; 6]>,
        label_names: Vec<String>,
        physical_unit: PhysicalUnit,
        provenance: ProvenanceMetadata,
    ) -> Result<Self, IoError> {
        if let Some(parent) = stem_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let bin_final = stem_path.with_extension("eegbin");
        let meta_final = stem_path.with_extension("meta.json");
        let pid = std::process::id();
        let bin_name = bin_final
            .file_name()
            .unwrap()
            .to_string_lossy()
            .to_string();
        let bin_tmp = bin_final.with_file_name(format!(".{}.tmp.{}", bin_name, pid));

        let f = File::create(&bin_tmp)?;
        Ok(Self {
            bin_final,
            bin_tmp,
            meta_final,
            writer: BufWriter::with_capacity(1 << 20, f),
            file_hasher: blake3::Hasher::new(),
            dataset_name: dataset_name.into(),
            task_name: task_name.into(),
            task_type,
            n_channels,
            n_times,
            sfreq,
            window_sec: (n_times as f64) / sfreq,
            physical_unit,
            ch_names,
            coords6,
            label_names,
            provenance,
            windows: Vec::new(),
        })
    }

    /// Append a single `[C, T]` window (canonicalized LE `f32` bytes), computing Blake3 hash,
    /// scale-invariant quantized fingerprint, and per-window QC telemetry automatically.
    pub fn push_window(&mut self, window_ct: &[f32], meta: NewWindowMeta) -> Result<(), IoError> {
        let expected = self.n_channels * self.n_times;
        if window_ct.len() != expected {
            return Err(IoError::Core(arena_core::CoreError::ShapeMismatch {
                expected,
                got: window_ct.len(),
            }));
        }

        let blake3_hash = window_blake3_hex(window_ct);
        let norm_fingerprint = window_norm_fingerprint(window_ct, self.n_channels, self.n_times);
        let qc = compute_window_qc(window_ct, self.n_channels, self.n_times, self.sfreq);

        // Stream canonicalized little-endian f32 bytes + update whole-file Blake3 digest
        let mut bytes = Vec::with_capacity(expected * 4);
        for &v in window_ct {
            let canon = if v == 0.0 { 0.0f32 } else { v };
            bytes.extend_from_slice(&canon.to_le_bytes());
        }
        self.writer.write_all(&bytes)?;
        self.file_hasher.update(&bytes);

        let idx = self.windows.len();
        self.windows.push(WindowRecord {
            index: idx,
            subject_id: meta.subject_id,
            raw_source_group: meta.raw_source_group,
            session_id: meta.session_id,
            recording_id: meta.recording_id,
            start_sample: meta.start_sample,
            label_int: meta.label_int,
            label_float: meta.label_float,
            blake3_hash,
            norm_fingerprint,
            qc,
            quarantined: meta.quarantined,
        });
        Ok(())
    }

    /// Flush, fsync, and atomically commit `.eegbin` + `.meta.json`.
    pub fn finish(mut self) -> Result<EegBinManifest, IoError> {
        self.writer.flush()?;
        let file = self.writer.into_inner().map_err(|e| e.into_error())?;
        file.sync_all()?;
        drop(file);

        std::fs::rename(&self.bin_tmp, &self.bin_final)?;

        let data_blake3 = self.file_hasher.finalize().to_hex().to_string();
        let data_bytes = (self.windows.len() as u64)
            * (self.n_channels as u64)
            * (self.n_times as u64)
            * 4;
        let data_file = self
            .bin_final
            .file_name()
            .unwrap()
            .to_string_lossy()
            .to_string();

        let manifest = EegBinManifest {
            schema_version: EEGBIN_SCHEMA_VERSION.into(),
            dataset_name: self.dataset_name,
            task_name: self.task_name,
            task_type: self.task_type,
            n_windows: self.windows.len(),
            n_channels: self.n_channels,
            n_times: self.n_times,
            sfreq: self.sfreq,
            window_sec: self.window_sec,
            physical_unit: self.physical_unit,
            ch_names: self.ch_names,
            coords6: self.coords6,
            label_names: self.label_names,
            data_file,
            data_bytes,
            data_blake3,
            provenance: self.provenance,
            windows: self.windows,
        };

        manifest.save_json_atomic(&self.meta_final)?;
        Ok(manifest)
    }
}

/// Zero-copy memory-mapped `.eegbin` dataset store.
pub struct EegBinStore {
    pub manifest: EegBinManifest,
    pub meta_path: PathBuf,
    pub bin_path: PathBuf,
    mmap: Mmap,
}

impl EegBinStore {
    /// Open an `.eegbin` store from its `.meta.json` manifest path and verify exact byte size.
    pub fn open(meta_path: &Path) -> Result<Self, IoError> {
        let manifest = EegBinManifest::load_json(meta_path)?;
        let bin_path = meta_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(&manifest.data_file);
        let file = File::open(&bin_path)?;
        let meta_len = file.metadata()?.len();
        if meta_len != manifest.data_bytes {
            return Err(IoError::Core(arena_core::CoreError::InvalidManifest(
                format!(
                    "binary file '{}' has {} bytes, manifest expects {}",
                    bin_path.display(),
                    meta_len,
                    manifest.data_bytes
                ),
            )));
        }
        // SAFETY: read-only memory mapping of immutable committed .eegbin file
        let mmap = unsafe { Mmap::map(&file)? };
        Ok(Self {
            manifest,
            meta_path: meta_path.to_path_buf(),
            bin_path,
            mmap,
        })
    }

    /// Re-hash the entire memory-mapped `.eegbin` file with Blake3 and assert checksum integrity.
    pub fn verify_checksum(&self) -> Result<(), IoError> {
        let actual = blake3::hash(&self.mmap).to_hex().to_string();
        if actual != self.manifest.data_blake3 {
            return Err(IoError::ChecksumMismatch {
                path: self.bin_path.display().to_string(),
                expected: self.manifest.data_blake3.clone(),
                actual,
            });
        }
        Ok(())
    }

    /// Zero-copy slice of all `[N * C * T]` `f32` samples on little-endian platforms.
    pub fn as_f32_slice(&self) -> &[f32] {
        #[cfg(target_endian = "little")]
        {
            let ptr = self.mmap.as_ptr();
            assert_eq!(
                (ptr as usize) % std::mem::align_of::<f32>(),
                0,
                "mmap pointer must be 4-byte aligned"
            );
            let len = self.mmap.len() / 4;
            unsafe { std::slice::from_raw_parts(ptr as *const f32, len) }
        }
        #[cfg(not(target_endian = "little"))]
        {
            panic!("zero-copy f32 slice requires little-endian host");
        }
    }

    /// Zero-copy slice of window `idx` (`[C * T]` `f32`).
    #[inline]
    pub fn window_slice(&self, idx: usize) -> &[f32] {
        let stride = self.manifest.n_channels * self.manifest.n_times;
        &self.as_f32_slice()[idx * stride..(idx + 1) * stride]
    }

    /// Flattened 6D spatial coordinate buffer (`[C * 6]` f32: `[x, y, z, dx, dy, dz]`).
    pub fn coords6_flat(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.manifest.coords6.len() * 6);
        for c in &self.manifest.coords6 {
            out.extend_from_slice(c);
        }
        out
    }
}
