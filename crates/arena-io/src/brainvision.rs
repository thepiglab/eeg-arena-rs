use crate::error::IoError;
use arena_core::PhysicalUnit;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BrainVisionBinaryFormat {
    Int16,
    IeeeFloat32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BrainVisionOrientation {
    Multiplexed,
    Vectorized,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainVisionChannel {
    pub label: String,
    pub reference: String,
    pub resolution: f64,
    pub unit: PhysicalUnit,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainVisionMarker {
    pub marker_type: String,
    pub description: String,
    /// 0-based sample index (converted from BrainVision 1-based position).
    pub sample_index: usize,
    pub onset_sec: f64,
    pub duration_samples: usize,
    pub channel: usize,
}

/// Pure-Rust parsed BrainVision recording (`.vhdr` + `.vmrk` + `.eeg`).
#[derive(Debug, Clone)]
pub struct BrainVisionRecording {
    pub sfreq: f64,
    pub channels: Vec<BrainVisionChannel>,
    /// Flat `[C, T]` signal converted to canonical microvolts (`uV`).
    pub data_uv_ct: Vec<f32>,
    pub n_times: usize,
    pub markers: Vec<BrainVisionMarker>,
}

impl BrainVisionRecording {
    pub fn channel_names(&self) -> Vec<String> {
        self.channels.iter().map(|c| c.label.clone()).collect()
    }
}

fn parse_vmrk_file(path: &Path, sfreq: f64) -> Result<Vec<BrainVisionMarker>, IoError> {
    let txt = std::fs::read_to_string(path)?;
    let mut in_markers = false;
    let mut out = Vec::new();

    for raw_line in txt.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with(';') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_markers = line.eq_ignore_ascii_case("[Marker Infos]");
            continue;
        }
        if !in_markers {
            continue;
        }
        if let Some((key, val)) = line.split_once('=') {
            if !key.trim().to_ascii_lowercase().starts_with("mk") {
                continue;
            }
            let parts: Vec<&str> = val.split(',').collect();
            if parts.len() < 3 {
                continue;
            }
            let marker_type = parts[0].trim().to_string();
            let description = parts[1].trim().replace("\\1", ",");
            let pos_1based: usize = parts[2].trim().parse().unwrap_or(1);
            let sample_index = pos_1based.saturating_sub(1);
            let duration_samples: usize = parts
                .get(3)
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(1);
            let channel: usize = parts
                .get(4)
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0);
            out.push(BrainVisionMarker {
                marker_type,
                description,
                sample_index,
                onset_sec: (sample_index as f64) / sfreq,
                duration_samples,
                channel,
            });
        }
    }
    Ok(out)
}

/// Pure-Rust BrainVision `.vhdr` + `.vmrk` + `.eeg` reader (supports `INT_16` & `IEEE_FLOAT_32`,
/// both `MULTIPLEXED` and `VECTORIZED`, converting all channels to canonical microvolts `uV`).
pub fn read_brainvision_file(vhdr_path: &Path) -> Result<BrainVisionRecording, IoError> {
    let txt = std::fs::read_to_string(vhdr_path)?;
    let parent = vhdr_path.parent().unwrap_or_else(|| Path::new("."));

    let mut section = String::new();
    let mut data_file: Option<String> = None;
    let mut marker_file: Option<String> = None;
    let mut orientation = BrainVisionOrientation::Multiplexed;
    let mut binary_format = BrainVisionBinaryFormat::Int16;
    let mut n_channels: Option<usize> = None;
    let mut sampling_interval_us: Option<f64> = None;
    let mut channels: Vec<BrainVisionChannel> = Vec::new();

    for raw_line in txt.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with(';') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_ascii_lowercase();
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();

        match section.as_str() {
            "common infos" => {
                if key.eq_ignore_ascii_case("DataFile") {
                    data_file = Some(val.to_string());
                } else if key.eq_ignore_ascii_case("MarkerFile") {
                    marker_file = Some(val.to_string());
                } else if key.eq_ignore_ascii_case("DataFormat") {
                    if !val.eq_ignore_ascii_case("BINARY") {
                        return Err(IoError::BrainVisionParse(format!(
                            "unsupported BrainVision DataFormat '{}' (only BINARY supported)",
                            val
                        )));
                    }
                } else if key.eq_ignore_ascii_case("DataOrientation") {
                    orientation = if val.eq_ignore_ascii_case("VECTORIZED") {
                        BrainVisionOrientation::Vectorized
                    } else {
                        BrainVisionOrientation::Multiplexed
                    };
                } else if key.eq_ignore_ascii_case("NumberOfChannels") {
                    n_channels = Some(val.parse::<usize>().map_err(|_| {
                        IoError::BrainVisionParse(format!("invalid NumberOfChannels '{}'", val))
                    })?);
                } else if key.eq_ignore_ascii_case("SamplingInterval") {
                    sampling_interval_us = Some(val.parse::<f64>().map_err(|_| {
                        IoError::BrainVisionParse(format!("invalid SamplingInterval '{}'", val))
                    })?);
                }
            }
            "binary infos" => {
                if key.eq_ignore_ascii_case("BinaryFormat") {
                    binary_format = match val.to_ascii_uppercase().as_str() {
                        "INT_16" => BrainVisionBinaryFormat::Int16,
                        "IEEE_FLOAT_32" => BrainVisionBinaryFormat::IeeeFloat32,
                        other => {
                            return Err(IoError::BrainVisionParse(format!(
                                "unsupported BinaryFormat '{}'",
                                other
                            )));
                        }
                    };
                }
            }
            "channel infos" => {
                if key.to_ascii_lowercase().starts_with("ch") {
                    let parts: Vec<&str> = val.split(',').collect();
                    let label = parts
                        .first()
                        .map(|s| s.trim().replace("\\1", ","))
                        .unwrap_or_default();
                    let reference = parts.get(1).map(|s| s.trim().to_string()).unwrap_or_default();
                    let resolution = parts
                        .get(2)
                        .and_then(|s| {
                            let t = s.trim();
                            if t.is_empty() {
                                None
                            } else {
                                t.parse::<f64>().ok()
                            }
                        })
                        .unwrap_or(1.0);
                    let unit_str = parts.get(3).map(|s| s.trim()).unwrap_or("uV");
                    let unit = if unit_str.is_empty() {
                        PhysicalUnit::Microvolts
                    } else {
                        PhysicalUnit::parse(unit_str).unwrap_or(PhysicalUnit::Microvolts)
                    };
                    channels.push(BrainVisionChannel {
                        label,
                        reference,
                        resolution,
                        unit,
                    });
                }
            }
            _ => {}
        }
    }

    let c = n_channels.unwrap_or(channels.len());
    if c == 0 || channels.len() != c {
        return Err(IoError::BrainVisionParse(format!(
            "channel count mismatch: NumberOfChannels={}, Channel Infos entries={}",
            c,
            channels.len()
        )));
    }
    let si_us = sampling_interval_us.ok_or_else(|| {
        IoError::BrainVisionParse("missing SamplingInterval in [Common Infos]".into())
    })?;
    if si_us <= 0.0 {
        return Err(IoError::BrainVisionParse(format!(
            "invalid SamplingInterval {}",
            si_us
        )));
    }
    let sfreq = 1.0e6 / si_us;

    let data_path: PathBuf = match data_file {
        Some(df) => {
            let candidate = parent.join(&df);
            if candidate.exists() {
                candidate
            } else {
                vhdr_path.with_extension("eeg")
            }
        }
        None => vhdr_path.with_extension("eeg"),
    };

    let mut raw_bytes = Vec::new();
    File::open(&data_path)?.read_to_end(&mut raw_bytes)?;

    let sample_bytes = match binary_format {
        BrainVisionBinaryFormat::Int16 => 2usize,
        BrainVisionBinaryFormat::IeeeFloat32 => 4usize,
    };
    let frame_bytes = c * sample_bytes;
    if frame_bytes == 0 || raw_bytes.len() % frame_bytes != 0 {
        return Err(IoError::BrainVisionParse(format!(
            "data file byte length {} not divisible by C*{} ({})",
            raw_bytes.len(),
            sample_bytes,
            frame_bytes
        )));
    }
    let n_times = raw_bytes.len() / frame_bytes;
    let scales: Vec<f64> = channels
        .iter()
        .map(|ch| ch.resolution * ch.unit.to_uv_scale())
        .collect();

    let mut data_uv_ct = vec![0.0f32; c * n_times];
    match (orientation, binary_format) {
        (BrainVisionOrientation::Multiplexed, BrainVisionBinaryFormat::Int16) => {
            for t in 0..n_times {
                let row_off = t * c * 2;
                for ch in 0..c {
                    let off = row_off + ch * 2;
                    let v = i16::from_le_bytes([raw_bytes[off], raw_bytes[off + 1]]) as f64;
                    data_uv_ct[ch * n_times + t] = (v * scales[ch]) as f32;
                }
            }
        }
        (BrainVisionOrientation::Multiplexed, BrainVisionBinaryFormat::IeeeFloat32) => {
            for t in 0..n_times {
                let row_off = t * c * 4;
                for ch in 0..c {
                    let off = row_off + ch * 4;
                    let v = f32::from_le_bytes(raw_bytes[off..off + 4].try_into().unwrap()) as f64;
                    data_uv_ct[ch * n_times + t] = (v * scales[ch]) as f32;
                }
            }
        }
        (BrainVisionOrientation::Vectorized, BrainVisionBinaryFormat::Int16) => {
            for ch in 0..c {
                let ch_off = ch * n_times * 2;
                for t in 0..n_times {
                    let off = ch_off + t * 2;
                    let v = i16::from_le_bytes([raw_bytes[off], raw_bytes[off + 1]]) as f64;
                    data_uv_ct[ch * n_times + t] = (v * scales[ch]) as f32;
                }
            }
        }
        (BrainVisionOrientation::Vectorized, BrainVisionBinaryFormat::IeeeFloat32) => {
            for ch in 0..c {
                let ch_off = ch * n_times * 4;
                for t in 0..n_times {
                    let off = ch_off + t * 4;
                    let v = f32::from_le_bytes(raw_bytes[off..off + 4].try_into().unwrap()) as f64;
                    data_uv_ct[ch * n_times + t] = (v * scales[ch]) as f32;
                }
            }
        }
    }

    let markers = if let Some(mf) = marker_file {
        let mp = parent.join(&mf);
        if mp.exists() {
            parse_vmrk_file(&mp, sfreq)?
        } else {
            let fallback = vhdr_path.with_extension("vmrk");
            if fallback.exists() {
                parse_vmrk_file(&fallback, sfreq)?
            } else {
                Vec::new()
            }
        }
    } else {
        let fallback = vhdr_path.with_extension("vmrk");
        if fallback.exists() {
            parse_vmrk_file(&fallback, sfreq)?
        } else {
            Vec::new()
        }
    };

    Ok(BrainVisionRecording {
        sfreq,
        channels,
        data_uv_ct,
        n_times,
        markers,
    })
}

/// Write a BrainVision `.vhdr` + `.vmrk` + `.eeg` triplet (IEEE_FLOAT_32 multiplexed in `uV`)
/// for deterministic testing of BrainVision ingestion recipes (e.g. `other_highgammadataset`).
pub fn write_brainvision_files(
    stem_path: &Path,
    ch_names: &[String],
    sfreq: f64,
    data_uv_ct: &[f32],
    markers: &[(&str, &str, usize, usize)], // (type, desc, 0-based sample_idx, dur_samples)
) -> Result<PathBuf, IoError> {
    let c = ch_names.len();
    if c == 0 || data_uv_ct.len() % c != 0 {
        return Err(IoError::BrainVisionParse(
            "invalid channel/data dimensions".into(),
        ));
    }
    let n_times = data_uv_ct.len() / c;
    let vhdr = stem_path.with_extension("vhdr");
    let vmrk = stem_path.with_extension("vmrk");
    let eeg = stem_path.with_extension("eeg");
    let eeg_name = eeg.file_name().unwrap().to_string_lossy().to_string();
    let vmrk_name = vmrk.file_name().unwrap().to_string_lossy().to_string();

    let si_us = 1.0e6 / sfreq;
    let mut vhdr_txt = format!(
        "Brain Vision Data Exchange Header File Version 1.0\n\n\
        [Common Infos]\n\
        DataFile={eeg_name}\n\
        MarkerFile={vmrk_name}\n\
        DataFormat=BINARY\n\
        DataOrientation=MULTIPLEXED\n\
        NumberOfChannels={c}\n\
        SamplingInterval={si_us:.6}\n\n\
        [Binary Infos]\n\
        BinaryFormat=IEEE_FLOAT_32\n\n\
        [Channel Infos]\n"
    );
    for (i, ch) in ch_names.iter().enumerate() {
        vhdr_txt.push_str(&format!("Ch{}={},,1,uV\n", i + 1, ch));
    }
    std::fs::write(&vhdr, vhdr_txt)?;

    let mut vmrk_txt = format!(
        "Brain Vision Data Exchange Marker File, Version 1.0\n\n\
        [Common Infos]\n\
        DataFile={eeg_name}\n\n\
        [Marker Infos]\n"
    );
    for (i, &(mtype, desc, pos0, dur)) in markers.iter().enumerate() {
        vmrk_txt.push_str(&format!(
            "Mk{}={},{},{},{},0\n",
            i + 1,
            mtype,
            desc,
            pos0 + 1,
            dur.max(1)
        ));
    }
    std::fs::write(&vmrk, vmrk_txt)?;

    let mut raw = Vec::with_capacity(c * n_times * 4);
    for t in 0..n_times {
        for ch in 0..c {
            raw.extend_from_slice(&data_uv_ct[ch * n_times + t].to_le_bytes());
        }
    }
    let mut f = File::create(&eeg)?;
    f.write_all(&raw)?;
    f.sync_all()?;

    Ok(vhdr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn test_brainvision_roundtrip_and_markers() {
        let dir = std::env::temp_dir().join(format!("arena_bv_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let stem = dir.join("1_train");

        let chs = vec!["C3".into(), "Cz".into(), "C4".into()];
        let sfreq = 200.0;
        let t = 600;
        let mut sig = vec![0.0f32; 3 * t];
        for ch in 0..3 {
            for i in 0..t {
                sig[ch * t + i] = (22.0 * (2.0 * PI * 10.0 * (i as f64) / sfreq + ch as f64).sin()) as f32;
            }
        }
        let vhdr = write_brainvision_files(
            &stem,
            &chs,
            sfreq,
            &sig,
            &[
                ("Stimulus", "left_hand", 100, 1),
                ("Stimulus", "rest", 300, 1),
            ],
        )
        .unwrap();

        let rec = read_brainvision_file(&vhdr).unwrap();
        assert_eq!(rec.channel_names(), chs);
        assert_eq!(rec.n_times, t);
        assert!((rec.sfreq - sfreq).abs() < 1e-6);
        assert_eq!(rec.markers.len(), 2);
        assert_eq!(rec.markers[0].description, "left_hand");
        assert_eq!(rec.markers[0].sample_index, 100);
        assert_eq!(rec.markers[1].description, "rest");
        assert_eq!(rec.markers[1].sample_index, 300);
        for i in 0..sig.len() {
            assert!((rec.data_uv_ct[i] - sig[i]).abs() < 1e-5);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
