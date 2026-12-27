use crate::error::IoError;
use arena_core::PhysicalUnit;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GdfSignalHeader {
    pub label: String,
    pub transducer: String,
    pub physical_dimension: String,
    pub physical_dimension_code: u16,
    pub physical_min: f64,
    pub physical_max: f64,
    pub digital_min: f64,
    pub digital_max: f64,
    pub samples_per_record: usize,
    pub gdf_type: u32,
    pub sfreq: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GdfEvent {
    /// 0-based sample index (converted from GDF 1-based position).
    pub sample_index: usize,
    /// Onset in seconds relative to recording start.
    pub onset_sec: f64,
    /// Standard GDF numeric event type code (e.g. 768=trial, 769=left, 770=right, 771=foot,
    /// 772=tongue, 781=feedback, 783=cue_unknown, 1023=rejected_trial).
    pub event_type: u16,
    /// Optional 1-based channel (0 = all channels) in Mode 3 event tables.
    pub channel: Option<u16>,
    /// Optional duration in samples in Mode 3 event tables.
    pub duration_samples: Option<u32>,
}

/// Pure-Rust parsed GDF v1.25 / v1.99 / v2.xx recording with exact event table.
#[derive(Debug, Clone)]
pub struct GdfRecording {
    pub version: String,
    pub patient_id: String,
    pub recording_id: String,
    pub num_records: usize,
    pub record_duration_sec: f64,
    pub signals: Vec<GdfSignalHeader>,
    /// Physical samples per channel (in declared physical dimension).
    pub data_by_signal: Vec<Vec<f32>>,
    /// Event table sampling frequency (Hz).
    pub event_sfreq: f64,
    /// Event table mode (1 or 3).
    pub event_mode: u8,
    /// Parsed GDF events in file order.
    pub events: Vec<GdfEvent>,
}

impl GdfRecording {
    pub fn channel_names(&self) -> Vec<String> {
        self.signals.iter().map(|s| s.label.clone()).collect()
    }

    /// Infer `PhysicalUnit` from GDF physical dimension string or ISO/IEEE dimension code.
    fn resolve_signal_unit(hdr: &GdfSignalHeader) -> Result<PhysicalUnit, IoError> {
        let dim = hdr.physical_dimension.trim();
        if !dim.is_empty() {
            if let Ok(u) = PhysicalUnit::parse(dim) {
                return Ok(u);
            }
        }
        // Standard GDF ISO/IEEE 11073-10101 voltage dimension codes:
        // 4256 = V, 4274 = mV (4256+18), 4275 = uV (4256+19), 4276 = nV (4256+20)
        match hdr.physical_dimension_code {
            4256 => Ok(PhysicalUnit::Volts),
            4274 => Ok(PhysicalUnit::Millivolts),
            4275 => Ok(PhysicalUnit::Microvolts),
            4276 => Ok(PhysicalUnit::Nanovolts),
            other => Err(IoError::GdfParse(format!(
                "signal '{}' has unknown physical dimension '{}' (code {})",
                hdr.label, hdr.physical_dimension, other
            ))),
        }
    }

    /// Extract selected channels sharing a uniform sampling rate into a flat `[C, T]` buffer
    /// converted to canonical microvolts (`uV`).
    pub fn extract_uniform_uv(
        &self,
        channel_indices: &[usize],
    ) -> Result<(Vec<f32>, usize, usize, f64, PhysicalUnit), IoError> {
        if channel_indices.is_empty() {
            return Err(IoError::GdfParse("no channels requested".into()));
        }
        let mut target_sfreq: Option<f64> = None;
        let mut target_len: Option<usize> = None;
        let mut first_unit: Option<PhysicalUnit> = None;

        for &idx in channel_indices {
            let hdr = self.signals.get(idx).ok_or_else(|| {
                IoError::GdfParse(format!(
                    "channel index {} out of bounds (ns={})",
                    idx,
                    self.signals.len()
                ))
            })?;
            let len = self.data_by_signal[idx].len();
            if let Some(sf) = target_sfreq {
                if (sf - hdr.sfreq).abs() > 1e-4 {
                    return Err(IoError::GdfParse(format!(
                        "heterogeneous sfreq in GDF: '{}' has {} Hz vs {} Hz",
                        hdr.label, hdr.sfreq, sf
                    )));
                }
            } else {
                target_sfreq = Some(hdr.sfreq);
            }
            if let Some(l) = target_len {
                if l != len {
                    return Err(IoError::GdfParse(format!(
                        "length mismatch for '{}': {} vs {}",
                        hdr.label, len, l
                    )));
                }
            } else {
                target_len = Some(len);
            }
        }

        let sfreq = target_sfreq.unwrap();
        let t = target_len.unwrap();
        let c = channel_indices.len();
        let mut out = Vec::with_capacity(c * t);

        for &idx in channel_indices {
            let hdr = &self.signals[idx];
            let unit = Self::resolve_signal_unit(hdr)?;
            if first_unit.is_none() {
                first_unit = Some(unit);
            }
            let scale = unit.to_uv_scale();
            for &v in &self.data_by_signal[idx] {
                out.push(((v as f64) * scale) as f32);
            }
        }

        Ok((out, c, t, sfreq, first_unit.unwrap_or(PhysicalUnit::Microvolts)))
    }
}

fn trim_latin1(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    bytes[..end]
        .iter()
        .map(|&b| b as char)
        .collect::<String>()
        .trim()
        .to_string()
}

fn gdf_type_size(gdf_type: u32) -> Result<usize, IoError> {
    match gdf_type {
        1 | 2 => Ok(1),   // int8, uint8
        3 | 4 => Ok(2),   // int16, uint16
        5 | 6 => Ok(4),   // int32, uint32
        7 | 8 => Ok(8),   // int64, uint64
        16 => Ok(4),      // float32
        17 => Ok(8),      // float64
        other => Err(IoError::GdfParse(format!(
            "unsupported GDF data type code {}",
            other
        ))),
    }
}

fn read_le_f64(buf: &[u8]) -> f64 {
    f64::from_le_bytes(buf[0..8].try_into().unwrap())
}

fn read_le_u32(buf: &[u8]) -> u32 {
    u32::from_le_bytes(buf[0..4].try_into().unwrap())
}

fn read_le_u16(buf: &[u8]) -> u16 {
    u16::from_le_bytes(buf[0..2].try_into().unwrap())
}

fn read_sample_as_f64(chunk: &[u8], gdf_type: u32) -> f64 {
    match gdf_type {
        1 => (chunk[0] as i8) as f64,
        2 => chunk[0] as f64,
        3 => i16::from_le_bytes([chunk[0], chunk[1]]) as f64,
        4 => u16::from_le_bytes([chunk[0], chunk[1]]) as f64,
        5 => i32::from_le_bytes(chunk[0..4].try_into().unwrap()) as f64,
        6 => u32::from_le_bytes(chunk[0..4].try_into().unwrap()) as f64,
        7 => i64::from_le_bytes(chunk[0..8].try_into().unwrap()) as f64,
        8 => u64::from_le_bytes(chunk[0..8].try_into().unwrap()) as f64,
        16 => f32::from_le_bytes(chunk[0..4].try_into().unwrap()) as f64,
        17 => f64::from_le_bytes(chunk[0..8].try_into().unwrap()),
        _ => 0.0,
    }
}

/// Pure-Rust reader for GDF v1.25 / v1.99 / v2.xx recordings (including BCIC IV 2a & 2b).
pub fn read_gdf_file(path: &Path) -> Result<GdfRecording, IoError> {
    let mut file = File::open(path)?;
    let mut all = Vec::new();
    file.read_to_end(&mut all)?;

    if all.len() < 256 {
        return Err(IoError::GdfParse("file shorter than 256-byte GDF header".into()));
    }
    if &all[0..4] != b"GDF " {
        return Err(IoError::GdfParse(format!(
            "unrecognized GDF magic bytes: {:?}",
            &all[0..8]
        )));
    }

    let version = trim_latin1(&all[0..8]);
    let ver_num: f64 = version
        .strip_prefix("GDF")
        .unwrap_or("")
        .trim()
        .parse()
        .unwrap_or(1.25);

    let patient_id = trim_latin1(&all[8..74]);
    let recording_id = trim_latin1(&all[88..152]);

    let hdr_blocks: usize = if ver_num < 2.0 {
        let raw = i64::from_le_bytes(all[184..192].try_into().unwrap());
        if raw <= 0 {
            return Err(IoError::GdfParse(format!("invalid GDF 1.x header blocks: {}", raw)));
        }
        raw as usize
    } else {
        let raw = i16::from_le_bytes(all[184..186].try_into().unwrap());
        if raw <= 0 {
            return Err(IoError::GdfParse(format!("invalid GDF 2.x header blocks: {}", raw)));
        }
        raw as usize
    };
    let header_bytes = hdr_blocks * 256;

    let nrec_raw = i64::from_le_bytes(all[236..244].try_into().unwrap());
    let record_duration_sec = if ver_num < 2.0 {
        let num = read_le_u32(&all[244..248]) as f64;
        let den = read_le_u32(&all[248..252]) as f64;
        if den <= 0.0 {
            return Err(IoError::GdfParse(format!(
                "invalid GDF 1.x record duration ratio {}/{}",
                num, den
            )));
        }
        num / den
    } else {
        let d = read_le_f64(&all[244..252]);
        if !d.is_finite() || d <= 0.0 {
            // Some GDF 2.0 files still store rational u32/u32
            let num = read_le_u32(&all[244..248]) as f64;
            let den = read_le_u32(&all[248..252]) as f64;
            if den > 0.0 && num > 0.0 {
                num / den
            } else {
                return Err(IoError::GdfParse(format!("invalid GDF 2.x record duration: {}", d)));
            }
        } else {
            d
        }
    };

    let ns = read_le_u16(&all[252..254]) as usize;
    if ns == 0 || all.len() < 256 + ns * 256 || header_bytes < 256 + ns * 256 {
        return Err(IoError::GdfParse(format!(
            "corrupt GDF channel header: ns={}, header_bytes={}, file_len={}",
            ns,
            header_bytes,
            all.len()
        )));
    }

    let vh = &all[256..256 + ns * 256];
    let mut signals = Vec::with_capacity(ns);
    let mut bytes_per_record = 0usize;

    for i in 0..ns {
        let label = trim_latin1(&vh[i * 16..(i + 1) * 16]);
        let transducer = trim_latin1(&vh[ns * 16 + i * 80..ns * 16 + (i + 1) * 80]);
        let (physical_dimension, physical_dimension_code) = if ver_num < 1.9 {
            (trim_latin1(&vh[ns * 96 + i * 8..ns * 96 + (i + 1) * 8]), 0u16)
        } else {
            let dim = trim_latin1(&vh[ns * 96 + i * 6..ns * 96 + (i + 1) * 6]);
            let code = read_le_u16(&vh[ns * 102 + i * 2..ns * 102 + (i + 1) * 2]);
            (dim, code)
        };
        let physical_min = read_le_f64(&vh[ns * 104 + i * 8..ns * 104 + (i + 1) * 8]);
        let physical_max = read_le_f64(&vh[ns * 112 + i * 8..ns * 112 + (i + 1) * 8]);
        let digital_min = read_le_f64(&vh[ns * 120 + i * 8..ns * 120 + (i + 1) * 8]);
        let digital_max = read_le_f64(&vh[ns * 128 + i * 8..ns * 128 + (i + 1) * 8]);
        let spr = read_le_u32(&vh[ns * 216 + i * 4..ns * 216 + (i + 1) * 4]) as usize;
        let gdf_type = read_le_u32(&vh[ns * 220 + i * 4..ns * 220 + (i + 1) * 4]);
        let elem_size = gdf_type_size(gdf_type)?;
        bytes_per_record += spr * elem_size;
        let sfreq = if record_duration_sec > 0.0 {
            (spr as f64) / record_duration_sec
        } else {
            0.0
        };

        signals.push(GdfSignalHeader {
            label,
            transducer,
            physical_dimension,
            physical_dimension_code,
            physical_min,
            physical_max,
            digital_min,
            digital_max,
            samples_per_record: spr,
            gdf_type,
            sfreq,
        });
    }

    if bytes_per_record == 0 {
        return Err(IoError::GdfParse("GDF bytes_per_record is 0".into()));
    }

    let data_start = header_bytes;
    if data_start > all.len() {
        return Err(IoError::GdfParse("header_bytes exceeds file length".into()));
    }

    let available_bytes = all.len() - data_start;
    let num_records = if nrec_raw < 0 {
        available_bytes / bytes_per_record
    } else {
        let nr = nrec_raw as usize;
        if nr.saturating_mul(bytes_per_record) > available_bytes {
            available_bytes / bytes_per_record
        } else {
            nr
        }
    };

    // Precompute affine scaling per channel
    let gains_offsets: Vec<(f64, f64, bool)> = signals
        .iter()
        .map(|s| {
            let is_float = matches!(s.gdf_type, 16 | 17);
            let dig_span = s.digital_max - s.digital_min;
            let phys_span = s.physical_max - s.physical_min;
            if is_float && ((s.physical_min - s.digital_min).abs() < 1e-12 && (s.physical_max - s.digital_max).abs() < 1e-12 || dig_span.abs() < 1e-12) {
                (1.0, 0.0, true)
            } else if dig_span.abs() < 1e-12 || !phys_span.is_finite() || phys_span.abs() < 1e-15 {
                (1.0, 0.0, false)
            } else {
                let gain = phys_span / dig_span;
                let offset = s.physical_min - gain * s.digital_min;
                (gain, offset, false)
            }
        })
        .collect();

    let elem_sizes: Vec<usize> = signals
        .iter()
        .map(|s| gdf_type_size(s.gdf_type).unwrap())
        .collect();

    let mut data_by_signal: Vec<Vec<f32>> = signals
        .iter()
        .map(|s| Vec::with_capacity(num_records * s.samples_per_record))
        .collect();

    let mut cursor = data_start;
    for _rec in 0..num_records {
        for ch in 0..ns {
            let spr = signals[ch].samples_per_record;
            let gtype = signals[ch].gdf_type;
            let esize = elem_sizes[ch];
            let (gain, offset, identity) = gains_offsets[ch];
            let dst = &mut data_by_signal[ch];
            for _s in 0..spr {
                let raw_val = read_sample_as_f64(&all[cursor..cursor + esize], gtype);
                cursor += esize;
                let phys = if identity {
                    raw_val
                } else {
                    raw_val * gain + offset
                };
                dst.push(phys as f32);
            }
        }
    }

    // Parse GDF Event Table at end of data section
    let fallback_sfreq = signals.first().map(|s| s.sfreq).unwrap_or(250.0);
    let mut event_sfreq = fallback_sfreq;
    let mut event_mode = 0u8;
    let mut events = Vec::new();

    if cursor + 8 <= all.len() {
        let et = &all[cursor..];
        let mode = et[0];
        let ne_low = (et[1] as usize) | ((et[2] as usize) << 8) | ((et[3] as usize) << 16);
        let fs_raw = f32::from_le_bytes(et[4..8].try_into().unwrap()) as f64;
        if fs_raw.is_finite() && fs_raw > 0.0 && fs_raw < 1e6 {
            event_sfreq = fs_raw;
        }
        event_mode = mode;

        if (mode == 1 || mode == 3) && ne_low > 0 {
            let bytes_needed = if mode == 1 {
                8 + ne_low * (4 + 2)
            } else {
                8 + ne_low * (4 + 2 + 2 + 4)
            };
            if et.len() >= bytes_needed {
                let pos_off = 8;
                let typ_off = pos_off + ne_low * 4;
                let ch_off = typ_off + ne_low * 2;
                let dur_off = ch_off + ne_low * 2;
                events.reserve(ne_low);
                for i in 0..ne_low {
                    let pos_1based = read_le_u32(&et[pos_off + i * 4..pos_off + (i + 1) * 4]);
                    let sample_index = pos_1based.saturating_sub(1) as usize;
                    let event_type = read_le_u16(&et[typ_off + i * 2..typ_off + (i + 1) * 2]);
                    let (channel, duration_samples) = if mode == 3 {
                        let ch = read_le_u16(&et[ch_off + i * 2..ch_off + (i + 1) * 2]);
                        let dur = read_le_u32(&et[dur_off + i * 4..dur_off + (i + 1) * 4]);
                        (Some(ch), Some(dur))
                    } else {
                        (None, None)
                    };
                    let onset_sec = (sample_index as f64) / event_sfreq;
                    events.push(GdfEvent {
                        sample_index,
                        onset_sec,
                        event_type,
                        channel,
                        duration_samples,
                    });
                }
            }
        }
    }

    Ok(GdfRecording {
        version,
        patient_id,
        recording_id,
        num_records,
        record_duration_sec,
        signals,
        data_by_signal,
        event_sfreq,
        event_mode,
        events,
    })
}

/// Write a valid GDF 1.99 file (int16 samples + Mode 3 event table) — useful for deterministic
/// unit tests of `bcic_iv_2a` and `bcic_iv_2b` ingestion recipes.
#[allow(clippy::too_many_arguments)]
pub fn write_gdf_file(
    path: &Path,
    patient_id: &str,
    ch_names: &[String],
    physical_unit: PhysicalUnit,
    sfreq: f64,
    data_ct: &[f32],
    events: &[(usize, u16, u32)], // (0-based sample_index, event_type, duration_samples)
) -> Result<(), IoError> {
    let ns = ch_names.len();
    if ns == 0 || data_ct.len() % ns != 0 {
        return Err(IoError::GdfParse("invalid channel/data dimensions for GDF write".into()));
    }
    let t = data_ct.len() / ns;
    let hdr_blocks = (1 + ns) as i64;

    let mut hdr = vec![0u8; 256];
    hdr[0..8].copy_from_slice(b"GDF 1.99");
    let pid_b = patient_id.as_bytes();
    hdr[8..8 + pid_b.len().min(66)].copy_from_slice(&pid_b[..pid_b.len().min(66)]);
    hdr[184..192].copy_from_slice(&hdr_blocks.to_le_bytes());
    hdr[236..244].copy_from_slice(&(t as i64).to_le_bytes());
    hdr[244..248].copy_from_slice(&1u32.to_le_bytes());
    hdr[248..252].copy_from_slice(&(sfreq.round() as u32).to_le_bytes());
    hdr[252..254].copy_from_slice(&(ns as u16).to_le_bytes());

    // Per-channel physical ranges
    let mut phys_ranges = Vec::with_capacity(ns);
    for ch in 0..ns {
        let slice = &data_ct[ch * t..(ch + 1) * t];
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        for &v in slice {
            let vf = v as f64;
            if vf < mn { mn = vf; }
            if vf > mx { mx = vf; }
        }
        if (mx - mn).abs() < 1e-6 {
            mn -= 1.0;
            mx += 1.0;
        }
        phys_ranges.push((mn, mx));
    }

    let dim_code: u16 = match physical_unit {
        PhysicalUnit::Volts => 4256,
        PhysicalUnit::Millivolts => 4274,
        PhysicalUnit::Microvolts => 4275,
        PhysicalUnit::Nanovolts => 4276,
        PhysicalUnit::TenthMicrovolts => 0,
    };

    let mut vh = vec![0u8; ns * 256];
    for i in 0..ns {
        let lb = ch_names[i].as_bytes();
        vh[i * 16..i * 16 + lb.len().min(16)].copy_from_slice(&lb[..lb.len().min(16)]);
        let sym = physical_unit.symbol().as_bytes();
        vh[ns * 96 + i * 6..ns * 96 + i * 6 + sym.len().min(6)]
            .copy_from_slice(&sym[..sym.len().min(6)]);
        vh[ns * 102 + i * 2..ns * 102 + (i + 1) * 2].copy_from_slice(&dim_code.to_le_bytes());
        let (mn, mx) = phys_ranges[i];
        vh[ns * 104 + i * 8..ns * 104 + (i + 1) * 8].copy_from_slice(&mn.to_le_bytes());
        vh[ns * 112 + i * 8..ns * 112 + (i + 1) * 8].copy_from_slice(&mx.to_le_bytes());
        vh[ns * 120 + i * 8..ns * 120 + (i + 1) * 8].copy_from_slice(&(-32768.0f64).to_le_bytes());
        vh[ns * 128 + i * 8..ns * 128 + (i + 1) * 8].copy_from_slice(&32767.0f64.to_le_bytes());
        vh[ns * 216 + i * 4..ns * 216 + (i + 1) * 4].copy_from_slice(&1u32.to_le_bytes());
        vh[ns * 220 + i * 4..ns * 220 + (i + 1) * 4].copy_from_slice(&3u32.to_le_bytes()); // int16
    }

    let mut out = Vec::with_capacity(256 + vh.len() + t * ns * 2 + 8 + events.len() * 12);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&vh);

    // Interleaved data records (1 sample per channel per record)
    for s in 0..t {
        for ch in 0..ns {
            let (mn, mx) = phys_ranges[ch];
            let scale = 65535.0 / (mx - mn);
            let v = data_ct[ch * t + s] as f64;
            let dig = (((v - mn) * scale - 32768.0).round() as i32).clamp(-32768, 32767) as i16;
            out.extend_from_slice(&dig.to_le_bytes());
        }
    }

    // Mode 3 Event Table
    let ne = events.len();
    out.push(3u8);
    out.push((ne & 0xFF) as u8);
    out.push(((ne >> 8) & 0xFF) as u8);
    out.push(((ne >> 16) & 0xFF) as u8);
    out.extend_from_slice(&(sfreq as f32).to_le_bytes());
    for &(pos0, _, _) in events {
        out.extend_from_slice(&((pos0 + 1) as u32).to_le_bytes()); // 1-based!
    }
    for &(_, typ, _) in events {
        out.extend_from_slice(&typ.to_le_bytes());
    }
    for _ in events {
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    for &(_, _, dur) in events {
        out.extend_from_slice(&dur.to_le_bytes());
    }

    let mut f = File::create(path)?;
    f.write_all(&out)?;
    f.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn test_gdf_roundtrip_with_mode3_events() {
        let dir = std::env::temp_dir().join(format!("arena_gdf_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("B0104E.gdf");

        let ch_names = vec!["EEG:C3".into(), "EEG:Cz".into(), "EEG:C4".into()];
        let sfreq = 250.0;
        let t = 1500;
        let mut sig = vec![0.0f32; 3 * t];
        for ch in 0..3 {
            for i in 0..t {
                let sec = (i as f64) / sfreq;
                sig[ch * t + i] = (28.0 * (2.0 * PI * 10.0 * sec + 0.5 * ch as f64).sin()) as f32;
            }
        }
        let evs = vec![(250, 768u16, 1875u32), (500, 783u16, 0), (750, 781u16, 1000)];
        write_gdf_file(&path, "B01", &ch_names, PhysicalUnit::Microvolts, sfreq, &sig, &evs).unwrap();

        let rec = read_gdf_file(&path).unwrap();
        assert_eq!(rec.version, "GDF 1.99");
        assert_eq!(rec.channel_names(), ch_names);
        assert_eq!(rec.events.len(), 3);
        assert_eq!(rec.events[1].sample_index, 500);
        assert_eq!(rec.events[1].event_type, 783);
        assert!((rec.events[1].onset_sec - 2.0).abs() < 1e-6);
        assert_eq!(rec.events[2].event_type, 781);
        assert_eq!(rec.events[2].duration_samples, Some(1000));

        let (uv, c, t_out, sf, unit) = rec.extract_uniform_uv(&[0, 1, 2]).unwrap();
        assert_eq!((c, t_out, sf, unit), (3, 1500, 250.0, PhysicalUnit::Microvolts));
        for i in 0..uv.len() {
            assert!((uv[i] - sig[i]).abs() < 0.01);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
