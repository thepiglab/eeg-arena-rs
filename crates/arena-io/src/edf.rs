use crate::error::IoError;
use arena_core::PhysicalUnit;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EdfFormat {
    Edf,
    EdfPlus,
    Bdf,
    BdfPlus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdfSignalHeader {
    pub label: String,
    pub transducer: String,
    pub physical_dimension: String,
    pub physical_min: f64,
    pub physical_max: f64,
    pub digital_min: i32,
    pub digital_max: i32,
    pub prefiltering: String,
    pub samples_per_record: usize,
    pub sfreq: f64,
    pub is_annotation: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdfAnnotation {
    pub onset_sec: f64,
    pub duration_sec: Option<f64>,
    pub description: String,
}

/// Parsed EDF / EDF+ / BDF recording with physical values converted cleanly per channel.
#[derive(Debug, Clone)]
pub struct EdfRecording {
    pub format: EdfFormat,
    pub patient_id: String,
    pub recording_id: String,
    pub start_date: String,
    pub start_time: String,
    pub num_records: usize,
    pub record_duration_sec: f64,
    pub signals: Vec<EdfSignalHeader>,
    /// Physical samples per non-annotation signal (in the signal's declared physical dimension).
    pub data_by_signal: Vec<Vec<f32>>,
    /// Signal header indices corresponding to `data_by_signal`.
    pub data_signal_indices: Vec<usize>,
    /// Parsed EDF+/BDF+ TAL annotations (if any).
    pub annotations: Vec<EdfAnnotation>,
}

impl EdfRecording {
    /// Extract all non-annotation signals that share a uniform sampling rate into a flat
    /// `[C, T]` buffer converted to canonical microvolts (`uV`) via `arena_core::PhysicalUnit`.
    /// Non-EEG channels whose physical dimension is not a voltage unit are left unscaled (or skipped
    /// if `voltage_only` is true).
    pub fn extract_uniform_uv(
        &self,
        channel_indices: &[usize],
    ) -> Result<(Vec<f32>, usize, usize, f64, PhysicalUnit), IoError> {
        if channel_indices.is_empty() {
            return Err(IoError::EdfParse("no channels requested".into()));
        }
        let mut target_sfreq: Option<f64> = None;
        let mut target_len: Option<usize> = None;
        let mut first_unit: Option<PhysicalUnit> = None;

        for &sig_pos in channel_indices {
            if sig_pos >= self.data_signal_indices.len() {
                return Err(IoError::EdfParse(format!(
                    "channel index {} out of bounds (len={})",
                    sig_pos,
                    self.data_signal_indices.len()
                )));
            }
            let hdr = &self.signals[self.data_signal_indices[sig_pos]];
            let len = self.data_by_signal[sig_pos].len();
            if let Some(sf) = target_sfreq {
                if (sf - hdr.sfreq).abs() > 1e-4 {
                    return Err(IoError::EdfParse(format!(
                        "heterogeneous sfreq in EDF: '{}' has {} Hz vs {} Hz",
                        hdr.label, hdr.sfreq, sf
                    )));
                }
            } else {
                target_sfreq = Some(hdr.sfreq);
            }
            if let Some(l) = target_len {
                if l != len {
                    return Err(IoError::EdfParse(format!(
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

        for &sig_pos in channel_indices {
            let hdr = &self.signals[self.data_signal_indices[sig_pos]];
            let unit = PhysicalUnit::parse(&hdr.physical_dimension).map_err(|_| {
                IoError::EdfParse(format!(
                    "signal '{}' declares unknown/non-voltage physical unit '{}'",
                    hdr.label, hdr.physical_dimension
                ))
            })?;
            if first_unit.is_none() {
                first_unit = Some(unit);
            }
            let scale = unit.to_uv_scale();
            for &v in &self.data_by_signal[sig_pos] {
                out.push(((v as f64) * scale) as f32);
            }
        }

        Ok((out, c, t, sfreq, first_unit.unwrap_or(PhysicalUnit::Microvolts)))
    }

    /// Names of all non-annotation signals in `data_by_signal` order.
    pub fn data_channel_names(&self) -> Vec<String> {
        self.data_signal_indices
            .iter()
            .map(|&idx| self.signals[idx].label.clone())
            .collect()
    }
}

fn ascii_field(buf: &[u8]) -> String {
    String::from_utf8_lossy(buf).trim().to_string()
}

fn parse_f64_field(buf: &[u8], field: &str) -> Result<f64, IoError> {
    let s = ascii_field(buf);
    s.parse::<f64>()
        .map_err(|_| IoError::EdfParse(format!("invalid float for {}: '{}'", field, s)))
}

fn parse_i32_field(buf: &[u8], field: &str) -> Result<i32, IoError> {
    let s = ascii_field(buf);
    s.parse::<i32>()
        .map_err(|_| IoError::EdfParse(format!("invalid int for {}: '{}'", field, s)))
}

/// Parse EDF+/BDF+ Time-stamped Annotations Lists (TAL) bytes from an annotations channel record.
fn parse_tal_record(raw: &[u8], out: &mut Vec<EdfAnnotation>) {
    // Each TAL ends with 0x00; fields separated by 0x14 (DC4), optional duration by 0x15 (NAK)
    for tal in raw.split(|&b| b == 0) {
        if tal.is_empty() || (tal[0] != b'+' && tal[0] != b'-') {
            continue;
        }
        let mut parts = tal.split(|&b| b == 0x14);
        let Some(time_part) = parts.next() else {
            continue;
        };
        let time_str = String::from_utf8_lossy(time_part);
        let (onset_s, dur_s) = match time_str.split_once('\x15') {
            Some((o, d)) => (o.trim(), Some(d.trim())),
            None => (time_str.trim(), None),
        };
        let Ok(onset_sec) = onset_s.parse::<f64>() else {
            continue;
        };
        let duration_sec = dur_s.and_then(|d| d.parse::<f64>().ok());

        for desc_bytes in parts {
            if desc_bytes.is_empty() {
                continue;
            }
            let desc = String::from_utf8_lossy(desc_bytes).trim().to_string();
            if !desc.is_empty() {
                out.push(EdfAnnotation {
                    onset_sec,
                    duration_sec,
                    description: desc,
                });
            }
        }
    }
}

/// Native pure-Rust EDF / EDF+ / BDF / BDF+ reader.
pub fn read_edf_file(path: &Path) -> Result<EdfRecording, IoError> {
    let mut file = File::open(path)?;
    let mut main_hdr = [0u8; 256];
    file.read_exact(&mut main_hdr).map_err(|e| {
        IoError::EdfParse(format!("failed reading 256-byte EDF header: {}", e))
    })?;

    let is_bdf = main_hdr[0] == 0xFF && &main_hdr[1..8] == b"BIOSEMI";
    let is_edf = &main_hdr[0..8] == b"0       ";
    if !is_bdf && !is_edf {
        return Err(IoError::EdfParse(format!(
            "unrecognized EDF/BDF magic header bytes: {:?}",
            &main_hdr[0..8]
        )));
    }

    let patient_id = ascii_field(&main_hdr[8..88]);
    let recording_id = ascii_field(&main_hdr[88..168]);
    let start_date = ascii_field(&main_hdr[168..176]);
    let start_time = ascii_field(&main_hdr[176..184]);
    let header_bytes: usize = ascii_field(&main_hdr[184..192])
        .parse()
        .map_err(|_| IoError::EdfParse("invalid header_bytes field".into()))?;
    let reserved = ascii_field(&main_hdr[192..236]);
    let num_records_raw = parse_i32_field(&main_hdr[236..244], "num_records")?;
    let record_duration_sec = parse_f64_field(&main_hdr[244..252], "record_duration")?;
    let ns: usize = ascii_field(&main_hdr[252..256])
        .parse()
        .map_err(|_| IoError::EdfParse("invalid num_signals field".into()))?;

    if ns == 0 || header_bytes < 256 + ns * 256 {
        return Err(IoError::EdfParse(format!(
            "corrupt EDF signal header dimensions: ns={}, header_bytes={}",
            ns, header_bytes
        )));
    }

    let format = match (is_bdf, reserved.as_str()) {
        (true, r) if r.starts_with("24BIT") && r.contains('+') => EdfFormat::BdfPlus,
        (true, _) => EdfFormat::Bdf,
        (false, r) if r.starts_with("EDF+") => EdfFormat::EdfPlus,
        (false, _) => EdfFormat::Edf,
    };

    let sig_hdr_len = header_bytes - 256;
    let mut sig_hdr = vec![0u8; sig_hdr_len];
    file.read_exact(&mut sig_hdr)?;

    let field_slice = |offset: usize, width: usize, idx: usize| -> &[u8] {
        let start = offset + idx * width;
        &sig_hdr[start..start + width]
    };

    let off_label = 0;
    let off_trans = off_label + 16 * ns;
    let off_phys_dim = off_trans + 80 * ns;
    let off_phys_min = off_phys_dim + 8 * ns;
    let off_phys_max = off_phys_min + 8 * ns;
    let off_dig_min = off_phys_max + 8 * ns;
    let off_dig_max = off_dig_min + 8 * ns;
    let off_prefilt = off_dig_max + 8 * ns;
    let off_spr = off_prefilt + 80 * ns;

    let mut signals = Vec::with_capacity(ns);
    let mut data_signal_indices = Vec::new();
    let sample_bytes = if is_bdf { 3usize } else { 2usize };
    let mut bytes_per_record = 0usize;

    for i in 0..ns {
        let label = ascii_field(field_slice(off_label, 16, i));
        let transducer = ascii_field(field_slice(off_trans, 80, i));
        let physical_dimension = ascii_field(field_slice(off_phys_dim, 8, i));
        let physical_min = parse_f64_field(field_slice(off_phys_min, 8, i), "physical_min")?;
        let physical_max = parse_f64_field(field_slice(off_phys_max, 8, i), "physical_max")?;
        let digital_min = parse_i32_field(field_slice(off_dig_min, 8, i), "digital_min")?;
        let digital_max = parse_i32_field(field_slice(off_dig_max, 8, i), "digital_max")?;
        let prefiltering = ascii_field(field_slice(off_prefilt, 80, i));
        let spr: usize = ascii_field(field_slice(off_spr, 8, i))
            .parse()
            .map_err(|_| IoError::EdfParse(format!("invalid samples_per_record for '{}'", label)))?;

        let is_annotation = label.eq_ignore_ascii_case("EDF Annotations")
            || label.eq_ignore_ascii_case("BDF Annotations");
        let sfreq = if record_duration_sec > 0.0 {
            (spr as f64) / record_duration_sec
        } else {
            0.0
        };

        bytes_per_record += spr * sample_bytes;
        if !is_annotation {
            data_signal_indices.push(i);
        }

        signals.push(EdfSignalHeader {
            label,
            transducer,
            physical_dimension,
            physical_min,
            physical_max,
            digital_min,
            digital_max,
            prefiltering,
            samples_per_record: spr,
            sfreq,
            is_annotation,
        });
    }

    // Read remaining data bytes; infer record count if header stored -1 (streaming EDF)
    let mut payload = Vec::new();
    file.read_to_end(&mut payload)?;

    let num_records = if num_records_raw < 0 {
        if bytes_per_record == 0 {
            0
        } else {
            payload.len() / bytes_per_record
        }
    } else {
        let nr = num_records_raw as usize;
        if bytes_per_record > 0 && payload.len() < nr * bytes_per_record {
            payload.len() / bytes_per_record
        } else {
            nr
        }
    };

    // Precompute affine gain & offset per signal
    let gains_offsets: Vec<(f64, f64)> = signals
        .iter()
        .map(|s| {
            let dig_span = (s.digital_max - s.digital_min) as f64;
            if dig_span.abs() < 1e-12 {
                (1.0, 0.0)
            } else {
                let gain = (s.physical_max - s.physical_min) / dig_span;
                let offset = s.physical_min - gain * (s.digital_min as f64);
                (gain, offset)
            }
        })
        .collect();

    let mut sig_to_data_pos = vec![None; ns];
    let mut data_by_signal = Vec::with_capacity(data_signal_indices.len());
    for (pos, &sig_idx) in data_signal_indices.iter().enumerate() {
        sig_to_data_pos[sig_idx] = Some(pos);
        data_by_signal.push(Vec::with_capacity(
            num_records * signals[sig_idx].samples_per_record,
        ));
    }
    let mut annotations = Vec::new();

    let mut cursor = 0usize;
    for _rec in 0..num_records {
        for sig_idx in 0..ns {
            let spr = signals[sig_idx].samples_per_record;
            let nbytes = spr * sample_bytes;
            let chunk = &payload[cursor..cursor + nbytes];
            cursor += nbytes;

            if signals[sig_idx].is_annotation {
                parse_tal_record(chunk, &mut annotations);
                continue;
            }
            let pos = sig_to_data_pos[sig_idx].unwrap();
            let dst = &mut data_by_signal[pos];
            let (gain, offset) = gains_offsets[sig_idx];

            if is_bdf {
                for s in 0..spr {
                    let b0 = chunk[3 * s] as i32;
                    let b1 = (chunk[3 * s + 1] as i32) << 8;
                    let b2 = (chunk[3 * s + 2] as i8 as i32) << 16; // sign-extended 24-bit LE
                    let dig = b0 | b1 | b2;
                    dst.push(((dig as f64) * gain + offset) as f32);
                }
            } else {
                for s in 0..spr {
                    let dig = i16::from_le_bytes([chunk[2 * s], chunk[2 * s + 1]]) as i32;
                    dst.push(((dig as f64) * gain + offset) as f32);
                }
            }
        }
    }

    Ok(EdfRecording {
        format,
        patient_id,
        recording_id,
        start_date,
        start_time,
        num_records,
        record_duration_sec,
        signals,
        data_by_signal,
        data_signal_indices,
        annotations,
    })
}

/// Write a standard 16-bit EDF file from `[C, T]` physical samples (useful for testing & export).
pub fn write_edf_file(
    path: &Path,
    patient_id: &str,
    recording_id: &str,
    ch_names: &[String],
    physical_unit: PhysicalUnit,
    sfreq: f64,
    data_ct: &[f32],
) -> Result<(), IoError> {
    let c = ch_names.len();
    if c == 0 || data_ct.len() % c != 0 {
        return Err(IoError::EdfParse("invalid channel/data dimensions for EDF write".into()));
    }
    let t = data_ct.len() / c;
    let spr = sfreq.round() as usize;
    if spr == 0 || t % spr != 0 {
        return Err(IoError::EdfParse(format!(
            "T={} must be an exact multiple of 1-second record length spr={}",
            t, spr
        )));
    }
    let num_records = t / spr;
    let header_bytes = 256 + c * 256;

    let pad_ascii = |s: &str, w: usize| -> Vec<u8> {
        let mut b = vec![b' '; w];
        let src = s.as_bytes();
        let n = src.len().min(w);
        b[..n].copy_from_slice(&src[..n]);
        b
    };

    let mut out = Vec::with_capacity(header_bytes + c * t * 2);
    out.extend_from_slice(&pad_ascii("0", 8));
    out.extend_from_slice(&pad_ascii(patient_id, 80));
    out.extend_from_slice(&pad_ascii(recording_id, 80));
    out.extend_from_slice(&pad_ascii("01.01.26", 8));
    out.extend_from_slice(&pad_ascii("00.00.00", 8));
    out.extend_from_slice(&pad_ascii(&header_bytes.to_string(), 8));
    out.extend_from_slice(&pad_ascii("", 44));
    out.extend_from_slice(&pad_ascii(&num_records.to_string(), 8));
    out.extend_from_slice(&pad_ascii("1", 8));
    out.extend_from_slice(&pad_ascii(&c.to_string(), 4));

    // Per-channel physical min/max
    let mut phys_ranges = Vec::with_capacity(c);
    for ch in 0..c {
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

    for name in ch_names { out.extend_from_slice(&pad_ascii(name, 16)); }
    for _ in 0..c { out.extend_from_slice(&pad_ascii("AgAgCl", 80)); }
    for _ in 0..c { out.extend_from_slice(&pad_ascii(physical_unit.symbol(), 8)); }
    for &(mn, _) in &phys_ranges { out.extend_from_slice(&pad_ascii(&format!("{:.3}", mn), 8)); }
    for &(_, mx) in &phys_ranges { out.extend_from_slice(&pad_ascii(&format!("{:.3}", mx), 8)); }
    for _ in 0..c { out.extend_from_slice(&pad_ascii("-32768", 8)); }
    for _ in 0..c { out.extend_from_slice(&pad_ascii("32767", 8)); }
    for _ in 0..c { out.extend_from_slice(&pad_ascii("", 80)); }
    for _ in 0..c { out.extend_from_slice(&pad_ascii(&spr.to_string(), 8)); }
    for _ in 0..c { out.extend_from_slice(&pad_ascii("", 32)); }

    // Write interleaved data records
    for rec in 0..num_records {
        for ch in 0..c {
            let (mn, mx) = phys_ranges[ch];
            let scale = 65535.0 / (mx - mn);
            let base = ch * t + rec * spr;
            for s in 0..spr {
                let v = data_ct[base + s] as f64;
                let dig = (((v - mn) * scale - 32768.0).round() as i32).clamp(-32768, 32767) as i16;
                out.extend_from_slice(&dig.to_le_bytes());
            }
        }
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
    fn test_edf_roundtrip_with_unit_conversion() {
        let dir = std::env::temp_dir().join(format!("arena_edf_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sample.edf");

        let ch_names = vec!["EEG Fp1-REF".into(), "EEG Cz-REF".into(), "EEG O1-REF".into()];
        let sfreq = 200.0;
        let t = 600; // 3 seconds
        let mut raw_mv = vec![0.0f32; 3 * t];
        for ch in 0..3 {
            for i in 0..t {
                // 30 uV stored as 0.030 mV
                let sec = (i as f64) / sfreq;
                raw_mv[ch * t + i] = (0.030 * (2.0 * PI * 10.0 * sec + ch as f64).sin()) as f32;
            }
        }

        write_edf_file(&path, "S001", "rec1", &ch_names, PhysicalUnit::Millivolts, sfreq, &raw_mv).unwrap();
        let rec = read_edf_file(&path).unwrap();
        assert_eq!(rec.format, EdfFormat::Edf);
        assert_eq!(rec.num_records, 3);
        assert_eq!(rec.data_channel_names(), ch_names);

        let (uv, c, t_out, sf, unit) = rec.extract_uniform_uv(&[0, 1, 2]).unwrap();
        assert_eq!((c, t_out), (3, 600));
        assert_eq!(sf, 200.0);
        assert_eq!(unit, PhysicalUnit::Millivolts);
        // 0.030 mV -> 30.0 uV
        let max_uv = uv.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!((max_uv - 30.0).abs() < 0.05, "max_uv={max_uv}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
