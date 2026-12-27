use crate::error::CoreError;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// High-level classification of a channel encountered in raw EEG files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelKind {
    /// Canonical scalp EEG electrode (monopolar or bipolar EEG pair).
    Eeg,
    /// Mastoid / earlobe / nasion reference electrode (A1, A2, M1, M2, Nz).
    Reference,
    /// Electrooculography (EOG, HEOG, VEOG, LOC, ROC).
    Eog,
    /// Electrocardiography (ECG, EKG).
    Ecg,
    /// Electromyography (EMG, Chin, Leg).
    Emg,
    /// Stimulus / trigger / event / status / annotation marker channel.
    StimOrAnnotation,
    /// Other physiological / auxiliary sensor (RESP, SpO2, Photic, Temp, DC, Airflow).
    OtherAux,
    /// Unknown or unmapped channel (flagged loudly, NEVER silently dropped!).
    Unmapped,
}

/// Resolved canonical EEG channel with verified 3D coordinates and optional bipolar orientation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedChannel {
    /// Original index in the input recording channel list.
    pub raw_index: usize,
    /// Original raw label as stored in the file.
    pub raw_name: String,
    /// Canonical 10-10 / 10-5 name (e.g. "Fp1", "T7", "Fp1-F7").
    pub canonical_name: String,
    /// Whether this channel is a bipolar EEG derivation (e.g. "Fp1-F7").
    pub is_bipolar: bool,
    /// 6D spatial coordinate vector `[x, y, z, dx, dy, dz]`:
    /// - `[0..3]`: 3D scalp position (`+X` Right, `+Y` Anterior, `+Z` Superior, normalized radius ~1.0)
    /// - `[3..6]`: bipolar orientation vector (`p_anode - p_cathode`), or `[0, 0, 0]` for monopolar.
    pub coords6: [f32; 6],
}

/// Policy controlling how unmapped channels are handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelPolicy {
    /// Hard-error if ANY unmapped or duplicate EEG channel is detected (default).
    Strict,
    /// Allow auxiliary channels to be separated, fail only on duplicate canonical EEG or zero EEG,
    /// and record loud warnings for unmapped channels.
    WarnUnmapped,
}

/// Full audit report from resolving an input channel list.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelResolutionReport {
    pub input_count: usize,
    pub resolved_eeg: Vec<ResolvedChannel>,
    pub reference_channels: Vec<(usize, String, String)>,
    pub auxiliary_channels: Vec<(usize, String, ChannelKind)>,
    pub unmapped_channels: Vec<(usize, String)>,
    pub duplicate_canonical: Vec<(String, Vec<usize>)>,
    pub warnings: Vec<String>,
}

impl ChannelResolutionReport {
    /// Flattened 6D spatial coordinate buffer `[C * 6]` (`[x, y, z, dx, dy, dz]`).
    pub fn coords6_flat(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.resolved_eeg.len() * 6);
        for ch in &self.resolved_eeg {
            out.extend_from_slice(&ch.coords6);
        }
        out
    }

    pub fn canonical_names(&self) -> Vec<String> {
        self.resolved_eeg
            .iter()
            .map(|c| c.canonical_name.clone())
            .collect()
    }

    pub fn raw_indices(&self) -> Vec<usize> {
        self.resolved_eeg.iter().map(|c| c.raw_index).collect()
    }
}

/// Verified standard 10-20 / 10-10 scalp electrode table (`+X = Right, +Y = Anterior, +Z = Superior`).
/// Anchors for the 19 canonical 10-20 electrodes follow MNE `standard_1005` unit-sphere RAS positions.
/// All coordinates satisfy strict anatomical invariants:
/// - Odd indices (left hemisphere): `x < 0`
/// - Even indices (right hemisphere): `x > 0`
/// - Midline (`z` suffix): `|x| < 0.02`
/// - Anterior-posterior monotonicity: `y(Fp) > y(AF) > y(F) > y(FC) > y(C) > y(CP) > y(P) > y(PO) > y(O) > y(I)`
const STANDARD_1010_TABLE: &[(&str, [f32; 3])] = &[
    // Pre-frontal / Frontal pole (Fp)
    ("Fp1", [-0.29437, 0.83917, -0.06990]),
    ("Fpz", [0.00112, 0.88247, -0.01713]),
    ("Fp2", [0.29872, 0.84896, -0.07080]),
    // Anterior Frontal (AF)
    ("AF9", [-0.58500, 0.62500, -0.35000]),
    ("AF7", [-0.54840, 0.68572, -0.10590]),
    ("AF5", [-0.46000, 0.72000, 0.06000]),
    ("AF3", [-0.33701, 0.76837, 0.21227]),
    ("AF1", [-0.18472, 0.79904, 0.32752]),
    ("AFz", [0.00231, 0.80771, 0.35417]),
    ("AF2", [0.19820, 0.80302, 0.32764]),
    ("AF4", [0.35712, 0.77726, 0.21956]),
    ("AF6", [0.47000, 0.72500, 0.06000]),
    ("AF8", [0.55743, 0.69657, -0.10755]),
    ("AF10", [0.59500, 0.63000, -0.35000]),
    // Frontal (F)
    ("F9", [-0.70102, 0.41652, -0.49952]),
    ("F7", [-0.70263, 0.42474, -0.11420]),
    ("F5", [-0.64466, 0.48035, 0.16921]),
    ("F3", [-0.50244, 0.53111, 0.42192]),
    ("F1", [-0.27496, 0.56931, 0.60342]),
    ("Fz", [0.00312, 0.58512, 0.66462]),
    ("F2", [0.29514, 0.57602, 0.59540]),
    ("F4", [0.51836, 0.54305, 0.40814]),
    ("F6", [0.67914, 0.49830, 0.16367]),
    ("F8", [0.73043, 0.44422, -0.12000]),
    ("F10", [0.72150, 0.42200, -0.49950]),
    // Fronto-Temporal / Fronto-Central (FT / FC)
    ("FT9", [-0.81000, 0.14500, -0.47000]),
    ("FT7", [-0.80775, 0.14120, -0.11135]),
    ("FC5", [-0.77215, 0.18643, 0.24460]),
    ("FC3", [-0.60182, 0.22716, 0.55544]),
    ("FC1", [-0.34062, 0.26011, 0.79988]),
    ("FCz", [0.00376, 0.27390, 0.88668]),
    ("FC2", [0.34784, 0.26438, 0.78808]),
    ("FC4", [0.62293, 0.23723, 0.55630]),
    ("FC6", [0.79534, 0.19936, 0.24438]),
    ("FT8", [0.81815, 0.15417, -0.11330]),
    ("FT10", [0.82500, 0.15000, -0.47000]),
    // Temporal / Central (T / C)
    ("T9", [-0.84500, -0.16000, -0.45000]),
    ("T7", [-0.84161, -0.16019, -0.09346]), // Legacy 10-20: T3
    ("C5", [-0.80280, -0.13760, 0.29169]),
    ("C3", [-0.65358, -0.11632, 0.64358]),
    ("C1", [-0.36158, -0.09984, 0.89752]),
    ("Cz", [0.00401, -0.09167, 1.00244]),
    ("C2", [0.37672, -0.09624, 0.88412]),
    ("C4", [0.67118, -0.10900, 0.63580]),
    ("C6", [0.83456, -0.12776, 0.29208]),
    ("T8", [0.85080, -0.15020, -0.09490]), // Legacy 10-20: T4
    ("T10", [0.85500, -0.15000, -0.45000]),
    // Temporo-Parietal / Centro-Parietal (TP / CP)
    ("TP9", [-0.82500, -0.46000, -0.42000]),
    ("TP7", [-0.84830, -0.46022, -0.07056]),
    ("CP5", [-0.79592, -0.46551, 0.30949]),
    ("CP3", [-0.63556, -0.47009, 0.65624]),
    ("CP1", [-0.35513, -0.47292, 0.91315]),
    ("CPz", [0.00386, -0.47318, 0.99432]),
    ("CP2", [0.38384, -0.47073, 0.90695]),
    ("CP4", [0.66612, -0.46637, 0.65580]),
    ("CP6", [0.83322, -0.46101, 0.31206]),
    ("TP8", [0.85549, -0.45545, -0.07130]),
    ("TP10", [0.83500, -0.45500, -0.42000]),
    // Parietal (P)
    ("P9", [-0.71500, -0.73000, -0.37000]),
    ("P7", [-0.72434, -0.73453, -0.02487]), // Legacy 10-20: T5
    ("P5", [-0.67272, -0.76347, 0.28382]),
    ("P3", [-0.53007, -0.78788, 0.55940]),
    ("P1", [-0.28620, -0.80525, 0.75436]),
    ("Pz", [0.00325, -0.81115, 0.82615]),
    ("P2", [0.31919, -0.80485, 0.76716]),
    ("P4", [0.55667, -0.78560, 0.56561]),
    ("P6", [0.67888, -0.75904, 0.28090]),
    ("P8", [0.73056, -0.73068, -0.02540]), // Legacy 10-20: T6
    ("P10", [0.72000, -0.72500, -0.37000]),
    // Parieto-Occipital (PO)
    ("PO9", [-0.54500, -0.96000, -0.25000]),
    ("PO7", [-0.54824, -0.97565, 0.02792]),
    ("PO5", [-0.47000, -0.99500, 0.21000]),
    ("PO3", [-0.36515, -1.00853, 0.37167]),
    ("PO1", [-0.19000, -1.01800, 0.47000]),
    ("POz", [0.00216, -1.02178, 0.50608]),
    ("PO2", [0.19500, -1.01700, 0.47000]),
    ("PO4", [0.36782, -1.00849, 0.37398]),
    ("PO6", [0.47500, -0.99500, 0.21000]),
    ("PO8", [0.55667, -0.97625, 0.02730]),
    ("PO10", [0.55000, -0.96000, -0.25000]),
    // Occipital (O)
    ("O9", [-0.30000, -1.11000, -0.22000]),
    ("O1", [-0.29413, -1.12449, 0.08839]),
    ("Oz", [0.00108, -1.14892, 0.14657]),
    ("O2", [0.29843, -1.12156, 0.08800]),
    ("O10", [0.30500, -1.11000, -0.22000]),
    // Inion (I)
    ("I1", [-0.24000, -1.17000, -0.20000]),
    ("Iz", [0.00000, -1.19000, -0.18000]),
    ("I2", [0.24000, -1.17000, -0.20000]),
    // Cerebellar / extra clinical anchors
    ("CB1", [-0.42000, -1.04000, -0.26000]),
    ("CB2", [0.42000, -1.04000, -0.26000]),
    // Silverman true anterior temporal electrodes (clinical TUH / 10-20)
    ("T1", [-0.79000, 0.14000, -0.45000]),
    ("T2", [0.79000, 0.14000, -0.45000]),
];

/// Reference electrode names (classified as `ChannelKind::Reference`, never unmapped).
const REFERENCE_NAMES: &[(&str, &str)] = &[
    ("A1", "A1"),
    ("A2", "A2"),
    ("M1", "M1"),
    ("M2", "M2"),
    ("NZ", "Nz"),
    ("LPA", "LPA"),
    ("RPA", "RPA"),
    ("REF", "Ref"),
    ("CMS", "CMS"),
    ("DRL", "DRL"),
    ("GND", "GND"),
];

/// Legacy 10-20 -> Canonical 10-10 alias mapping.
fn map_legacy_alias(upper: &str) -> &str {
    match upper {
        "T3" => "T7",
        "T4" => "T8",
        "T5" => "P7",
        "T6" => "P8",
        "FP1" => "FP1",
        "FP2" => "FP2",
        "FPZ" => "FPZ",
        "CB1" => "CB1",
        "CB2" => "CB2",
        _ => upper,
    }
}

/// Strip common EEG channel prefixes ("EEG ", "EEG-", "EEG_", "POL ") and reference suffixes
/// ("-REF", "-LE", "-AR", "-AVG", "-CAR", "-M1", "-M2", "-A1", "-A2", trailing dots).
fn strip_decorators(raw: &str) -> String {
    let mut s = raw.trim().to_string();

    // Strip leading channel-type prefixes (case-insensitive)
    for prefix in &[
        "EEG ", "EEG-", "EEG_", "EEG.", "EEG:", "POL ", "POL-", "POL_", "POL:", "EDF:",
    ] {
        if s.len() > prefix.len()
            && s[..prefix.len()].eq_ignore_ascii_case(prefix)
        {
            s = s[prefix.len()..].trim().to_string();
            break;
        }
    }

    // Strip trailing dots (e.g. PhysioNet EEGMMIDB uses "Fc5.", "C3..", "Fp1.")
    while s.ends_with('.') {
        s.pop();
    }
    s = s.trim().to_string();

    // Strip known monopolar reference suffixes (case-insensitive)
    for suffix in &[
        "-REF", "_REF", " REF", "-LE", "_LE", "-AR", "_AR", "-AVG", "_AVG", "-CAR", "_CAR",
        "-M1", "-M2", "-A1", "-A2", "-A1A2", "-LINKED",
    ] {
        if s.len() > suffix.len()
            && s[s.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
        {
            s.truncate(s.len() - suffix.len());
            s = s.trim().to_string();
            break;
        }
    }

    // Strip trailing dots again if any preceded the suffix
    while s.ends_with('.') {
        s.pop();
    }
    s.trim().to_string()
}

/// Classify obvious non-EEG physiological / stimulus / annotation channels explicitly.
pub fn classify_auxiliary(raw: &str) -> Option<ChannelKind> {
    let u = raw.trim().to_ascii_uppercase();
    if u.is_empty() {
        return None;
    }
    let cleaned = strip_decorators(raw).to_ascii_uppercase();

    // Annotations / triggers / status
    if u.contains("ANNOTATION")
        || u.starts_with("STI")
        || u.starts_with("TRIG")
        || u == "STATUS"
        || cleaned == "STATUS"
        || u == "EVENT"
        || u == "EVENTS"
        || u == "MARKER"
        || u == "MARKERS"
        || u.starts_with("EVENT ")
        || u.starts_with("SYNC")
        || u == "FEEDBACKEVENT"
    {
        return Some(ChannelKind::StimOrAnnotation);
    }

    // EOG
    if u.contains("EOG")
        || u == "LOC"
        || u == "ROC"
        || cleaned == "LOC"
        || cleaned == "ROC"
        || u.starts_with("LOC-")
        || u.starts_with("ROC-")
        || cleaned == "ROC-LOC"
        || cleaned == "LOC-ROC"
        || u == "E1"
        || u == "E2"
        || u == "EOG1"
        || u == "EOG2"
        || cleaned == "LEFTEYE"
        || cleaned == "RIGHTEYE"
        || cleaned == "HEOL"
        || cleaned == "HEOR"
        || matches!(cleaned.as_str(), "LO1" | "LO2" | "IO1" | "IO2" | "SO1" | "SO2")
        || u.starts_with("HEOG")
        || u.starts_with("VEOG")
        || u.starts_with("EYE")
    {
        return Some(ChannelKind::Eog);
    }

    // ECG / EKG
    if u.contains("ECG")
        || u.contains("EKG")
        || u == "HEART"
        || (u.starts_with("HR") && u.len() <= 3)
    {
        return Some(ChannelKind::Ecg);
    }

    // EMG
    if u.contains("EMG")
        || u.contains("CHIN")
        || u.contains("SUBMENTAL")
        || u.starts_with("LEG")
        || u.starts_with("TIB")
        || matches!(cleaned.as_str(), "DX1-DX2" | "SX1-SX2")
    {
        return Some(ChannelKind::Emg);
    }

    // Numbered unused clinical auxiliary channels in TUH (e.g. "EEG 26-REF".."EEG 128-REF"),
    // NOT opaque montage channels like BCIC IV 2a "EEG-0".."EEG-16".
    if !cleaned.is_empty() && cleaned.chars().all(|c| c.is_ascii_digit()) {
        if let Ok(n) = cleaned.parse::<u32>() {
            if n >= 20 {
                return Some(ChannelKind::OtherAux);
            }
        }
    }

    // Other clinical / PSG / auxiliary channels
    if u.contains("RESP")
        || u.contains("SPO2")
        || u.contains("SAO2")
        || u.contains("PHOTIC")
        || u == "PHO"
        || u.starts_with("IBI")
        || u.starts_with("BURST")
        || u.starts_with("SUPPR")
        || u.starts_with("AIRFLOW")
        || u.starts_with("FLOW")
        || u.starts_with("THOR")
        || u.starts_with("ABDO")
        || u.starts_with("SNORE")
        || u.starts_with("TEMP")
        || (u.starts_with("DC") && u[2..].chars().all(|c| c.is_ascii_digit()))
        || u.starts_with("EXG")
        || u.starts_with("BIP")
        || u.starts_with("MISC")
        || u.starts_with("AUX")
        || u.starts_with("ACC")
        || u.starts_with("GYRO")
        || u.starts_with("GSR")
        || u.starts_with("PPG")
        || u.starts_with("PLETH")
        || u.starts_with("PULSE")
        || u == "RATE"
        || u == "POS"
        || u == "POSITION"
        || u == "POSIZIONE"
        || u == "ORONASAL"
        || u == "NASAL"
        || u == "SUM"
        || u == "SOUND"
        || u == "MIC"
        || u == "STAT"
        || u == "OX STATUS"
        || u == "TERMISTORE"
        || u == "FLUSSO"
        || u == "TORACE"
        || u == "ADDOME"
        || u == "ADDDOME"
        || u == "RIBCAGE"
        || u == "ABDOMEN"
        || u == "BODYPOS"
        || u == "SUBMENTAL"
        || u == "ORO-NASAL"
    {
        return Some(ChannelKind::OtherAux);
    }

    None
}

/// Build lookup map (UPPERCASE -> (CanonicalName, [x, y, z])).
fn build_table() -> HashMap<String, (&'static str, [f32; 3])> {
    let mut map = HashMap::with_capacity(STANDARD_1010_TABLE.len() + 8);
    for &(name, xyz) in STANDARD_1010_TABLE {
        map.insert(name.to_ascii_uppercase(), (name, xyz));
    }
    map
}

/// Resolve a single 10-5 intermediate electrode name by interpolating between its canonical
/// 10-10 anterior/posterior and lateral neighbors on the scalp surface.
fn resolve_1005_interpolated(
    upper: &str,
    table: &HashMap<String, (&'static str, [f32; 3])>,
) -> Option<(String, [f32; 3])> {
    // Handle half-step lateral suffix 'H' (e.g., FFC1H, CCP3H, AFp3h, F1h, C2h)
    let (base, is_half_lat) = if upper.ends_with('H') && upper.len() >= 3 {
        (&upper[..upper.len() - 1], true)
    } else {
        (upper, false)
    };

    // Split alphabetical row prefix and lateral suffix (digits or 'Z')
    let split_at = base
        .find(|c: char| c.is_ascii_digit() || c == 'Z')
        .unwrap_or(base.len());
    if split_at == 0 || split_at == base.len() {
        return None;
    }
    let row = &base[..split_at];
    let col = &base[split_at..];

    // Validate col is either "Z" or an integer in 1..=10
    let col_num: Option<u8> = if col == "Z" {
        None
    } else {
        let n: u8 = col.parse().ok()?;
        if !(1..=10).contains(&n) {
            return None;
        }
        Some(n)
    };

    // Map 10-5 intermediate rows to their (anterior_1010_row, posterior_1010_row) pair
    let row_pair: (&str, &str) = match row {
        "AFP" => ("FP", "AF"),
        "AFF" => ("AF", "F"),
        "FFT" => ("F", "FT"),
        "FFC" => ("F", "FC"),
        "FTT" => ("FT", "T"),
        "FCC" | "CFC" => ("FC", "C"),
        "TTP" => ("T", "TP"),
        "CCP" => ("C", "CP"),
        "TPP" => ("TP", "P"),
        "CPP" => ("CP", "P"),
        "PPO" => ("P", "PO"),
        "POO" => ("PO", "O"),
        "OI" => ("O", "I"),
        // Standard 10-10 row with 'h' half-lateral step (e.g. F1h, C3h, P4h)
        "FP" | "AF" | "F" | "FT" | "FC" | "T" | "C" | "TP" | "CP" | "P" | "PO" | "O" | "I"
            if is_half_lat =>
        {
            (row, row)
        }
        _ => return None,
    };

    // Helper to look up a (row, col_label) with fallback for lateral temporal rows (FT/T/TP -> FC/C/CP)
    // and lateral interpolation on sparse rows (FP, O, I) so full 128-ch 10-5 caps (HGD, MigraineDB,
    // OpenBMI, BCIC-IV-1) resolve 100% of scalp channels with valid RAS coordinates.
    let lookup_exact = |r: &str, c_str: &str| -> Option<[f32; 3]> {
        let key = format!("{}{}", r, c_str);
        if let Some(&(_, p)) = table.get(&key) {
            return Some(p);
        }
        // Temporal rows use 7/8/9/10 while central rows use 1..6/Z
        let alt_r = match r {
            "FT" => "FC",
            "FC" => "FT",
            "T" => "C",
            "C" => "T",
            "TP" => "CP",
            "CP" => "TP",
            _ => return None,
        };
        table.get(&format!("{}{}", alt_r, c_str)).map(|&(_, p)| p)
    };

    let lookup_rc = |r: &str, c_str: &str| -> Option<[f32; 3]> {
        if let Some(p) = lookup_exact(r, c_str) {
            return Some(p);
        }
        let n: u8 = c_str.parse().ok()?;
        let parity = n % 2;
        let mut lo_p: Option<(u8, [f32; 3])> = None;
        let mut hi_p: Option<(u8, [f32; 3])> = None;
        if let Some(pz) = lookup_exact(r, "Z") {
            lo_p = Some((0, pz));
        }
        for k in (1..=10).filter(|k| k % 2 == parity) {
            if let Some(pk) = lookup_exact(r, &k.to_string()) {
                if k < n {
                    lo_p = Some((k, pk));
                } else if k > n && hi_p.is_none() {
                    hi_p = Some((k, pk));
                }
            }
        }
        if let (Some((k1, p1)), Some((k2, p2))) = (lo_p, hi_p) {
            let w = ((n - k1) as f32) / ((k2 - k1) as f32);
            return Some([
                p1[0] * (1.0 - w) + p2[0] * w,
                p1[1] * (1.0 - w) + p2[1] * w,
                p1[2] * (1.0 - w) + p2[2] * w,
            ]);
        }
        let adj_r = match r {
            "FP" => Some("AF"),
            "O" => Some("PO"),
            "I" => Some("O"),
            _ => None,
        }?;
        lookup_exact(adj_r, c_str)
    };

    // Resolve lateral position for a given 10-10 row
    let eval_row = |r: &str| -> Option<[f32; 3]> {
        if !is_half_lat {
            if let Some(p) = lookup_rc(r, col) {
                return Some(p);
            }
            // Interpolate missing even/odd intermediate number on 10-10 row (e.g. Fp3 between Fp1 & AF7)
            if let Some(n) = col_num {
                let c_inner = if n <= 2 { "Z".to_string() } else { format!("{}", n - 2) };
                let c_outer = format!("{}", n + 2);
                if let (Some(p1), Some(p2)) = (lookup_rc(r, &c_inner), lookup_rc(r, &c_outer)) {
                    return Some([
                        0.5 * (p1[0] + p2[0]),
                        0.5 * (p1[1] + p2[1]),
                        0.5 * (p1[2] + p2[2]),
                    ]);
                }
            }
            return None;
        }

        // Half-step lateral ('h'): halfway between n and inner neighbor (n-2 or Z)
        let n = col_num?;
        let p_outer = lookup_rc(r, &format!("{}", n))?;
        let inner_lbl = if n <= 2 {
            "Z".to_string()
        } else {
            format!("{}", n - 2)
        };
        let p_inner = lookup_rc(r, &inner_lbl)?;
        Some([
            0.5 * (p_inner[0] + p_outer[0]),
            0.5 * (p_inner[1] + p_outer[1]),
            0.5 * (p_inner[2] + p_outer[2]),
        ])
    };

    let p_ant = eval_row(row_pair.0)?;
    let p_post = eval_row(row_pair.1)?;
    // Average and gently re-project onto average scalp radius of the two anchors
    let mid = [
        0.5 * (p_ant[0] + p_post[0]),
        0.5 * (p_ant[1] + p_post[1]),
        0.5 * (p_ant[2] + p_post[2]),
    ];
    let r_ant = (p_ant[0] * p_ant[0] + p_ant[1] * p_ant[1] + p_ant[2] * p_ant[2]).sqrt();
    let r_post = (p_post[0] * p_post[0] + p_post[1] * p_post[1] + p_post[2] * p_post[2]).sqrt();
    let r_mid = (mid[0] * mid[0] + mid[1] * mid[1] + mid[2] * mid[2]).sqrt().max(1e-6);
    let r_target = 0.5 * (r_ant + r_post);
    let scale = r_target / r_mid;
    let proj = [mid[0] * scale, mid[1] * scale, mid[2] * scale];

    // Canonical casing: uppercase row letters except "Fp"/"AFp", lowercase 'z'/'h'
    let canon_row = match row {
        "FP" => "Fp",
        "AFP" => "AFp",
        other => other,
    };
    let canon_col = if col == "Z" { "z" } else { col };
    let canon_h = if is_half_lat { "h" } else { "" };
    Some((format!("{}{}{}", canon_row, canon_col, canon_h), proj))
}

/// Resolve a single monopolar electrode token (after stripping prefixes/suffixes).
fn resolve_single_electrode(
    token: &str,
    table: &HashMap<String, (&'static str, [f32; 3])>,
) -> Option<(String, [f32; 3])> {
    let upper = token.trim().to_ascii_uppercase();
    let mapped = map_legacy_alias(&upper);
    if let Some(&(canon, xyz)) = table.get(mapped) {
        return Some((canon.to_string(), xyz));
    }
    resolve_1005_interpolated(mapped, table)
}

/// Strict 10-5 / 10-20 / 10-10 EEG channel resolver.
///
/// Handles raw prefixes (`EEG-Fz`, `EEG Fz-Ref`, `Fc5.`), legacy aliases (`T3->T7`, `T4->T8`,
/// `T5->P7`, `T6->P8`), bipolar derivations (`Fp1-F7`, `EEG F3-C3`), explicit auxiliary separation
/// (`EOG`, `ECG`, `EMG`, `STIM`, `EDF Annotations`), and optional custom channel rename map
/// (e.g., for opaque dataset montages like `EEG-0` -> `FC3`).
///
/// Under `ChannelPolicy::Strict`, hard-fails if ANY non-auxiliary channel goes unmapped or if
/// duplicate canonical EEG channels occur — eliminating silent channel-drop bugs!
pub fn resolve_channels(
    raw_names: &[String],
    custom_rename: Option<&BTreeMap<String, String>>,
    policy: ChannelPolicy,
) -> Result<ChannelResolutionReport, CoreError> {
    let table = build_table();
    let mut resolved_eeg = Vec::new();
    let mut reference_channels = Vec::new();
    let mut auxiliary_channels = Vec::new();
    let mut unmapped_channels = Vec::new();
    let mut warnings = Vec::new();
    let mut seen_canonical: BTreeMap<String, Vec<usize>> = BTreeMap::new();

    for (idx, raw) in raw_names.iter().enumerate() {
        // Apply user-supplied explicit rename map first (exact match)
        let effective = custom_rename
            .and_then(|m| m.get(raw))
            .map(|s| s.as_str())
            .unwrap_or(raw.as_str());

        // Check auxiliary channels first (EOG, ECG, EMG, STIM, EDF Annotations, etc.)
        if let Some(aux_kind) = classify_auxiliary(effective) {
            auxiliary_channels.push((idx, raw.clone(), aux_kind));
            continue;
        }

        let cleaned = strip_decorators(effective);
        let cleaned_upper = cleaned.to_ascii_uppercase();

        // Check reference electrodes (A1/A2/M1/M2/Nz/Ref)
        if let Some(&(_, canon_ref)) = REFERENCE_NAMES
            .iter()
            .find(|&&(k, _)| k == cleaned_upper)
        {
            reference_channels.push((idx, raw.clone(), canon_ref.to_string()));
            continue;
        }

        // Try direct monopolar resolution
        if let Some((canon, xyz)) = resolve_single_electrode(&cleaned, &table) {
            seen_canonical.entry(canon.clone()).or_default().push(idx);
            resolved_eeg.push(ResolvedChannel {
                raw_index: idx,
                raw_name: raw.clone(),
                canonical_name: canon,
                is_bipolar: false,
                coords6: [xyz[0], xyz[1], xyz[2], 0.0, 0.0, 0.0],
            });
            continue;
        }

        // Try bipolar EEG derivation (e.g., "FP1-F7", "F3-C3", "T3-T5")
        if let Some((lhs, rhs)) = cleaned.split_once('-') {
            let lhs = lhs.trim();
            let rhs = rhs.trim();
            if let (Some((c1, p1)), Some((c2, p2))) = (
                resolve_single_electrode(lhs, &table),
                resolve_single_electrode(rhs, &table),
            ) {
                let canon = format!("{}-{}", c1, c2);
                let mid = [
                    0.5 * (p1[0] + p2[0]),
                    0.5 * (p1[1] + p2[1]),
                    0.5 * (p1[2] + p2[2]),
                ];
                let diff = [p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2]];
                seen_canonical.entry(canon.clone()).or_default().push(idx);
                resolved_eeg.push(ResolvedChannel {
                    raw_index: idx,
                    raw_name: raw.clone(),
                    canonical_name: canon,
                    is_bipolar: true,
                    coords6: [mid[0], mid[1], mid[2], diff[0], diff[1], diff[2]],
                });
                continue;
            }
            // Monopolar channel referencing a mastoid/earlobe written like "Fp1-M2" or "C4-A1"
            let rhs_up = rhs.to_ascii_uppercase();
            if REFERENCE_NAMES.iter().any(|&(k, _)| k == rhs_up) {
                if let Some((canon, xyz)) = resolve_single_electrode(lhs, &table) {
                    seen_canonical.entry(canon.clone()).or_default().push(idx);
                    resolved_eeg.push(ResolvedChannel {
                        raw_index: idx,
                        raw_name: raw.clone(),
                        canonical_name: canon,
                        is_bipolar: false,
                        coords6: [xyz[0], xyz[1], xyz[2], 0.0, 0.0, 0.0],
                    });
                    continue;
                }
            }
        }

        // Unmapped! Never silently drop.
        unmapped_channels.push((idx, raw.clone()));
        warnings.push(format!(
            "Unmapped channel at index {}: '{}' (cleaned: '{}')",
            idx, raw, cleaned
        ));
    }

    let duplicate_canonical: Vec<(String, Vec<usize>)> = seen_canonical
        .into_iter()
        .filter(|(_, idxs)| idxs.len() > 1)
        .collect();
    for (name, idxs) in &duplicate_canonical {
        warnings.push(format!(
            "Duplicate canonical EEG channel '{}' mapped from indices {:?}",
            name, idxs
        ));
    }

    if resolved_eeg.is_empty() {
        return Err(CoreError::NoEegChannels);
    }

    if !duplicate_canonical.is_empty()
        || (policy == ChannelPolicy::Strict && !unmapped_channels.is_empty())
    {
        return Err(CoreError::ChannelResolutionFailed {
            unmapped: unmapped_channels.iter().map(|(_, n)| n.clone()).collect(),
            duplicates: duplicate_canonical.iter().map(|(n, _)| n.clone()).collect(),
        });
    }

    Ok(ChannelResolutionReport {
        input_count: raw_names.len(),
        resolved_eeg,
        reference_channels,
        auxiliary_channels,
        unmapped_channels,
        duplicate_canonical,
        warnings,
    })
}

/// Standard channel montage subset selector (superseding EEG-Arena v0.2.1 `channel_system`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelSystem {
    /// Keep all resolved canonical scalp EEG channels (parity with upstream v0.2.1 `channel_system="all"`).
    All,
    /// Canonical 19-channel International 10-20 clinical montage.
    Canonical19,
    /// Standard 10-20 montage (canonical 19 + Fpz/Oz).
    Standard1020,
    /// Standard 10-10 montage (all channels in `STANDARD_1010_TABLE`).
    Standard1010,
    /// Full 10-5 montage (all resolved 10-10 + interpolated 10-5 channels).
    Standard1005,
    /// Explicit ordered subset of canonical channel names.
    Custom(Vec<String>),
}

/// Canonical 19-channel 10-20 electrode set (canonical 10-10 names: T7/T8/P7/P8).
pub const CANONICAL_19_NAMES: [&str; 19] = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz",
    "P4", "P8", "O1", "O2",
];

/// Filter resolved EEG channels according to a requested `ChannelSystem`.
pub fn select_channel_system(
    report: &ChannelResolutionReport,
    system: &ChannelSystem,
) -> Vec<ResolvedChannel> {
    match system {
        ChannelSystem::All | ChannelSystem::Standard1005 => report.resolved_eeg.clone(),
        ChannelSystem::Canonical19 => report
            .resolved_eeg
            .iter()
            .filter(|ch| CANONICAL_19_NAMES.contains(&ch.canonical_name.as_str()))
            .cloned()
            .collect(),
        ChannelSystem::Standard1020 => report
            .resolved_eeg
            .iter()
            .filter(|ch| {
                CANONICAL_19_NAMES.contains(&ch.canonical_name.as_str())
                    || matches!(ch.canonical_name.as_str(), "Fpz" | "Oz")
            })
            .cloned()
            .collect(),
        ChannelSystem::Standard1010 => {
            let table = build_table();
            report
                .resolved_eeg
                .iter()
                .filter(|ch| table.contains_key(&ch.canonical_name.to_ascii_uppercase()))
                .cloned()
                .collect()
        }
        ChannelSystem::Custom(wanted) => {
            let mut out = Vec::new();
            for w in wanted {
                let w_up = map_legacy_alias(&w.trim().to_ascii_uppercase()).to_string();
                if let Some(found) = report
                    .resolved_eeg
                    .iter()
                    .find(|ch| ch.canonical_name.eq_ignore_ascii_case(&w_up))
                {
                    out.push(found.clone());
                }
            }
            out
        }
    }
}

/// Canonical 22-channel positional order for BCIC IV 2a raw GDF files (where raw GDF headers
/// store duplicate `"EEG"` labels at indices 1..6, 8, 10, 12..18, 20..21).
/// Verified against official `desc_2a.pdf`: idx 19 (`EEG-Pz`) = `Pz`, idx 20 = `P2`, idx 21 = `POz`.
pub const BCIC_IV_2A_POSITIONAL_22: [&str; 22] = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "CP3",
    "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
];

/// Verified BCIC IV 2a standard 22-channel montage rename map (mapping raw GDF labels
/// `EEG-Fz`, `EEG-0`..`EEG-16`, `EEG-C3`, `EEG-Cz`, `EEG-C4`, `EEG-Pz` -> canonical 10-10 names).
pub fn bcic_iv_2a_channel_map() -> BTreeMap<String, String> {
    let pairs = [
        ("EEG-Fz", "Fz"),
        ("EEG-0", "FC3"),
        ("EEG-1", "FC1"),
        ("EEG-2", "FCz"),
        ("EEG-3", "FC2"),
        ("EEG-4", "FC4"),
        ("EEG-5", "C5"),
        ("EEG-C3", "C3"),
        ("EEG-6", "C1"),
        ("EEG-Cz", "Cz"),
        ("EEG-7", "C2"),
        ("EEG-C4", "C4"),
        ("EEG-8", "C6"),
        ("EEG-9", "CP3"),
        ("EEG-10", "CP1"),
        ("EEG-11", "CPz"),
        ("EEG-12", "CP2"),
        ("EEG-13", "CP4"),
        ("EEG-14", "P1"),
        ("EEG-Pz", "Pz"),
        ("EEG-15", "P2"),
        ("EEG-16", "POz"),
    ];
    pairs
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_anatomical_coordinate_invariants() {
        let table = build_table();
        // 1. Left/Right/Midline X-sign invariant for every single 10-10 electrode!
        for &(name, xyz) in STANDARD_1010_TABLE {
            if name.ends_with('z') {
                assert!(
                    xyz[0].abs() < 0.02,
                    "Midline {} has non-zero x={}",
                    name,
                    xyz[0]
                );
            } else {
                let digits: String = name.chars().filter(|c| c.is_ascii_digit()).collect();
                let n: u32 = digits.parse().unwrap();
                if n % 2 == 1 {
                    assert!(xyz[0] < -0.1, "Left channel {} must have x < 0, got {}", name, xyz[0]);
                } else {
                    assert!(xyz[0] > 0.1, "Right channel {} must have x > 0, got {}", name, xyz[0]);
                }
            }
        }

        // 2. Anterior-posterior monotonicity along midline + explicit audit coordinate assertions
        let midline = ["Fpz", "AFz", "Fz", "FCz", "Cz", "CPz", "Pz", "POz", "Oz", "Iz"];
        for w in midline.windows(2) {
            let y_ant = table[&w[0].to_ascii_uppercase()].1[1];
            let y_post = table[&w[1].to_ascii_uppercase()].1[1];
            assert!(
                y_ant > y_post,
                "AP order violated: {} (y={}) should be anterior to {} (y={})",
                w[0], y_ant, w[1], y_post
            );
        }
        // Explicit P0-13 sanity checks (RAS: Left=-X, Anterior=+Y, Superior=+Z)
        assert!(table["C3"].1[0] < 0.0 && table["C4"].1[0] > 0.0);
        assert!(table["FP1"].1[0] < 0.0 && table["FP2"].1[0] > 0.0);
        assert!(table["OZ"].1[1] < table["CZ"].1[1] && table["CZ"].1[1] < table["FPZ"].1[1]);
        assert!(table["CZ"].1[2] > table["OZ"].1[2]);

        // Verify BCIC IV 2a map preserves exact Pz/P2/POz order (kills P0-2 triple-channel swap!)
        let bcic_map = bcic_iv_2a_channel_map();
        assert_eq!(bcic_map["EEG-Pz"], "Pz");
        assert_eq!(bcic_map["EEG-15"], "P2");
        assert_eq!(bcic_map["EEG-16"], "POz");
    }

    #[test]
    fn test_messy_clinical_names_and_legacy_aliases() {
        let raw: Vec<String> = vec![
            "EEG Fp1-REF",
            "EEG-Fz",
            "EEG T3-LE",
            "T4.",
            "EEG T5-AR",
            "T6",
            "C3..",
            "Cz-A1",
            "EEG FP1-F7",
            "FFC1h",
            "CCP4h",
            "EOG-left",
            "ECG",
            "EDF Annotations",
            "A1",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let rep = resolve_channels(&raw, None, ChannelPolicy::Strict).unwrap();
        let names = rep.canonical_names();
        assert_eq!(
            names,
            vec!["Fp1", "Fz", "T7", "T8", "P7", "P8", "C3", "Cz", "Fp1-F7", "FFC1h", "CCP4h"]
        );
        assert_eq!(rep.auxiliary_channels.len(), 3);
        assert_eq!(rep.reference_channels.len(), 1);
        assert!(rep.unmapped_channels.is_empty());
        // Bipolar channel must have non-zero orientation vector
        let bip = &rep.resolved_eeg[8];
        assert!(bip.is_bipolar);
        assert!(bip.coords6[3].abs() + bip.coords6[4].abs() > 0.1);
    }

    #[test]
    fn test_bcic_iv_2a_strict_catches_silent_drop_and_map_fixes_it() {
        let raw_bcic: Vec<String> = vec![
            "EEG-Fz", "EEG-0", "EEG-1", "EEG-2", "EEG-3", "EEG-4", "EEG-5", "EEG-C3",
            "EEG-6", "EEG-Cz", "EEG-7", "EEG-C4", "EEG-8", "EEG-9", "EEG-10", "EEG-11",
            "EEG-12", "EEG-13", "EEG-14", "EEG-Pz", "EEG-15", "EEG-16",
            "EOG-left", "EOG-central", "EOG-right",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        // Without montage map, Strict MUST fail loudly instead of silently keeping only 5/22!
        let err = resolve_channels(&raw_bcic, None, ChannelPolicy::Strict).unwrap_err();
        assert!(err.to_string().contains("EEG-0"));

        // With explicit BCIC IV 2a map, all 22 EEG channels + 3 EOG resolve cleanly!
        let map = bcic_iv_2a_channel_map();
        let rep = resolve_channels(&raw_bcic, Some(&map), ChannelPolicy::Strict).unwrap();
        assert_eq!(rep.resolved_eeg.len(), 22);
        assert_eq!(rep.auxiliary_channels.len(), 3);
    }

    #[test]
    fn test_full_1005_high_density_caps_resolve_zero_drops() {
        // BCIC IV 1 (59ch incl. CFC7/8, CCP7/8)
        let bcic1: Vec<String> = [
            "AF3", "AF4", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "FC5", "FC3", "FC1", "FCz",
            "FC2", "FC4", "FC6", "CFC7", "CFC5", "CFC3", "CFC1", "CFC2", "CFC4", "CFC6", "CFC8",
            "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8", "CCP7", "CCP5", "CCP3", "CCP1",
            "CCP2", "CCP4", "CCP6", "CCP8", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "P5",
            "P3", "P1", "Pz", "P2", "P4", "P6", "PO1", "PO2", "O1", "O2",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let rep1 = resolve_channels(&bcic1, None, ChannelPolicy::Strict).unwrap();
        assert_eq!(rep1.resolved_eeg.len(), 59);

        // HighGammaDataset (128ch = 126 EEG + M1/M2 reference)
        let hgd: Vec<String> = [
            "Fp1", "Fp2", "Fpz", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "M1",
            "T7", "C3", "Cz", "C4", "T8", "M2", "CP5", "CP1", "CP2", "CP6", "P7", "P3", "Pz", "P4",
            "P8", "POz", "O1", "Oz", "O2", "AF7", "AF3", "AF4", "AF8", "F5", "F1", "F2", "F6",
            "FC3", "FCz", "FC4", "C5", "C1", "C2", "C6", "CP3", "CPz", "CP4", "P5", "P1", "P2",
            "P6", "PO5", "PO3", "PO4", "PO6", "FT7", "FT8", "TP7", "TP8", "PO7", "PO8", "FT9",
            "FT10", "TPP9h", "TPP10h", "PO9", "PO10", "P9", "P10", "AFF1", "AFz", "AFF2", "FFC5h",
            "FFC3h", "FFC4h", "FFC6h", "FCC5h", "FCC3h", "FCC4h", "FCC6h", "CCP5h", "CCP3h",
            "CCP4h", "CCP6h", "CPP5h", "CPP3h", "CPP4h", "CPP6h", "PPO1", "PPO2", "I1", "Iz", "I2",
            "AFp3h", "AFp4h", "AFF5h", "AFF6h", "FFT7h", "FFC1h", "FFC2h", "FFT8h", "FTT9h",
            "FTT7h", "FCC1h", "FCC2h", "FTT8h", "FTT10h", "TTP7h", "CCP1h", "CCP2h", "TTP8h",
            "TPP7h", "CPP1h", "CPP2h", "TPP8h", "PPO9h", "PPO5h", "PPO6h", "PPO10h", "POO9h",
            "POO3h", "POO4h", "POO10h", "OI1h", "OI2h",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let rep_hgd = resolve_channels(&hgd, None, ChannelPolicy::Strict).unwrap();
        assert_eq!(rep_hgd.resolved_eeg.len(), 126);
        assert_eq!(rep_hgd.reference_channels.len(), 2);

        // MigraineDB (130ch = 128 EEG + M1/M2 reference)
        let mig: Vec<String> = [
            "Fp1", "AFp1", "AF7", "AF3", "AFF5h", "AFF1h", "F9", "F7", "F5", "F3", "F1", "FFT9h",
            "FFT7h", "FFC5h", "FFC3h", "FFC1h", "FT9", "FT7", "FC5", "FC3", "FC1", "FTT9h",
            "FTT7h", "FCC5h", "FCC3h", "FCC1h", "T7", "C5", "C3", "C1", "TTP7h", "CCP5h", "CCP3h",
            "CCP1h", "TP9", "TP7", "CP5", "CP3", "CP1", "CPz", "TPP7h", "CPP5h", "CPP3h", "CPP1h",
            "P9", "P7", "P5", "P3", "P1", "Pz", "PPO9h", "PPO5h", "PPO1h", "PO7", "PO3", "POz",
            "PO9", "POO9h", "O1", "POO1", "I1", "OI1h", "Oz", "Iz", "Fpz", "Fp2", "AFp2", "AFz",
            "AF4", "AF8", "AFF2h", "AFF6h", "Fz", "F2", "F4", "F6", "F8", "F10", "FFC2h", "FFC4h",
            "FFC6h", "FFT8h", "FFT10h", "FCz", "FC2", "FC4", "FC6", "FT8", "FT10", "FCC2h",
            "FCC4h", "FCC6h", "FTT8h", "FTT10h", "Cz", "C2", "C4", "C6", "T8", "CCP2h", "CCP4h",
            "CCP6h", "TTP8h", "CP2", "CP4", "CP6", "TP8", "TP10", "CPP2h", "CPP4h", "CPP6h",
            "TPP8h", "P2", "P4", "P6", "P8", "P10", "PPO2h", "PPO6h", "PPO10h", "PO4", "PO8",
            "PO10", "POO2", "O2", "POO10h", "OI2h", "I2", "M1", "M2",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let rep_mig = resolve_channels(&mig, None, ChannelPolicy::Strict).unwrap();
        assert_eq!(rep_mig.resolved_eeg.len(), 128);
        assert_eq!(rep_mig.reference_channels.len(), 2);
    }
}
