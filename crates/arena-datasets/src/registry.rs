use arena_core::{PhysicalUnit, TaskType};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProtocolTier {
    ProtocolI,
    Extended,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LineFreq {
    Hz50,
    Hz60,
}

impl LineFreq {
    #[inline]
    pub const fn hz(self) -> f64 {
        match self {
            LineFreq::Hz50 => 50.0,
            LineFreq::Hz60 => 60.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferencePolicy {
    /// Preserve recording reference as acquired (standard scalp EEG / clinical bipolar).
    AsRecorded,
    /// Mandatory Common Average Reference applied BEFORE filtering (kills 8,514x BioSemi floating spread).
    CommonAverageBeforeFilter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FormatFamily {
    Edf,
    EdfPlus,
    Bdf,
    GdfWithMatLabels,
    Mat5,
    BrainVisionOrEdf,
    Csv,
    NpyOrMat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpochStrategy {
    /// Fixed window `[tmin, tmax)` relative to point event onset.
    PointEvent,
    /// Non-overlapping sliding windows of exact width `tmax - tmin` inside long labeled intervals
    /// using inclusive tolerance `duration >= window_sec - 1e-6`.
    LongIntervalNonOverlapping,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskSpec {
    pub name: String,
    pub task_type: TaskType,
    pub num_classes: usize,
    pub strategy: EpochStrategy,
    /// Half-open window start relative to event onset (seconds).
    pub tmin_sec: f64,
    /// Half-open window end relative to event onset (seconds); exact length `T = round((tmax - tmin) * sfreq)`.
    pub tmax_sec: f64,
    /// Exact event description -> class index mapping (zero substring matching).
    pub event_map: BTreeMap<String, i32>,
    /// Canonical ordered class names (length `num_classes`).
    pub label_names: Vec<String>,
    /// Optional scientific warning (e.g. `<3` subjects infeasible for 5-fold CS).
    pub cs_warning: Option<String>,
}

impl TaskSpec {
    pub fn window_sec(&self) -> f64 {
        self.tmax_sec - self.tmin_sec
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetSpec {
    pub id: String,
    pub display_name: String,
    pub paradigm: String,
    pub tier: ProtocolTier,
    pub official_url: String,
    pub license_and_auth: String,
    pub format_family: FormatFamily,
    pub declared_unit: PhysicalUnit,
    pub line_freq: LineFreq,
    pub reference_policy: ReferencePolicy,
    /// Filter each discrete trial independently (eliminates 33s FIR bleed across trial boundaries).
    pub per_trial_filtering: bool,
    /// Automatically drop always-flat zero-variance channels (e.g. `figshare_stroke` dead channel).
    pub drop_flat_channels: bool,
    pub expected_channels: usize,
    pub expected_subjects: usize,
    pub native_sfreq_hz: f64,
    pub subject_id_strategy: String,
    pub upstream_bugs_fixed: Vec<String>,
    pub tasks: Vec<TaskSpec>,
}

impl DatasetSpec {
    pub fn find_task(&self, name: &str) -> Option<&TaskSpec> {
        self.tasks.iter().find(|t| t.name == name)
    }

    pub fn default_task(&self) -> &TaskSpec {
        &self.tasks[0]
    }
}

fn ev_map(pairs: &[(&str, i32)]) -> BTreeMap<String, i32> {
    pairs
        .iter()
        .map(|&(k, v)| (k.to_string(), v))
        .collect()
}

fn names(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

#[allow(clippy::too_many_arguments)]
fn task(
    name: &str,
    task_type: TaskType,
    strategy: EpochStrategy,
    tmin_sec: f64,
    tmax_sec: f64,
    pairs: &[(&str, i32)],
    label_names: &[&str],
    cs_warning: Option<&str>,
) -> TaskSpec {
    TaskSpec {
        name: name.to_string(),
        task_type,
        num_classes: label_names.len(),
        strategy,
        tmin_sec,
        tmax_sec,
        event_map: ev_map(pairs),
        label_names: names(label_names),
        cs_warning: cs_warning.map(|s| s.to_string()),
    }
}

/// Complete declarative catalog of ALL 25 EEG-Arena datasets (22 Protocol-I + 3 Extended = 68 tasks).
pub fn catalog() -> Vec<DatasetSpec> {
    vec![
        // 1. bcic_iv_1
        DatasetSpec {
            id: "bcic_iv_1".into(),
            display_name: "BCI Competition IV Dataset 1".into(),
            paradigm: "Motor Imagery".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://www.bbci.de/competition/iv/#dataset1".into(),
            license_and_auth: "Open (Academic Research / BBCI)".into(),
            format_family: FormatFamily::Mat5,
            declared_unit: PhysicalUnit::TenthMicrovolts,
            line_freq: LineFreq::Hz50,
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 59,
            expected_subjects: 7,
            native_sfreq_hz: 1000.0,
            subject_id_strategy: "Regex (ds1[a-g]) from BCICIV_calib_ds1*_1000Hz.mat".into(),
            upstream_bugs_fixed: names(&[
                "P0-3: Exact 0.1uV int16 -> uV conversion (kills 8.55e7x unit explosion)",
                "P1-2: Preserves all 59 scalp channels including CFC7/8 & CCP7/8",
                "P0-4: Explicit CS infeasibility warning for 2-subject left_foot subset (ds1a, ds1f)",
                "P0-9: Half-open [0.5, 2.5) exact T=400 @ 200Hz (zero trailing zeros)",
            ]),
            tasks: vec![
                task(
                    "motor_imagery_left_right_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    0.5,
                    2.5,
                    &[("left", 0), ("right", 1)],
                    &["left", "right"],
                    None,
                ),
                task(
                    "motor_imagery_left_foot_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    0.5,
                    2.5,
                    &[("left", 0), ("foot", 1)],
                    &["left", "foot"],
                    Some("Only 2 subjects (ds1a, ds1f) perform left-vs-foot MI; infeasible for 5-fold cross-subject (CS) splitting — exclude from CS or use within-subject/LOSO only."),
                ),
            ],
        },
        // 2. bcic_iv_2a
        DatasetSpec {
            id: "bcic_iv_2a".into(),
            display_name: "BCI Competition IV Dataset 2a".into(),
            paradigm: "Motor Imagery".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://www.bbci.de/competition/iv/#dataset2a".into(),
            license_and_auth: "Open (Academic Research / Graz BCI)".into(),
            format_family: FormatFamily::GdfWithMatLabels,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz50,
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 22,
            expected_subjects: 9,
            native_sfreq_hz: 250.0,
            subject_id_strategy: "Regex ^(A\\d{2}) grouping T+E sessions per subject".into(),
            upstream_bugs_fixed: names(&[
                "P0-2a: Pure non-mutating GDF code map (fixes A04T in-place cascade corruption)",
                "P0-2b: Schema-first 22-channel mapping BEFORE intersection (kills 22 -> 5 channel loss)",
                "P0-2c: Exact desc_2a.pdf electrode order EEG-Pz->Pz, EEG-15->P2, EEG-16->POz",
                "P0-9: Half-open [0.5, 2.5) exact T=400 @ 200Hz",
            ]),
            tasks: vec![
                task(
                    "motor_imagery_left_right_foot_tongue_4class",
                    TaskType::Multiclass,
                    EpochStrategy::PointEvent,
                    0.5,
                    2.5,
                    &[
                        ("Cue onset left (class 1)", 0),
                        ("Cue onset right (class 2)", 1),
                        ("Cue onset foot (class 3)", 2),
                        ("Cue onset tongue (class 4)", 3),
                    ],
                    &["left", "right", "foot", "tongue"],
                    None,
                ),
                task(
                    "motor_imagery_left_right_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    0.5,
                    2.5,
                    &[
                        ("Cue onset left (class 1)", 0),
                        ("Cue onset right (class 2)", 1),
                    ],
                    &["left", "right"],
                    None,
                ),
                task(
                    "motor_imagery_hand_vs_feet_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    0.5,
                    2.5,
                    &[
                        ("Cue onset left (class 1)", 0),
                        ("Cue onset right (class 2)", 0),
                        ("Cue onset foot (class 3)", 1),
                    ],
                    &["hand", "foot"],
                    None,
                ),
            ],
        },
        // 3. bcic_iv_2b
        DatasetSpec {
            id: "bcic_iv_2b".into(),
            display_name: "BCI Competition IV Dataset 2b".into(),
            paradigm: "Motor Imagery".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://www.bbci.de/competition/iv/#dataset2b".into(),
            license_and_auth: "Open (Academic Research / Graz BCI)".into(),
            format_family: FormatFamily::GdfWithMatLabels,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz50,
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 3,
            expected_subjects: 9,
            native_sfreq_hz: 250.0,
            subject_id_strategy: "Regex ^(B\\d{2}) grouping all 5 sessions (01T..05E) per subject".into(),
            upstream_bugs_fixed: names(&[
                "P0-1a: Exact GDF codes 769/770/783 (NEVER maps 781 feedback to left hand)",
                "P0-1b: Mandatory .mat classlabel loading for *E.gdf (kills 64.6% cue-vs-feedback fabrication)",
                "P0-1c: Zero silent session drops on B0102T/B0502T lacking EOG calibration blocks",
                "P0-9: Half-open [-0.5, 4.0) exact T=900 @ 200Hz",
            ]),
            tasks: vec![task(
                "motor_imagery_left_right_2class",
                TaskType::Binary,
                EpochStrategy::PointEvent,
                -0.5,
                4.0,
                &[
                    ("Cue onset left (class 1)", 0),
                    ("Cue onset right (class 2)", 1),
                ],
                &["left", "right"],
                None,
            )],
        },
        // 4. figshare_largemi
        DatasetSpec {
            id: "figshare_largemi".into(),
            display_name: "Kaya et al. (2018) Large Motor Imagery EEG Dataset".into(),
            paradigm: "Motor Imagery".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://doi.org/10.6084/m9.figshare.c.3917698".into(),
            license_and_auth: "Open (CC-BY 4.0 / Figshare)".into(),
            format_family: FormatFamily::Mat5,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz50,
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 19,
            expected_subjects: 13,
            native_sfreq_hz: 200.0,
            subject_id_strategy: "Regex (Subject[A-M]) case-insensitive".into(),
            upstream_bugs_fixed: names(&[
                "P0-3: Explicit uV .mat scaling (kills 3.63e6x unit explosion)",
                "P0-11: Clean tmax=1.0s framing on fingers_5class eliminating 2s inter-trial bleed",
                "P0-4: Subject-completeness check on 11class (only 8/13 subjects have 5F paradigm)",
                "P2-5: Removed dead zero-epoch FREEFORM passive state key",
            ]),
            tasks: vec![
                task(
                    "motor_imagery_left_right_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    0.0,
                    3.0,
                    &[
                        ("CLA: left hand MI", 0),
                        ("FREEFORM: left hand MI", 0),
                        ("HaLT: left hand MI", 0),
                        ("CLA: right hand MI", 1),
                        ("FREEFORM: right hand MI", 1),
                        ("HaLT: right hand MI", 1),
                    ],
                    &["left_hand", "right_hand"],
                    None,
                ),
                task(
                    "motor_imagery_left_right_passive_3class",
                    TaskType::Multiclass,
                    EpochStrategy::PointEvent,
                    0.0,
                    3.0,
                    &[
                        ("CLA: left hand MI", 0),
                        ("FREEFORM: left hand MI", 0),
                        ("HaLT: left hand MI", 0),
                        ("CLA: right hand MI", 1),
                        ("FREEFORM: right hand MI", 1),
                        ("HaLT: right hand MI", 1),
                        ("CLA: passive state", 2),
                        ("HaLT: passive state", 2),
                    ],
                    &["left_hand", "right_hand", "passive"],
                    None,
                ),
                task(
                    "motor_imagery_left_right_hand_leg_4class",
                    TaskType::Multiclass,
                    EpochStrategy::PointEvent,
                    0.0,
                    3.0,
                    &[
                        ("HaLT: left hand MI", 0),
                        ("HaLT: right hand MI", 1),
                        ("HaLT: left leg MI", 2),
                        ("HaLT: right leg MI", 3),
                    ],
                    &["left_hand", "right_hand", "left_leg", "right_leg"],
                    None,
                ),
                task(
                    "motor_imagery_hand_vs_leg_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    0.0,
                    3.0,
                    &[
                        ("HaLT: left hand MI", 0),
                        ("HaLT: right hand MI", 0),
                        ("HaLT: left leg MI", 1),
                        ("HaLT: right leg MI", 1),
                    ],
                    &["hand", "leg"],
                    None,
                ),
                task(
                    "motor_imagery_left_right_hand_leg_tongue_5class",
                    TaskType::Multiclass,
                    EpochStrategy::PointEvent,
                    0.0,
                    3.0,
                    &[
                        ("HaLT: left hand MI", 0),
                        ("HaLT: right hand MI", 1),
                        ("HaLT: left leg MI", 2),
                        ("HaLT: right leg MI", 3),
                        ("HaLT: tongue MI", 4),
                    ],
                    &["left_hand", "right_hand", "left_leg", "right_leg", "tongue"],
                    None,
                ),
                task(
                    "motor_imagery_fingers_5class",
                    TaskType::Multiclass,
                    EpochStrategy::PointEvent,
                    0.0,
                    1.0, // Clean 1.0s window eliminating 2.0s next-trial bleed!
                    &[
                        ("5F: thumb MI", 0),
                        ("5F: index finger MI", 1),
                        ("5F: middle finger MI", 2),
                        ("5F: ring finger MI", 3),
                        ("5F: pinkie MI", 4),
                    ],
                    &["thumb", "index", "middle", "ring", "pinkie"],
                    None,
                ),
                task(
                    "motor_imagery_with_rest_11class",
                    TaskType::Multiclass,
                    EpochStrategy::PointEvent,
                    0.0,
                    1.0, // Exact 200 samples @ 200Hz (avoids BIOT STFT <200 crash & 0.85s pad!)
                    &[
                        ("CLA: left hand MI", 0),
                        ("FREEFORM: left hand MI", 0),
                        ("HaLT: left hand MI", 0),
                        ("CLA: right hand MI", 1),
                        ("FREEFORM: right hand MI", 1),
                        ("HaLT: right hand MI", 1),
                        ("CLA: passive state", 2),
                        ("HaLT: passive state", 2),
                        ("HaLT: left leg MI", 3),
                        ("HaLT: tongue MI", 4),
                        ("HaLT: right leg MI", 5),
                        ("5F: thumb MI", 6),
                        ("5F: index finger MI", 7),
                        ("5F: middle finger MI", 8),
                        ("5F: ring finger MI", 9),
                        ("5F: pinkie MI", 10),
                    ],
                    &[
                        "left_hand", "right_hand", "passive", "left_leg", "tongue", "right_leg",
                        "thumb", "index", "middle", "ring", "pinkie",
                    ],
                    Some("Only 8/13 subjects completed the 5F paradigm; restrict CS folds to the 8 complete-paradigm subjects to avoid missing finger classes in val/test."),
                ),
            ],
        },
        // 5. figshare_meng2019
        DatasetSpec {
            id: "figshare_meng2019".into(),
            display_name: "Meng et al. (2019) Cursor Control MI Dataset".into(),
            paradigm: "Motor Imagery".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://doi.org/10.6084/m9.figshare.7910990".into(),
            license_and_auth: "Open (CC-BY 4.0 / Figshare)".into(),
            format_family: FormatFamily::Mat5,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz60, // US University of Minnesota!
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 62,
            expected_subjects: 42,
            native_sfreq_hz: 200.0,
            subject_id_strategy: "Split token 0 on '_' (canonical subject ID across Exp1/Exp2/Exp3)".into(),
            upstream_bugs_fixed: names(&[
                "P0-3: Explicit uV .mat scaling (kills 2.25e7x unit explosion)",
                "P1-1: US 60 Hz line frequency with Nyquist-safe guard (kills 49 Hz notch bug at 100 Hz)",
                "P1-2: Preserves all 62 scalp channels (kills 62 -> 58 silent drops)",
            ]),
            tasks: vec![
                task(
                    "cursor_control_minus_plus_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    1.5,
                    4.5,
                    &[("target cursor minus", 0), ("target cursor plus", 1)],
                    &["cursor_minus", "cursor_plus"],
                    None,
                ),
                task(
                    "cursor_control_minus_plus_rest_3class",
                    TaskType::Multiclass,
                    EpochStrategy::PointEvent,
                    1.5,
                    4.5,
                    &[
                        ("target cursor minus", 0),
                        ("target cursor plus", 1),
                        ("target rest", 2),
                    ],
                    &["cursor_minus", "cursor_plus", "rest"],
                    None,
                ),
                task(
                    "cursor_movement_detection_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    1.5,
                    4.5,
                    &[
                        ("target rest", 0),
                        ("target cursor minus", 1),
                        ("target cursor plus", 1),
                    ],
                    &["rest", "movement"],
                    None,
                ),
            ],
        },
        // 6. figshare_shudb
        DatasetSpec {
            id: "figshare_shudb".into(),
            display_name: "SHU Dataset (Shanghai University Motor Imagery)".into(),
            paradigm: "Motor Imagery".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://doi.org/10.6084/m9.figshare.19228725".into(),
            license_and_auth: "Open (CC-BY 4.0 / Figshare)".into(),
            format_family: FormatFamily::Edf,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz50,
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 30, // 30 scalp EEG (+ A1/A2 mastoid references)
            expected_subjects: 25,
            native_sfreq_hz: 250.0,
            subject_id_strategy: "Regex (sub-\\d{3}) canonical BIDS subject ID".into(),
            upstream_bugs_fixed: names(&[
                "P0-7a: Strict single-format discovery (.edf OR .mat, NEVER both!) + canonical stem dedup",
                "P0-7b: BLAKE3 exact + normalized dedup eliminating 52.6% duplicate bloat & 391 cross-subject dups",
                "P1-3: Uniform physical unit conversion eliminating 560x EDF-vs-MAT subject RMS mismatch",
            ]),
            tasks: vec![task(
                "motor_imagery_left_right_2class",
                TaskType::Binary,
                EpochStrategy::PointEvent,
                0.0,
                4.0,
                &[("left", 0), ("right", 1)],
                &["left", "right"],
                None,
            )],
        },
        // 7. figshare_stroke
        DatasetSpec {
            id: "figshare_stroke".into(),
            display_name: "Acute Stroke Patients Motor Imagery EEG Dataset".into(),
            paradigm: "Motor Imagery / Clinical".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://doi.org/10.6084/m9.figshare.21679035".into(),
            license_and_auth: "Open (CC-BY 4.0 / Figshare)".into(),
            format_family: FormatFamily::Edf,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz50,
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: true, // Drops always-flat channel causing 2,000/2,000 flat-ch NaNs!
            expected_channels: 29,
            expected_subjects: 49, // 50 listed, sub-04 == sub-05 quarantined!
            native_sfreq_hz: 500.0,
            subject_id_strategy: "Regex (sub-\\d{2}) with automatic duplicate-subject quarantine (sub-04==sub-05)".into(),
            upstream_bugs_fixed: names(&[
                "P0-7a: Automatic BLAKE3 quarantine of exact duplicate subjects sub-04 == sub-05",
                "P0-7b: Automatic always-flat zero-variance channel drop fixing 2,000/2,000 flat-channel NaNs",
                "P0-9: Half-open [1.0, 4.0) exact T=600 @ 200Hz",
            ]),
            tasks: vec![task(
                "motor_imagery_left_right_2class",
                TaskType::Binary,
                EpochStrategy::PointEvent,
                1.0,
                4.0,
                &[
                    ("Motor imagery beginning - Left hand", 0),
                    ("Motor imagery beginning - Right hand", 1),
                ],
                &["left_hand", "right_hand"],
                None,
            )],
        },
        // 8. kaggle_inria
        DatasetSpec {
            id: "kaggle_inria".into(),
            display_name: "Kaggle INRIA BCI Challenge @ NER 2015 (P300 Error Feedback)".into(),
            paradigm: "ERP / P300".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://www.kaggle.com/c/inria-bci-challenge".into(),
            license_and_auth: "Open (Kaggle Competition Rules / Registration)".into(),
            format_family: FormatFamily::Csv,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz50, // France (INRIA)
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 56,
            expected_subjects: 16,
            native_sfreq_hz: 200.0,
            subject_id_strategy: "Regex (S\\d{2}) from Data_SXX_SessYY.csv".into(),
            upstream_bugs_fixed: names(&[
                "P0-3: Explicit CSV uV scaling (kills 1.12e7x unit explosion)",
                "P0-9: Exact half-open [0.0, 1.0) T=200 @ 200Hz (kills 49.8% trailing fake zeros!)",
                "Strips repeated mid-file CSV header rows & normalizes P08 -> PO8",
            ]),
            tasks: vec![task(
                "p300_feedback_correctness_2class",
                TaskType::Binary,
                EpochStrategy::PointEvent,
                0.0,
                1.0,
                &[
                    ("wrong feedback to P300", 0),
                    ("good feedback to P300", 1),
                ],
                &["wrong_feedback", "good_feedback"],
                None,
            )],
        },
        // 9. other_faced
        DatasetSpec {
            id: "other_faced".into(),
            display_name: "FACED Finer-Grained Affective Computing EEG Dataset".into(),
            paradigm: "Emotion Recognition".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://www.synapse.org/#!Synapse:syn50614194".into(),
            license_and_auth: "Open (Synapse Free Registration / CC-BY)".into(),
            format_family: FormatFamily::NpyOrMat,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz50, // Tsinghua University, China
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: true, // Per-video independent filtering!
            drop_flat_channels: false,
            expected_channels: 30,
            expected_subjects: 123,
            native_sfreq_hz: 250.0,
            subject_id_strategy: "Regex (sub\\d{3}) with 123-subject completeness gate".into(),
            upstream_bugs_fixed: names(&[
                "P0-3: Explicit uV scaling (kills 1.416e8x worst-in-benchmark unit explosion)",
                "P0-11: Per-trial independent filtering eliminating 33s FIR bleed across cross_trial boundaries",
                "P0-9: Exact [0.0, 10.0) T=2000 @ 200Hz eliminating final-segment drops on every subject",
                "P0-12: Full 123-subject manifest check (prevents silent 28/123 truncation)",
            ]),
            tasks: vec![task(
                "emotion_recognition_9class",
                TaskType::Multiclass,
                EpochStrategy::LongIntervalNonOverlapping,
                0.0,
                10.0,
                &[
                    ("emotion_class_0", 0),
                    ("emotion_class_1", 1),
                    ("emotion_class_2", 2),
                    ("emotion_class_3", 3),
                    ("emotion_class_4", 4),
                    ("emotion_class_5", 5),
                    ("emotion_class_6", 6),
                    ("emotion_class_7", 7),
                    ("emotion_class_8", 8),
                ],
                &[
                    "anger", "disgust", "fear", "sadness", "neutral", "amusement", "inspiration",
                    "joy", "tenderness",
                ],
                None,
            )],
        },
        // 10. other_highgammadataset
        DatasetSpec {
            id: "other_highgammadataset".into(),
            display_name: "High-Gamma Dataset (Schirrmeister et al., 2017)".into(),
            paradigm: "Motor Imagery / Execution".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://gin.g-node.org/robintibor/high-gamma-dataset".into(),
            license_and_auth: "Open (CC-BY 4.0 / G-Node GIN)".into(),
            format_family: FormatFamily::BrainVisionOrEdf,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz50, // University of Freiburg, Germany
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 126, // 126 scalp EEG (+ M1/M2 reference)
            expected_subjects: 14,
            native_sfreq_hz: 500.0,
            subject_id_strategy: "Anchored integer regex ^(?:sub[_-]?)?(\\d+)(?:[^0-9]|$) (fixes Issue #1: 1 vs 10..14)".into(),
            upstream_bugs_fixed: names(&[
                "P0-6a: Exact integer subject parser fixing 6-subject collision ('1' merging '10'..'14')",
                "P0-6b: True 4th class 'rest' replacing phantom 0-epoch 'tongue' class",
                "P1-2: Preserves all 126 10-5 EEG channels (kills 128 -> 80 silent channel drops)",
            ]),
            tasks: vec![
                task(
                    "motor_imagery_left_right_feet_rest_4class",
                    TaskType::Multiclass,
                    EpochStrategy::PointEvent,
                    -0.5,
                    4.0,
                    &[
                        ("left_hand", 0),
                        ("right_hand", 1),
                        ("feet", 2),
                        ("rest", 3),
                    ],
                    &["left_hand", "right_hand", "feet", "rest"],
                    None,
                ),
                task(
                    "motor_imagery_left_right_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    -0.5,
                    4.0,
                    &[("left_hand", 0), ("right_hand", 1)],
                    &["left_hand", "right_hand"],
                    None,
                ),
                task(
                    "motor_imagery_hand_vs_feet_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    -0.5,
                    4.0,
                    &[("left_hand", 0), ("right_hand", 0), ("feet", 1)],
                    &["hand", "feet"],
                    None,
                ),
            ],
        },
        // 11. other_migrainedb
        DatasetSpec {
            id: "other_migrainedb".into(),
            display_name: "MigraineDB High-Density SSVEP/SSAEP/Resting EEG".into(),
            paradigm: "Clinical / SSVEP / SSAEP / Resting".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://figshare.com/articles/dataset/Migraine_EEG/".into(),
            license_and_auth: "Open (Academic Research / BioSemi BDF)".into(),
            format_family: FormatFamily::Bdf,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz50,
            reference_policy: ReferencePolicy::CommonAverageBeforeFilter, // Mandatory BioSemi CAR!
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 128, // 128 scalp 10-5 EEG (+ M1/M2)
            expected_subjects: 39,
            native_sfreq_hz: 512.0,
            subject_id_strategy: "Normalized ([MC]\\d+) (normalizing P15 -> M15) with stratified CS folds".into(),
            upstream_bugs_fixed: names(&[
                "P1-3: Mandatory CAR before filtering on BioSemi .bdf (kills 8,514x inter-subject RMS spread)",
                "P0-4: StratifiedGroupKFold kills 100% single-class val & test in Fold 4 across all 7 diagnosis tasks",
                "P0-8: Non-overlapping 5s resting windows (kills 100% half-window WS overlap leak)",
                "P1-2: Preserves all 128 10-5 EEG channels (kills 130 -> 84 silent drops)",
            ]),
            tasks: vec![
                task(
                    "ssvep_migraine_detection_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    0.0,
                    2.0,
                    &[
                        ("4Hz vision stimulation start for Health", 0),
                        ("6Hz vision stimulation start for Health", 0),
                        ("4Hz vision stimulation start for migraine", 1),
                        ("6Hz vision stimulation start for migraine", 1),
                    ],
                    &["healthy", "migraine"],
                    None,
                ),
                task(
                    "ssaep_migraine_detection_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    0.0,
                    2.0,
                    &[
                        ("4Hz auditory stimulation start for Health", 0),
                        ("6Hz auditory stimulation start for Health", 0),
                        ("4Hz auditory stimulation start for migraine", 1),
                        ("6Hz auditory stimulation start for migraine", 1),
                    ],
                    &["healthy", "migraine"],
                    None,
                ),
                task(
                    "resting_migraine_detection_2class",
                    TaskType::Binary,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    5.0,
                    &[("resting Health", 0), ("resting migraine", 1)],
                    &["healthy", "migraine"],
                    None,
                ),
                task(
                    "ssvep_frequency_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    0.0,
                    2.0,
                    &[
                        ("4Hz vision stimulation start for Health", 0),
                        ("4Hz vision stimulation start for migraine", 0),
                        ("6Hz vision stimulation start for Health", 1),
                        ("6Hz vision stimulation start for migraine", 1),
                    ],
                    &["4hz", "6hz"],
                    None,
                ),
                task(
                    "ssaep_frequency_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    0.0,
                    2.0,
                    &[
                        ("4Hz auditory stimulation start for Health", 0),
                        ("4Hz auditory stimulation start for migraine", 0),
                        ("6Hz auditory stimulation start for Health", 1),
                        ("6Hz auditory stimulation start for migraine", 1),
                    ],
                    &["4hz", "6hz"],
                    None,
                ),
                task(
                    "ssvep_4hz_migraine_detection_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    0.0,
                    2.0,
                    &[
                        ("4Hz vision stimulation start for Health", 0),
                        ("4Hz vision stimulation start for migraine", 1),
                    ],
                    &["healthy", "migraine"],
                    None,
                ),
                task(
                    "ssvep_6hz_migraine_detection_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    0.0,
                    2.0,
                    &[
                        ("6Hz vision stimulation start for Health", 0),
                        ("6Hz vision stimulation start for migraine", 1),
                    ],
                    &["healthy", "migraine"],
                    None,
                ),
                task(
                    "ssaep_4hz_migraine_detection_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    0.0,
                    2.0,
                    &[
                        ("4Hz auditory stimulation start for Health", 0),
                        ("4Hz auditory stimulation start for migraine", 1),
                    ],
                    &["healthy", "migraine"],
                    None,
                ),
                task(
                    "ssaep_6hz_migraine_detection_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    0.0,
                    2.0,
                    &[
                        ("6Hz auditory stimulation start for Health", 0),
                        ("6Hz auditory stimulation start for migraine", 1),
                    ],
                    &["healthy", "migraine"],
                    None,
                ),
            ],
        },
        // 12. other_openbmi
        DatasetSpec {
            id: "other_openbmi".into(),
            display_name: "OpenBMI (Lee et al., 2019) Motor Imagery EEG".into(),
            paradigm: "Motor Imagery".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://gigadb.org/dataset/100542".into(),
            license_and_auth: "Open (CC0 1.0 / GigaDB)".into(),
            format_family: FormatFamily::Mat5,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz60, // Korea University, 60 Hz mains!
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: true, // Filter EEG_MI_train and EEG_MI_test blocks separately!
            drop_flat_channels: false,
            expected_channels: 62,
            expected_subjects: 54,
            native_sfreq_hz: 1000.0,
            subject_id_strategy: "Regex (subj\\d{2}) grouping sess01 + sess02 into 54 canonical subjects".into(),
            upstream_bugs_fixed: names(&[
                "P0-3: Explicit uV .mat scaling (kills 1.21e7x unit explosion)",
                "P0-11: Independent train/test block filtering (kills seam FIR filter bleed)",
                "P1-1: Korea 60 Hz power-line notch (fixes 50 Hz notch mismatch)",
            ]),
            tasks: vec![task(
                "motor_imagery_left_right_2class",
                TaskType::Binary,
                EpochStrategy::PointEvent,
                0.0,
                4.0,
                &[("left hand MI", 0), ("right hand MI", 1)],
                &["left_hand", "right_hand"],
                None,
            )],
        },
        // 13. physionet_capslpdb
        DatasetSpec {
            id: "physionet_capslpdb".into(),
            display_name: "PhysioNet CAP Sleep Database".into(),
            paradigm: "Sleep / CAP Staging".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://physionet.org/content/capslpdb/1.0.0/".into(),
            license_and_auth: "Open (PhysioNet ODC-By 1.0)".into(),
            format_family: FormatFamily::Edf,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz50, // Parma, Italy
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 5,
            expected_subjects: 107, // 108 files, rbd10 == rbd11 duplicate quarantined!
            native_sfreq_hz: 512.0,
            subject_id_strategy: "Case-insensitive regex (?i)^([a-z]+\\d+) + rbd10==rbd11 BLAKE3 quarantine".into(),
            upstream_bugs_fixed: names(&[
                "P0-7: Automatic BLAKE3 quarantine of bit-identical rbd10 == rbd11 whole-night recordings",
                "P0-4: Pathology-stratified CS folds (prevents plm/rbd cohort segregation in Fold 4)",
                "P0-9: Exact duration >= window - 1e-6 & half-open [0, 30s) T=6000 @ 200Hz",
                "P2-5: Case-insensitive subject ID parser (fixes uppercase-only regex bug)",
            ]),
            tasks: vec![
                task(
                    "sleep_staging_30s_6class",
                    TaskType::Multiclass,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    30.0,
                    &[
                        ("SLEEP-S0", 0),
                        ("SLEEP-S1", 1),
                        ("SLEEP-S2", 2),
                        ("SLEEP-S3", 3),
                        ("SLEEP-S4", 4),
                        ("SLEEP-REM", 5),
                    ],
                    &["W", "S1", "S2", "S3", "S4", "REM"],
                    None,
                ),
                task(
                    "sleep_staging_30s_5class",
                    TaskType::Multiclass,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    30.0,
                    &[
                        ("SLEEP-S0", 0),
                        ("SLEEP-S1", 1),
                        ("SLEEP-S2", 2),
                        ("SLEEP-S3", 3),
                        ("SLEEP-S4", 3),
                        ("SLEEP-REM", 4),
                    ],
                    &["W", "N1", "N2", "N3", "REM"],
                    None,
                ),
                task(
                    "sleep_wake_detection_30s_2class",
                    TaskType::Binary,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    30.0,
                    &[
                        ("SLEEP-S0", 0),
                        ("SLEEP-S1", 1),
                        ("SLEEP-S2", 1),
                        ("SLEEP-S3", 1),
                        ("SLEEP-S4", 1),
                        ("SLEEP-REM", 1),
                    ],
                    &["wake", "sleep"],
                    None,
                ),
                task(
                    "sleep_wake_nrem_rem_30s_3class",
                    TaskType::Multiclass,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    30.0,
                    &[
                        ("SLEEP-S0", 0),
                        ("SLEEP-S1", 1),
                        ("SLEEP-S2", 1),
                        ("SLEEP-S3", 1),
                        ("SLEEP-S4", 1),
                        ("SLEEP-REM", 2),
                    ],
                    &["wake", "nrem", "rem"],
                    None,
                ),
                task(
                    "cap_detection_14s_2class",
                    TaskType::Binary,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    14.0,
                    &[("B", 0), ("A1", 1), ("A2", 1), ("A3", 1)],
                    &["phase_B", "phase_A"],
                    None,
                ),
                task(
                    "cap_subtype_4s_3class",
                    TaskType::Multiclass,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    4.0,
                    &[("A1", 0), ("A2", 1), ("A3", 2)],
                    &["A1", "A2", "A3"],
                    None,
                ),
                task(
                    "sleep_staging_4s_6class",
                    TaskType::Multiclass,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    4.0,
                    &[
                        ("SLEEP-S0", 0),
                        ("SLEEP-S1", 1),
                        ("SLEEP-S2", 2),
                        ("SLEEP-S3", 3),
                        ("SLEEP-S4", 4),
                        ("SLEEP-REM", 5),
                    ],
                    &["W", "S1", "S2", "S3", "S4", "REM"],
                    None,
                ),
                task(
                    "sleep_staging_4s_5class",
                    TaskType::Multiclass,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    4.0,
                    &[
                        ("SLEEP-S0", 0),
                        ("SLEEP-S1", 1),
                        ("SLEEP-S2", 2),
                        ("SLEEP-S3", 3),
                        ("SLEEP-S4", 3),
                        ("SLEEP-REM", 4),
                    ],
                    &["W", "N1", "N2", "N3", "REM"],
                    None,
                ),
                task(
                    "sleep_wake_detection_4s_2class",
                    TaskType::Binary,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    4.0,
                    &[
                        ("SLEEP-S0", 0),
                        ("SLEEP-S1", 1),
                        ("SLEEP-S2", 1),
                        ("SLEEP-S3", 1),
                        ("SLEEP-S4", 1),
                        ("SLEEP-REM", 1),
                    ],
                    &["wake", "sleep"],
                    None,
                ),
                task(
                    "sleep_wake_nrem_rem_4s_3class",
                    TaskType::Multiclass,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    4.0,
                    &[
                        ("SLEEP-S0", 0),
                        ("SLEEP-S1", 1),
                        ("SLEEP-S2", 1),
                        ("SLEEP-S3", 1),
                        ("SLEEP-S4", 1),
                        ("SLEEP-REM", 2),
                    ],
                    &["wake", "nrem", "rem"],
                    None,
                ),
            ],
        },
        // 14. physionet_eegmat
        DatasetSpec {
            id: "physionet_eegmat".into(),
            display_name: "PhysioNet EEG During Mental Arithmetic Tasks (EEGMAT)".into(),
            paradigm: "Cognitive / Mental Workload".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://physionet.org/content/eegmat/1.0.0/".into(),
            license_and_auth: "Open (PhysioNet ODC-By 1.0)".into(),
            format_family: FormatFamily::Edf,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz50, // Ukraine
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 19,
            expected_subjects: 36,
            native_sfreq_hz: 500.0,
            subject_id_strategy: "Regex (Subject\\d+) grouping _1 (rest) and _2 (arithmetic) per subject".into(),
            upstream_bugs_fixed: names(&[
                "P0-8: Non-overlapping 4s framing eliminating 100% half-window WS overlap leak",
                "P0-9: Exact [0.0, 4.0) T=800 @ 200Hz (zero trailing zeros)",
                "Canonical 36-subject grouping across _1/_2 EDF recordings",
            ]),
            tasks: vec![task(
                "mental_arithmetic_rest_2class",
                TaskType::Binary,
                EpochStrategy::LongIntervalNonOverlapping,
                0.0,
                4.0,
                &[("background_eeg", 0), ("mental_arithmetic", 1)],
                &["rest", "mental_arithmetic"],
                None,
            )],
        },
        // 15. physionet_eegmmidb
        DatasetSpec {
            id: "physionet_eegmmidb".into(),
            display_name: "PhysioNet EEG Motor Movement/Imagery Database (EEGMMIDB)".into(),
            paradigm: "Motor Imagery".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://physionet.org/content/eegmmidb/1.0.0/".into(),
            license_and_auth: "Open (PhysioNet ODC-By 1.0)".into(),
            format_family: FormatFamily::EdfPlus,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz60, // Wadsworth Center, NY, USA!
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 64,
            expected_subjects: 109,
            native_sfreq_hz: 160.0,
            subject_id_strategy: "Regex (S\\d{3}) canonical 109-subject grouping across all 14 runs".into(),
            upstream_bugs_fixed: names(&[
                "P1-1: US 60 Hz power-line notch (fixes global 50 Hz notch bug on US PhysioNet data)",
                "P0-9: Exact [0.0, 4.0) T=800 @ 200Hz (eliminates 19.9% trailing zeros)",
                "Run-aware EDF+ TAL parser mapping T1/T2 cleanly per run number (R04/08/12 & R06/10/14)",
            ]),
            tasks: vec![
                task(
                    "motor_imagery_left_right_both_fists_feet_4class",
                    TaskType::Multiclass,
                    EpochStrategy::PointEvent,
                    0.0,
                    4.0,
                    &[
                        ("Imagine Opening Left Fist Movement", 0),
                        ("Imagine Opening Right Fist Movement", 1),
                        ("Imagine Opening Both Fists Movement", 2),
                        ("Imagine Opening Feet Movement", 3),
                    ],
                    &["left_fist", "right_fist", "both_fists", "both_feet"],
                    None,
                ),
                task(
                    "motor_imagery_left_right_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    0.0,
                    4.0,
                    &[
                        ("Imagine Opening Left Fist Movement", 0),
                        ("Imagine Opening Right Fist Movement", 1),
                    ],
                    &["left_fist", "right_fist"],
                    None,
                ),
                task(
                    "motor_imagery_hand_vs_feet_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    0.0,
                    4.0,
                    &[
                        ("Imagine Opening Left Fist Movement", 0),
                        ("Imagine Opening Right Fist Movement", 0),
                        ("Imagine Opening Both Fists Movement", 0),
                        ("Imagine Opening Feet Movement", 1),
                    ],
                    &["hand", "feet"],
                    None,
                ),
            ],
        },
        // 16. physionet_erpbci
        DatasetSpec {
            id: "physionet_erpbci".into(),
            display_name: "PhysioNet ERP-Based BCI Recordings (P300 Speller)".into(),
            paradigm: "ERP / P300".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://physionet.org/content/erpbci/1.0.0/".into(),
            license_and_auth: "Open (PhysioNet ODC-By 1.0)".into(),
            format_family: FormatFamily::EdfPlus,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz60, // USA (Wadsworth / PhysioNet)
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 64,
            expected_subjects: 12,
            native_sfreq_hz: 2048.0,
            subject_id_strategy: "Full dataset-relative path regex (?i)(s\\d{2})/ (NEVER basename rc01!)".into(),
            upstream_bugs_fixed: names(&[
                "P0-5a: Relative-path subject ID s01..s12 killing 100% CS run-as-subject leakage",
                "P0-5b: Includes ALL 6 speller rows INCLUDING Row 2 'GHIJKL' (fixes -18.2% row flash loss)",
                "P0-5c: Stateful chronological #Tgt* target timeline fixing multi-character mislabeling",
                "P0-9: Exact [-0.1, 0.9) T=200 @ 200Hz option / exact [-0.1, 0.8) T=180 (zero +1 pad)",
                "P1-1: US 60 Hz power-line notch",
            ]),
            tasks: vec![task(
                "p300_target_detection_2class",
                TaskType::Binary,
                EpochStrategy::PointEvent,
                -0.1,
                0.8,
                &[
                    ("unseen (row)", 0),
                    ("unseen (column)", 0),
                    ("seen (row)", 1),
                    ("seen (column)", 1),
                ],
                &["non_target", "target"],
                None,
            )],
        },
        // 17. physionet_hmcsleepstaging
        DatasetSpec {
            id: "physionet_hmcsleepstaging".into(),
            display_name: "PhysioNet Haaglanden Medisch Centrum (HMC) Sleep Staging".into(),
            paradigm: "Sleep Staging".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://physionet.org/content/hmc-sleep-staging/1.1/".into(),
            license_and_auth: "Open (PhysioNet ODC-By 1.0)".into(),
            format_family: FormatFamily::EdfPlus,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz50, // Netherlands
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 4,
            expected_subjects: 150, // 151 listed; SN079 has no sleepscoring annotation file
            native_sfreq_hz: 256.0,
            subject_id_strategy: "Regex (SN\\d{3}) with 150-subject manifest completeness gate".into(),
            upstream_bugs_fixed: names(&[
                "P0-9: Exact duration >= 30.0 - 1e-6 & half-open [0, 30s) T=6000 @ 200Hz",
                "P0-12: Full 150-subject manifest gate (prevents silent 76/151 truncation)",
                "Supports both _sleepscoring.txt and _sleepscoring.edf EDF+ TAL annotations",
            ]),
            tasks: vec![
                task(
                    "sleep_staging_30s_5class",
                    TaskType::Multiclass,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    30.0,
                    &[
                        ("Sleep stage W", 0),
                        ("Sleep stage N1", 1),
                        ("Sleep stage N2", 2),
                        ("Sleep stage N3", 3),
                        ("Sleep stage R", 4),
                    ],
                    &["W", "N1", "N2", "N3", "R"],
                    None,
                ),
                task(
                    "sleep_wake_detection_30s_2class",
                    TaskType::Binary,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    30.0,
                    &[
                        ("Sleep stage W", 0),
                        ("Sleep stage N1", 1),
                        ("Sleep stage N2", 1),
                        ("Sleep stage N3", 1),
                        ("Sleep stage R", 1),
                    ],
                    &["wake", "sleep"],
                    None,
                ),
                task(
                    "sleep_wake_nrem_rem_30s_3class",
                    TaskType::Multiclass,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    30.0,
                    &[
                        ("Sleep stage W", 0),
                        ("Sleep stage N1", 1),
                        ("Sleep stage N2", 1),
                        ("Sleep stage N3", 1),
                        ("Sleep stage R", 2),
                    ],
                    &["wake", "nrem", "rem"],
                    None,
                ),
            ],
        },
        // 18. physionet_ucddb
        DatasetSpec {
            id: "physionet_ucddb".into(),
            display_name: "PhysioNet St. Vincent's University Hospital / UCD Sleep Apnea Database".into(),
            paradigm: "Sleep Staging".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://physionet.org/content/ucddb/1.0.0/".into(),
            license_and_auth: "Open (PhysioNet ODC-By 1.0)".into(),
            format_family: FormatFamily::Edf,
            declared_unit: PhysicalUnit::Millivolts, // Jaeger-Toennies SleepLab dim='NV' [0, 1] = 1.0 mV full-scale
            line_freq: LineFreq::Hz50, // Dublin, Ireland
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 2,
            expected_subjects: 25,
            native_sfreq_hz: 128.0,
            subject_id_strategy: "Regex (ucddb\\d{3}) excluding ECG-only *_lifecard.edf".into(),
            upstream_bugs_fixed: names(&[
                "P0-3: Calibrates Jaeger-Toennies dim='NV' [0, 1] -> mV (1,000 uV full-scale), killing 7.46e4x scaling bug",
                "P0-9: Exact duration >= 30.0 - 1e-6 & half-open [0, 30s) T=6000 @ 200Hz",
                "Normalizes C3A2/C4A1 -> C3/C4 and skips ECG-only _lifecard.edf files",
            ]),
            tasks: vec![
                task(
                    "sleep_staging_30s_5class",
                    TaskType::Multiclass,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    30.0,
                    &[
                        ("Sleep stage W", 0),
                        ("Sleep stage 1", 1),
                        ("Sleep stage 2", 2),
                        ("Sleep stage 3", 3),
                        ("Sleep stage 4", 3),
                        ("Sleep stage REM", 4),
                    ],
                    &["W", "N1", "N2", "N3", "REM"],
                    None,
                ),
                task(
                    "sleep_staging_30s_6class",
                    TaskType::Multiclass,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    30.0,
                    &[
                        ("Sleep stage W", 0),
                        ("Sleep stage 1", 1),
                        ("Sleep stage 2", 2),
                        ("Sleep stage 3", 3),
                        ("Sleep stage 4", 4),
                        ("Sleep stage REM", 5),
                    ],
                    &["W", "S1", "S2", "S3", "S4", "REM"],
                    None,
                ),
                task(
                    "sleep_wake_detection_30s_2class",
                    TaskType::Binary,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    30.0,
                    &[
                        ("Sleep stage W", 0),
                        ("Sleep stage 1", 1),
                        ("Sleep stage 2", 1),
                        ("Sleep stage 3", 1),
                        ("Sleep stage 4", 1),
                        ("Sleep stage REM", 1),
                    ],
                    &["wake", "sleep"],
                    None,
                ),
                task(
                    "sleep_wake_nrem_rem_30s_3class",
                    TaskType::Multiclass,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    30.0,
                    &[
                        ("Sleep stage W", 0),
                        ("Sleep stage 1", 1),
                        ("Sleep stage 2", 1),
                        ("Sleep stage 3", 1),
                        ("Sleep stage 4", 1),
                        ("Sleep stage REM", 2),
                    ],
                    &["wake", "nrem", "rem"],
                    None,
                ),
            ],
        },
        // 19. tuh_eeg_events
        DatasetSpec {
            id: "tuh_eeg_events".into(),
            display_name: "TUH EEG Events Corpus (TUEV v2.0.1)".into(),
            paradigm: "Clinical / Epileptiform Events".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://isip.piconepress.com/projects/nedc/html/tuh_eeg/".into(),
            license_and_auth: "Restricted (Free Academic Registration / NEDC DUA)".into(),
            format_family: FormatFamily::Edf,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz60, // Temple University Hospital, Philadelphia, USA!
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 19,
            expected_subjects: 288,
            native_sfreq_hz: 250.0,
            subject_id_strategy: "True patient ID from parent dir (train/aaaaXXXX or eval_NNN), NEVER class-named filename prefix!".into(),
            upstream_bugs_fixed: names(&[
                "P0-4: True patient ID extraction from eval/<patient_id>/ eliminating class-named pseudo-subjects (bckg_003 etc.)",
                "P0-7a: Per-channel .rec union/deduplication & conflicting multi-channel label drop",
                "P0-7b: BLAKE3 exact + contradictory-label duplicate quarantine (kills 37-EDF / 79-cross-class dups)",
                "P1-1: US 60 Hz power-line notch",
                "P0-9: Half-open [-0.5, 1.0) exact T=300 @ 200Hz",
            ]),
            tasks: vec![
                task(
                    "epileptiform_event_4class",
                    TaskType::Multiclass,
                    EpochStrategy::PointEvent,
                    -0.5,
                    1.0,
                    &[
                        ("background", 0),
                        ("spike and sharp wave", 1),
                        ("generalized periodic epileptiform discharges", 2),
                        ("periodic lateralized epileptiform discharges", 3),
                    ],
                    &["bckg", "spsw", "gped", "pled"],
                    None,
                ),
                task(
                    "epileptiform_event_detection_2class",
                    TaskType::Binary,
                    EpochStrategy::PointEvent,
                    -0.5,
                    1.0,
                    &[
                        ("background", 0),
                        ("spike and sharp wave", 1),
                        ("generalized periodic epileptiform discharges", 1),
                        ("periodic lateralized epileptiform discharges", 1),
                    ],
                    &["bckg", "epileptiform"],
                    None,
                ),
            ],
        },
        // 20. tuh_eeg_slowing
        DatasetSpec {
            id: "tuh_eeg_slowing".into(),
            display_name: "TUH EEG Slowing Corpus (TUSL v2.0.1)".into(),
            paradigm: "Clinical / Slowing & Seizure".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://isip.piconepress.com/projects/nedc/html/tuh_eeg/".into(),
            license_and_auth: "Restricted (Free Academic Registration / NEDC DUA)".into(),
            format_family: FormatFamily::Edf,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz60, // Temple University Hospital, USA!
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 19,
            expected_subjects: 38,
            native_sfreq_hz: 250.0,
            subject_id_strategy: "Regex (aaaa[a-z]{4}) canonical TUH patient ID".into(),
            upstream_bugs_fixed: names(&[
                "P0-11: Per-channel .csv interval union/dedup with clinical priority (seiz > slow > bckg)",
                "P0-8: Non-overlapping 5s framing eliminating 75%-76% half-window WS overlap leak",
                "P1-1: US 60 Hz power-line notch",
                "P0-9: Half-open [0.0, 5.0) exact T=1000 @ 200Hz",
            ]),
            tasks: vec![
                task(
                    "background_slowing_detection_2class",
                    TaskType::Binary,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    5.0,
                    &[("bckg", 0), ("slow", 1)],
                    &["bckg", "slow"],
                    None,
                ),
                task(
                    "background_slowing_seizure_3class",
                    TaskType::Multiclass,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    5.0,
                    &[("bckg", 0), ("slow", 1), ("seiz", 2)],
                    &["bckg", "slow", "seiz"],
                    None,
                ),
            ],
        },
        // 21. zenodo_dtu
        DatasetSpec {
            id: "zenodo_dtu".into(),
            display_name: "DTU Auditory Attention Decoding EEG Dataset".into(),
            paradigm: "Auditory Attention".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://zenodo.org/records/1199011".into(),
            license_and_auth: "Open (CC-BY 4.0 / Zenodo)".into(),
            format_family: FormatFamily::Mat5,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz50, // Denmark (DTU)
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 64,
            expected_subjects: 18,
            native_sfreq_hz: 512.0,
            subject_id_strategy: "Regex (S\\d+) from S*_struct.mat".into(),
            upstream_bugs_fixed: names(&[
                "P0-3: Explicit uV .mat scaling (kills 4.13e7x unit explosion)",
                "P0-8: Non-overlapping 5s framing eliminating 94.5% half-window WS overlap leak",
                "P0-9: Half-open [0.0, 5.0) exact T=1000 @ 200Hz",
            ]),
            tasks: vec![
                task(
                    "auditory_attention_left_right_2class",
                    TaskType::Binary,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    5.0,
                    &[
                        ("male_left", 0),
                        ("female_left", 0),
                        ("male_right", 1),
                        ("female_right", 1),
                    ],
                    &["left", "right"],
                    None,
                ),
                task(
                    "auditory_attention_male_female_2class",
                    TaskType::Binary,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    5.0,
                    &[
                        ("male_left", 0),
                        ("male_right", 0),
                        ("female_left", 1),
                        ("female_right", 1),
                    ],
                    &["male", "female"],
                    None,
                ),
                task(
                    "auditory_attention_male_female_left_right_4class",
                    TaskType::Multiclass,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    5.0,
                    &[
                        ("male_left", 0),
                        ("male_right", 1),
                        ("female_left", 2),
                        ("female_right", 3),
                    ],
                    &["male_left", "male_right", "female_left", "female_right"],
                    None,
                ),
            ],
        },
        // 22. zenodo_kul
        DatasetSpec {
            id: "zenodo_kul".into(),
            display_name: "KU Leuven Auditory Attention Decoding EEG Dataset".into(),
            paradigm: "Auditory Attention".into(),
            tier: ProtocolTier::ProtocolI,
            official_url: "https://zenodo.org/records/4004271".into(),
            license_and_auth: "Open (CC-BY 4.0 / Zenodo)".into(),
            format_family: FormatFamily::Mat5,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz50, // KU Leuven, Belgium
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: true, // Per-trial independent filtering!
            drop_flat_channels: false,
            expected_channels: 64,
            expected_subjects: 16,
            native_sfreq_hz: 128.0,
            subject_id_strategy: "Regex (S\\d+) from S*.mat with 16-subject manifest gate".into(),
            upstream_bugs_fixed: names(&[
                "P0-3: Explicit uV .mat scaling (kills 4.47e6x unit explosion)",
                "P0-8: Non-overlapping 5s framing eliminating 99.0% half-window WS overlap leak",
                "P0-11: Per-trial independent filtering eliminating trial-seam FIR bleed",
                "P0-12: Full 16-subject manifest check (prevents silent 15/16 missing S15)",
            ]),
            tasks: vec![task(
                "auditory_attention_attended_side_2class",
                TaskType::Binary,
                EpochStrategy::LongIntervalNonOverlapping,
                0.0,
                5.0,
                &[("attended_left", 0), ("attended_right", 1)],
                &["attended_left", "attended_right"],
                None,
            )],
        },
        // 23. physionet_chbmit (Extended)
        DatasetSpec {
            id: "physionet_chbmit".into(),
            display_name: "PhysioNet CHB-MIT Scalp EEG Seizure Database".into(),
            paradigm: "Clinical / Seizure Detection".into(),
            tier: ProtocolTier::Extended,
            official_url: "https://physionet.org/content/chbmit/1.0.0/".into(),
            license_and_auth: "Open (PhysioNet ODC-By 1.0)".into(),
            format_family: FormatFamily::Edf,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz60, // Boston Children's Hospital, USA!
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 17, // Canonical 17 unique bipolar derivations (deduplicates T8-P8)
            expected_subjects: 23, // 24 folders, chb01 == chb21 same patient!
            native_sfreq_hz: 256.0,
            subject_id_strategy: "Canonical patient merge: chb21 -> chb01 (same patient), chb17[a-c] -> chb17".into(),
            upstream_bugs_fixed: names(&[
                "P0-11a: Key-based 'Number of Seizures in File:' parser fixing all 16 chb24 seizures",
                "P0-11b: Canonical patient merge chb21->chb01 & chb17a/b/c->chb17 killing CS leakage",
                "P1-1: US 60 Hz power-line notch",
                "Deduplicates duplicate T8-P8 channel in raw CHB-MIT EDFs",
            ]),
            tasks: vec![task(
                "seizure_detection_2class",
                TaskType::Binary,
                EpochStrategy::LongIntervalNonOverlapping,
                0.0,
                2.0,
                &[("interictal", 0), ("seizure", 1)],
                &["interictal", "seizure"],
                None,
            )],
        },
        // 24. physionet_sleepedfx (Extended)
        DatasetSpec {
            id: "physionet_sleepedfx".into(),
            display_name: "PhysioNet Sleep-EDF Database Expanded (Sleep-EDFX)".into(),
            paradigm: "Sleep Staging".into(),
            tier: ProtocolTier::Extended,
            official_url: "https://physionet.org/content/sleep-edfx/1.0.0/".into(),
            license_and_auth: "Open (PhysioNet ODC-By 1.0)".into(),
            format_family: FormatFamily::EdfPlus,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz50, // Netherlands
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: false,
            drop_flat_channels: false,
            expected_channels: 2, // Fpz-Cz, Pz-Oz
            expected_subjects: 78,
            native_sfreq_hz: 100.0,
            subject_id_strategy: "Exact subject prefix ^((?:SC4|ST7)\\d{2}) merging Night 1 & Night 2 per patient!".into(),
            upstream_bugs_fixed: names(&[
                "P0-11: SC4XX/ST7XX true subject parser merging Night 1 & Night 2 (kills night-as-subject CS leak)",
                "P0-9: Inclusive duration >= 30.0 - 1e-6 (fixes silent drops of isolated 30s sleep stages)",
                "Half-open [0.0, 30.0) exact T=6000 @ 200Hz (zero trailing zeros)",
            ]),
            tasks: vec![
                task(
                    "sleep_staging_30s_5class",
                    TaskType::Multiclass,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    30.0,
                    &[
                        ("Sleep stage W", 0),
                        ("Sleep stage 1", 1),
                        ("Sleep stage 2", 2),
                        ("Sleep stage 3", 3),
                        ("Sleep stage 4", 3),
                        ("Sleep stage R", 4),
                    ],
                    &["W", "N1", "N2", "N3", "R"],
                    None,
                ),
                task(
                    "sleep_wake_detection_30s_2class",
                    TaskType::Binary,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    30.0,
                    &[
                        ("Sleep stage W", 0),
                        ("Sleep stage 1", 1),
                        ("Sleep stage 2", 1),
                        ("Sleep stage 3", 1),
                        ("Sleep stage 4", 1),
                        ("Sleep stage R", 1),
                    ],
                    &["wake", "sleep"],
                    None,
                ),
                task(
                    "sleep_wake_nrem_rem_30s_3class",
                    TaskType::Multiclass,
                    EpochStrategy::LongIntervalNonOverlapping,
                    0.0,
                    30.0,
                    &[
                        ("Sleep stage W", 0),
                        ("Sleep stage 1", 1),
                        ("Sleep stage 2", 1),
                        ("Sleep stage 3", 1),
                        ("Sleep stage 4", 1),
                        ("Sleep stage R", 2),
                    ],
                    &["wake", "nrem", "rem"],
                    None,
                ),
            ],
        },
        // 25. other_seed (Extended)
        DatasetSpec {
            id: "other_seed".into(),
            display_name: "SEED Emotion Recognition EEG Dataset (SJTU BCMI)".into(),
            paradigm: "Emotion Recognition".into(),
            tier: ProtocolTier::Extended,
            official_url: "https://bcmi.sjtu.edu.cn/home/seed/".into(),
            license_and_auth: "Restricted (Free Academic Application / SJTU BCMI)".into(),
            format_family: FormatFamily::Mat5,
            declared_unit: PhysicalUnit::Microvolts,
            line_freq: LineFreq::Hz50, // Shanghai, China
            reference_policy: ReferencePolicy::AsRecorded,
            per_trial_filtering: true, // Filter all 15 film trials independently!
            drop_flat_channels: false,
            expected_channels: 62,
            expected_subjects: 15,
            native_sfreq_hz: 200.0,
            subject_id_strategy: "Prefix subject ID ^(\\d+)_\\d{8}\\.mat grouping all 3 sessions per subject".into(),
            upstream_bugs_fixed: names(&[
                "P0-11: Per-trial independent filtering across 15 film clips (kills trial-boundary FIR bleed)",
                "P0-3: Explicit uV .mat scaling",
                "P0-9: Half-open [0.0, 4.0) exact T=800 @ 200Hz",
            ]),
            tasks: vec![task(
                "emotion_recognition_3class",
                TaskType::Multiclass,
                EpochStrategy::LongIntervalNonOverlapping,
                0.0,
                4.0,
                &[("negative", 0), ("neutral", 1), ("positive", 2)],
                &["negative", "neutral", "positive"],
                None,
            )],
        },
    ]
}

/// Look up a dataset specification by exact ID (case-insensitive).
pub fn find_dataset(id: &str) -> Option<DatasetSpec> {
    let needle = id.trim().to_ascii_lowercase();
    catalog().into_iter().find(|d| d.id == needle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn test_catalog_completeness_25_datasets_and_68_tasks() {
        let all = catalog();
        assert_eq!(all.len(), 25, "must cover all 22 Protocol-I + 3 Extended datasets");

        let p1 = all.iter().filter(|d| d.tier == ProtocolTier::ProtocolI).count();
        let ext = all.iter().filter(|d| d.tier == ProtocolTier::Extended).count();
        assert_eq!(p1, 22);
        assert_eq!(ext, 3);

        let total_tasks: usize = all.iter().map(|d| d.tasks.len()).sum();
        assert_eq!(total_tasks, 68, "expected all 68 tasks across 25 datasets");

        // Verify unique dataset IDs & valid half-open windows & zero phantom HGD tongue key
        let mut ids = BTreeSet::new();
        for ds in &all {
            assert!(ids.insert(ds.id.clone()), "duplicate dataset id {}", ds.id);
            assert!(!ds.upstream_bugs_fixed.is_empty());
            for t in &ds.tasks {
                assert!(t.tmax_sec > t.tmin_sec, "{}:{} invalid window", ds.id, t.name);
                assert_eq!(t.num_classes, t.label_names.len());
                assert!(!t.event_map.is_empty());
            }
        }
        let hgd = find_dataset("other_highgammadataset").unwrap();
        assert!(hgd.tasks[0].event_map.contains_key("rest"));
        assert!(!hgd.tasks[0].event_map.contains_key("tongue"));
    }
}
