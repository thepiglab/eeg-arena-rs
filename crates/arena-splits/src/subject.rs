use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SplitError {
    #[error("Subject normalization error: {0}")]
    SubjectNormalization(String),

    #[error("Subject count integrity failure: observed {observed} unique subjects ({details})")]
    SubjectCountViolation { observed: usize, details: String },

    #[error("Session-as-subject leakage detected: normalized subject ID '{subject_id}' still matches session/run pattern '{pattern}'")]
    SessionLeakageDetected { subject_id: String, pattern: String },

    #[error("Duplicate waveform integrity gate BLOCKED split: {cross_subject} cross-subject clusters, {label_conflicts} label-conflict clusters, {intra_subject} intra-subject clusters")]
    DuplicateGateBlocked {
        cross_subject: usize,
        label_conflicts: usize,
        intra_subject: usize,
    },

    #[error("Split integrity violation on fold {fold}: {reason}")]
    IntegrityViolation { fold: usize, reason: String },

    #[error("Zero-class fold violation on fold {fold} ({partition}): missing class(es) {missing_classes:?}")]
    MissingClassInSplit {
        fold: usize,
        partition: String,
        missing_classes: Vec<i32>,
    },

    #[error("Label schema non-empty violation: expected class(es) {missing_classes:?} have 0 samples")]
    EmptyClassInSchema { missing_classes: Vec<i32> },

    #[error("Invalid split configuration: {0}")]
    InvalidConfig(String),

    #[error("Regex error: {0}")]
    Regex(#[from] regex::Error),

    #[error("Core error: {0}")]
    Core(#[from] arena_core::CoreError),
}

/// Explicit rule for extracting canonical subject IDs from raw source group / file names.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SubjectRule {
    /// Use the existing `subject_id` verbatim (still checked against session-leakage heuristics).
    Identity,
    /// Extract capture group `group` (1-indexed) from `pattern`.
    Regex { pattern: String, group: usize },
    /// Take fixed prefix of length `len` (e.g. `A01T` -> `A01`).
    PrefixLen { len: usize },
    /// Split on `sep` and take token `index` (e.g. `1_20131027` -> `1`).
    SplitToken { sep: String, index: usize },
    /// Strip a trailing session/run regex suffix (e.g. `(?i)[_-]?(ses|run|s|t)\d+$`).
    StripSuffixRegex { pattern: String },
    /// Explicit lookup map (raw_group -> canonical_subject).
    ExplicitMap { map: BTreeMap<String, String> },
}

impl SubjectRule {
    /// Verified preset normalization rules for standard EEG benchmarks.
    pub fn preset(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "bcic_iv_2a" | "bcic_iv_2b" => Some(Self::Regex {
                pattern: r"^([AB]\d{2})".into(),
                group: 1,
            }),
            "tuh" | "tuab" | "tuev" | "tusz" | "tuar" | "tuep" | "tusl" => Some(Self::Regex {
                pattern: r"(aaaa[a-z]{4})".into(),
                group: 1,
            }),
            "sleepedfx" | "sleep_edf" => Some(Self::Regex {
                pattern: r"^((?:SC4|ST7)\d{2})".into(),
                group: 1,
            }),
            "chbmit" | "chb_mit" => Some(Self::Regex {
                pattern: r"(chb\d{2})".into(),
                group: 1,
            }),
            "seed" | "other_seed" => Some(Self::SplitToken {
                sep: "_".into(),
                index: 0,
            }),
            "eegmmidb" | "physionet_eegmmidb" => Some(Self::Regex {
                pattern: r"(S\d{3})".into(),
                group: 1,
            }),
            "bids" => Some(Self::Regex {
                pattern: r"(sub-[A-Za-z0-9]+)".into(),
                group: 1,
            }),
            // Fixes upstream EEG-Arena v0.2.1 Issue #1 (HGD subject "1" merging with "10"-"14"):
            // matches full integer token bounded by non-digit/end, never substring prefix!
            "hgd" | "other_highgammadataset" => Some(Self::Regex {
                pattern: r"^(?:sub[_-]?)?(\d+)(?:[^0-9]|$)".into(),
                group: 1,
            }),
            _ => None,
        }
    }

    /// Normalize a single raw identifier into its canonical subject ID.
    pub fn apply(&self, raw: &str) -> Result<String, SplitError> {
        let s = raw.trim();
        let out = match self {
            SubjectRule::Identity => s.to_string(),
            SubjectRule::Regex { pattern, group } => {
                let re = Regex::new(pattern)?;
                let caps = re.captures(s).ok_or_else(|| {
                    SplitError::SubjectNormalization(format!(
                        "regex '{}' did not match '{}'",
                        pattern, s
                    ))
                })?;
                caps.get(*group)
                    .ok_or_else(|| {
                        SplitError::SubjectNormalization(format!(
                            "capture group {} missing for '{}'",
                            group, s
                        ))
                    })?
                    .as_str()
                    .to_string()
            }
            SubjectRule::PrefixLen { len } => {
                if s.chars().count() < *len {
                    return Err(SplitError::SubjectNormalization(format!(
                        "'{}' shorter than prefix len {}",
                        s, len
                    )));
                }
                s.chars().take(*len).collect()
            }
            SubjectRule::SplitToken { sep, index } => s
                .split(sep.as_str())
                .nth(*index)
                .ok_or_else(|| {
                    SplitError::SubjectNormalization(format!(
                        "token {} missing splitting '{}' by '{}'",
                        index, s, sep
                    ))
                })?
                .to_string(),
            SubjectRule::StripSuffixRegex { pattern } => {
                let re = Regex::new(pattern)?;
                re.replace(s, "").to_string()
            }
            SubjectRule::ExplicitMap { map } => map.get(s).cloned().ok_or_else(|| {
                SplitError::SubjectNormalization(format!("'{}' missing from explicit map", s))
            })?,
        };
        let cleaned = out.trim().to_string();
        if cleaned.is_empty() {
            return Err(SplitError::SubjectNormalization(format!(
                "normalization of '{}' produced empty subject ID",
                raw
            )));
        }
        Ok(cleaned)
    }
}

/// Validation constraints preventing session-as-subject or run-as-subject leakage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubjectValidationSpec {
    /// Exact expected unique subject count (hard-fails if mismatched!).
    pub expected_subjects: Option<usize>,
    /// Minimum allowed unique subjects.
    pub min_subjects: Option<usize>,
    /// Maximum allowed unique subjects.
    pub max_subjects: Option<usize>,
    /// Reject normalized subject IDs still containing obvious session/run/trial markers
    /// (e.g. `_ses-`, `_run-`, `_s001`, `_t001`, `_20131027`).
    #[serde(default = "default_true")]
    pub disallow_session_patterns: bool,
}

impl Default for SubjectValidationSpec {
    fn default() -> Self {
        Self {
            expected_subjects: None,
            min_subjects: None,
            max_subjects: None,
            disallow_session_patterns: true,
        }
    }
}

fn default_true() -> bool {
    true
}

/// Normalize a list of raw group/subject strings and validate against `SubjectValidationSpec`.
pub fn normalize_and_validate_subjects(
    raw_ids: &[String],
    rule: &SubjectRule,
    spec: &SubjectValidationSpec,
) -> Result<Vec<String>, SplitError> {
    let mut normalized = Vec::with_capacity(raw_ids.len());
    let mut unique = BTreeSet::new();

    for raw in raw_ids {
        let sub = rule.apply(raw)?;
        unique.insert(sub.clone());
        normalized.push(sub);
    }

    if spec.disallow_session_patterns {
        let suspicious_patterns = [
            (r"(?i)[_-]ses[_-]?\d+", "session suffix (_ses-)"),
            (r"(?i)[_-]run[_-]?\d+", "run suffix (_run-)"),
            (r"(?i)_s\d{3}_t\d{3}", "TUH session/token suffix (_sXXX_tXXX)"),
            (r"(?i)[_-]night\d+", "night suffix (_nightN)"),
            (r"_\d{8}$", "date session suffix (_YYYYMMDD)"),
            (r"(?i)^[AB]\d{2}[TE]$", "BCIC session suffix (A01T/A01E)"),
        ];
        for (pat, label) in suspicious_patterns {
            let re = Regex::new(pat)?;
            for sub in &unique {
                if re.is_match(sub) {
                    return Err(SplitError::SessionLeakageDetected {
                        subject_id: sub.clone(),
                        pattern: label.to_string(),
                    });
                }
            }
        }
    }

    let n_sub = unique.len();
    if let Some(exp) = spec.expected_subjects {
        if n_sub != exp {
            return Err(SplitError::SubjectCountViolation {
                observed: n_sub,
                details: format!("expected exactly {} subjects", exp),
            });
        }
    }
    if let Some(min_s) = spec.min_subjects {
        if n_sub < min_s {
            return Err(SplitError::SubjectCountViolation {
                observed: n_sub,
                details: format!("below minimum {} subjects", min_s),
            });
        }
    }
    if let Some(max_s) = spec.max_subjects {
        if n_sub > max_s {
            return Err(SplitError::SubjectCountViolation {
                observed: n_sub,
                details: format!("exceeds maximum {} subjects", max_s),
            });
        }
    }

    Ok(normalized)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bcic_and_tuh_and_seed_subject_normalization() {
        let raw_bcic: Vec<String> = ["A01T", "A01E", "A02T", "A02E", "A03T", "A03E"]
            .into_iter()
            .map(String::from)
            .collect();

        // Using Identity MUST fail session-leakage check!
        let err = normalize_and_validate_subjects(
            &raw_bcic,
            &SubjectRule::Identity,
            &SubjectValidationSpec {
                expected_subjects: Some(3),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(matches!(err, SplitError::SessionLeakageDetected { .. }));

        // Using bcic_iv_2a preset extracts exact 3 subjects cleanly!
        let norm = normalize_and_validate_subjects(
            &raw_bcic,
            &SubjectRule::preset("bcic_iv_2a").unwrap(),
            &SubjectValidationSpec {
                expected_subjects: Some(3),
                disallow_session_patterns: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(norm, vec!["A01", "A01", "A02", "A02", "A03", "A03"]);

        // TUH patient ID extraction from session/token paths
        let raw_tuh = vec![
            "aaaaabbb_s001_t000.edf".to_string(),
            "aaaaabbb_s002_t004.edf".to_string(),
            "aaaaaccc_s001_t001.edf".to_string(),
        ];
        let norm_tuh = normalize_and_validate_subjects(
            &raw_tuh,
            &SubjectRule::preset("tuh").unwrap(),
            &SubjectValidationSpec {
                expected_subjects: Some(2),
                disallow_session_patterns: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(norm_tuh, vec!["aaaaabbb", "aaaaabbb", "aaaaaccc"]);

        // Regression test for upstream EEG-Arena v0.2.1 Issue #1 (HGD subject "1" vs "10".."14")
        let raw_hgd: Vec<String> = ["1_train", "1_test", "10_train", "11_test", "14_train"]
            .into_iter()
            .map(String::from)
            .collect();
        let norm_hgd = normalize_and_validate_subjects(
            &raw_hgd,
            &SubjectRule::preset("hgd").unwrap(),
            &SubjectValidationSpec {
                expected_subjects: Some(4),
                disallow_session_patterns: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(norm_hgd, vec!["1", "1", "10", "11", "14"]);
    }
}
