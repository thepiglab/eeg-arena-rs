use crate::error::CoreError;
use std::collections::{BTreeMap, BTreeSet};

/// Pure functional exact-match event remapper (eliminates in-place cascade corruption like
/// `bcic_iv_2a` `A04T` and substring/fabricated label bugs like `bcic_iv_2b` & `other_highgammadataset`).
///
/// - Writes strictly to a fresh `Vec<i32>` (never mutates raw codes in place!).
/// - Uses exact string equality only (zero substring matching).
/// - Hard-fails if any class in `expected_classes` has 0 matched events!
pub fn remap_events_pure(
    raw_events: &[&str],
    exact_map: &BTreeMap<String, i32>,
    expected_classes: &[i32],
    reject_unmapped: bool,
) -> Result<Vec<Option<i32>>, CoreError> {
    let mut out = Vec::with_capacity(raw_events.len());
    let mut class_counts: BTreeMap<i32, usize> = BTreeMap::new();
    for &cls in expected_classes {
        class_counts.insert(cls, 0);
    }

    let mut unknown = BTreeSet::new();
    for &ev in raw_events {
        match exact_map.get(ev) {
            Some(&cls) => {
                *class_counts.entry(cls).or_insert(0) += 1;
                out.push(Some(cls));
            }
            None => {
                if reject_unmapped {
                    unknown.insert(ev.to_string());
                }
                out.push(None);
            }
        }
    }

    if !unknown.is_empty() {
        return Err(CoreError::InvalidManifest(format!(
            "Unmapped event codes encountered under strict pure remapping: {:?}",
            unknown
        )));
    }

    let missing: Vec<i32> = expected_classes
        .iter()
        .copied()
        .filter(|c| class_counts.get(c).copied().unwrap_or(0) == 0)
        .collect();
    if !missing.is_empty() {
        return Err(CoreError::InvalidManifest(format!(
            "Label schema non-empty invariant violated: classes {:?} have 0 mapped epochs",
            missing
        )));
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pure_event_remap_no_cascade_and_catches_phantom_class() {
        // Cyclic/cascading event IDs that in-place replacement would destroy (like BCIC IV 2a A04T!)
        let mut map = BTreeMap::new();
        map.insert("769".to_string(), 770);
        map.insert("770".to_string(), 771);
        map.insert("771".to_string(), 769);

        let raw = ["769", "770", "771", "769"];
        let mapped = remap_events_pure(&raw, &map, &[769, 770, 771], true).unwrap();
        assert_eq!(mapped, vec![Some(770), Some(771), Some(769), Some(770)]);

        // Phantom 4th class (like HGD 0-epoch 'tongue' class 3!) MUST hard-fail!
        let mut hgd_map = BTreeMap::new();
        hgd_map.insert("left_hand".into(), 0);
        hgd_map.insert("right_hand".into(), 1);
        hgd_map.insert("feet".into(), 2);
        hgd_map.insert("tongue".into(), 3);
        let raw_hgd = ["left_hand", "right_hand", "feet", "left_hand"];
        let err = remap_events_pure(&raw_hgd, &hgd_map, &[0, 1, 2, 3], true).unwrap_err();
        assert!(err.to_string().contains("[3]"), "unexpected error: {err}");
    }
}
