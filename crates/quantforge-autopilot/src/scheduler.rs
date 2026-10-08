//! Deterministic candidate-family queue with duplicate suppression.

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt::{self, Display, Formatter};

/// A caller-computed SHA-256 digest used as one component of candidate identity.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct Sha256Digest([u8; 32]);

impl Sha256Digest {
    /// Wraps exactly 32 bytes supplied by a SHA-256 implementation.
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Returns the digest bytes.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// Inputs that distinguish one candidate recipe from another.
///
/// Each digest must be computed from canonical, versioned source data by a trusted
/// SHA-256 implementation. This type combines digests for equality; it does not
/// calculate or verify cryptographic hashes.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct CandidateFingerprint {
    pub source_model: Sha256Digest,
    pub transform_recipe: Sha256Digest,
    pub calibration_identifiers: Option<Sha256Digest>,
    pub toolchain: Sha256Digest,
    pub settings: Sha256Digest,
}

/// Candidate family ordering used when selecting the next queued item.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum CandidateFamily {
    GraphOptimization,
    DynamicQuantization,
    StaticQuantization,
    SelectiveQuantization,
    Refinement,
}

/// A deterministic queue. Families follow the declared order; items within a
/// family follow insertion order. A fingerprint is enqueued at most once per run.
#[derive(Debug, Default)]
pub struct CandidateQueue {
    next_order: u64,
    seen: BTreeSet<CandidateFingerprint>,
    pending: BTreeSet<(CandidateFamily, u64, CandidateFingerprint)>,
}

impl CandidateQueue {
    /// Adds a candidate. Returns `false` if its fingerprint was already seen.
    pub fn enqueue(
        &mut self,
        family: CandidateFamily,
        fingerprint: CandidateFingerprint,
    ) -> Result<bool, SequenceExhausted> {
        if self.seen.contains(&fingerprint) {
            return Ok(false);
        }

        let following_order = self.next_order.checked_add(1).ok_or(SequenceExhausted)?;
        let order = self.next_order;
        self.next_order = following_order;
        self.seen.insert(fingerprint);
        self.pending.insert((family, order, fingerprint));
        Ok(true)
    }

    /// Removes and returns the next family-prioritized candidate.
    pub fn pop_next(&mut self) -> Option<(CandidateFamily, CandidateFingerprint)> {
        let next = self.pending.pop_first()?;
        Some((next.0, next.2))
    }

    /// Returns the number of candidates waiting to be evaluated.
    pub fn len(&self) -> usize {
        self.pending.len()
    }

    /// Returns true when no candidate is waiting to be evaluated.
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

/// The queue's insertion sequence has no remaining representable value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SequenceExhausted;

impl Display for SequenceExhausted {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str("candidate queue insertion sequence exhausted")
    }
}

impl Error for SequenceExhausted {}

#[cfg(test)]
mod tests {
    use super::{CandidateFamily as Family, CandidateFingerprint, CandidateQueue, Sha256Digest};

    fn fingerprint(seed: u8) -> CandidateFingerprint {
        CandidateFingerprint {
            source_model: Sha256Digest::from_bytes([seed; 32]),
            transform_recipe: Sha256Digest::from_bytes([seed.wrapping_add(1); 32]),
            calibration_identifiers: Some(Sha256Digest::from_bytes([seed.wrapping_add(2); 32])),
            toolchain: Sha256Digest::from_bytes([seed.wrapping_add(3); 32]),
            settings: Sha256Digest::from_bytes([seed.wrapping_add(4); 32]),
        }
    }

    #[test]
    fn suppresses_duplicate_before_and_after_pop() {
        let mut queue = CandidateQueue::default();
        let candidate = fingerprint(1);

        assert!(queue
            .enqueue(Family::StaticQuantization, candidate)
            .expect("sequence available"));
        assert!(!queue
            .enqueue(Family::DynamicQuantization, candidate)
            .expect("duplicate needs no sequence"));
        assert_eq!(
            queue.pop_next(),
            Some((Family::StaticQuantization, candidate))
        );
        assert!(!queue
            .enqueue(Family::GraphOptimization, candidate)
            .expect("duplicate remains seen after evaluation starts"));
        assert!(queue.is_empty());
    }

    #[test]
    fn orders_families_then_preserves_insertion_order() {
        let mut queue = CandidateQueue::default();
        let later_graph = fingerprint(1);
        let first_dynamic = fingerprint(10);
        let first_graph = fingerprint(20);

        queue
            .enqueue(Family::DynamicQuantization, first_dynamic)
            .expect("sequence available");
        queue
            .enqueue(Family::GraphOptimization, later_graph)
            .expect("sequence available");
        queue
            .enqueue(Family::GraphOptimization, first_graph)
            .expect("sequence available");

        assert_eq!(
            queue.pop_next(),
            Some((Family::GraphOptimization, later_graph))
        );
        assert_eq!(
            queue.pop_next(),
            Some((Family::GraphOptimization, first_graph))
        );
        assert_eq!(
            queue.pop_next(),
            Some((Family::DynamicQuantization, first_dynamic))
        );
        assert!(queue.pop_next().is_none());
    }

    #[test]
    fn distinguishes_any_changed_fingerprint_component() {
        let base = fingerprint(1);
        let mut changed = base;
        changed.calibration_identifiers = None;

        let mut queue = CandidateQueue::default();
        assert!(queue
            .enqueue(Family::DynamicQuantization, base)
            .expect("sequence available"));
        assert!(queue
            .enqueue(Family::DynamicQuantization, changed)
            .expect("different calibration identity is a distinct candidate"));
        assert_eq!(queue.len(), 2);
    }
}
