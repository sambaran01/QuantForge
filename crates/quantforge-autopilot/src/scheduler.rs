//! Deterministic candidate-family queue with duplicate suppression.

use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::io::{self, Read};

/// A SHA-256 digest used as one component of candidate identity.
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

    /// Hashes a byte string with SHA-256.
    pub fn hash_bytes(bytes: &[u8]) -> Self {
        Self(Sha256::digest(bytes).into())
    }

    /// Hashes a stream without loading the complete input into memory.
    pub fn hash_reader(reader: impl Read) -> io::Result<Self> {
        let mut hasher = Sha256::new();
        let mut reader = reader;
        let mut buffer = [0_u8; 64 * 1024];
        loop {
            let read = reader.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            hasher.update(&buffer[..read]);
        }
        Ok(Self(hasher.finalize().into()))
    }
}

/// Inputs that distinguish one candidate recipe from another.
///
/// Recipe and settings byte strings must use canonical, versioned serialization.
/// Large model artifacts can be hashed incrementally with [`Sha256Digest::hash_reader`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct CandidateFingerprint {
    pub source_model: Sha256Digest,
    pub transform_recipe: Sha256Digest,
    pub calibration_identifiers: Option<Sha256Digest>,
    pub toolchain: Sha256Digest,
    pub settings: Sha256Digest,
}

impl CandidateFingerprint {
    /// Computes identity from the bytes of each candidate-defining component.
    ///
    /// Components are hashed independently so changing one cannot be confused
    /// with a different concatenation of adjacent components. Callers must pass
    /// canonical serialization for structured inputs. Calibration identity is
    /// optional for candidates that do not use calibration data.
    pub fn from_components(
        source_model: &[u8],
        transform_recipe: &[u8],
        calibration_identifiers: Option<&[u8]>,
        toolchain: &[u8],
        settings: &[u8],
    ) -> Self {
        Self {
            source_model: Sha256Digest::hash_bytes(source_model),
            transform_recipe: Sha256Digest::hash_bytes(transform_recipe),
            calibration_identifiers: calibration_identifiers.map(Sha256Digest::hash_bytes),
            toolchain: Sha256Digest::hash_bytes(toolchain),
            settings: Sha256Digest::hash_bytes(settings),
        }
    }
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

    #[test]
    fn hashes_candidate_components_with_sha256() {
        let fingerprint = CandidateFingerprint::from_components(
            b"model",
            b"recipe",
            None,
            b"toolchain",
            b"settings",
        );
        assert_eq!(
            fingerprint.source_model.as_bytes(),
            &[
                0x93, 0x72, 0xc4, 0x70, 0xee, 0xad, 0xd5, 0xec, 0xd9, 0xc3, 0xc7, 0x4c, 0x2b, 0x3c,
                0xb6, 0x33, 0xf8, 0xe2, 0xf2, 0xfa, 0xd7, 0x99, 0x25, 0x0a, 0x0f, 0x70, 0xd6, 0x52,
                0xb6, 0xb8, 0x25, 0xe4,
            ]
        );
        assert!(fingerprint.calibration_identifiers.is_none());
        assert_ne!(
            fingerprint,
            CandidateFingerprint::from_components(
                b"model",
                b"recipe",
                Some(b""),
                b"toolchain",
                b"settings"
            )
        );
    }

    #[test]
    fn streaming_hash_matches_byte_hash() {
        let bytes = vec![0x5a; 150_000];
        let streamed = Sha256Digest::hash_reader(bytes.as_slice()).expect("read succeeds");
        assert_eq!(streamed, Sha256Digest::hash_bytes(&bytes));
    }
}
