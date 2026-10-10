//! Transactional SQLite persistence for experiment metadata and lifecycle history.

use crate::artifacts::{ArtifactError, ArtifactRecord, ArtifactStore};
use rusqlite::{params, Connection, OptionalExtension, Transaction};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

const SCHEMA_VERSION: i64 = 5;

/// A validated input used to create a persisted experiment.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ExperimentSpec {
    pub id: String,
    pub configuration: Value,
    pub source_model_sha256: String,
    pub validation_manifest_sha256: String,
    pub calibration_manifest_sha256: Option<String>,
}

impl ExperimentSpec {
    pub fn validate(&self) -> Result<(), StoreError> {
        if self.id.is_empty()
            || self.id.len() > 128
            || !self
                .id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
        {
            return Err(StoreError::InvalidExperimentId);
        }
        if !self.configuration.is_object() {
            return Err(StoreError::ConfigurationMustBeObject);
        }
        if !is_sha256(&self.source_model_sha256)
            || !is_sha256(&self.validation_manifest_sha256)
            || self
                .calibration_manifest_sha256
                .as_ref()
                .is_some_and(|digest| !is_sha256(digest))
        {
            return Err(StoreError::InvalidSha256);
        }
        if self
            .calibration_manifest_sha256
            .as_ref()
            .is_some_and(|digest| digest == &self.validation_manifest_sha256)
        {
            return Err(StoreError::CalibrationValidationManifestSame);
        }
        Ok(())
    }
}

/// Persistent experiment snapshot. Configuration JSON roundtrips without schema loss.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ExperimentRecord {
    pub id: String,
    pub status: ExperimentStatus,
    pub created_at_unix_ms: i64,
    pub updated_at_unix_ms: i64,
    pub configuration: Value,
    pub source_model_sha256: String,
    pub validation_manifest_sha256: String,
    pub calibration_manifest_sha256: Option<String>,
    /// Dedicated, versioned contract snapshot for typed inference experiments.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor_contract: Option<Value>,
    /// Worker protocol used by evaluation, defaulting to v1 for historical rows.
    #[serde(default = "legacy_protocol_version")]
    pub protocol_version: u32,
}

fn legacy_protocol_version() -> u32 {
    1
}

/// Persisted run lifecycle state.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExperimentStatus {
    Queued,
    Running,
    Succeeded,
    Infeasible,
    Failed,
    Cancelled,
}

impl ExperimentStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Infeasible => "infeasible",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

impl std::str::FromStr for ExperimentStatus {
    type Err = StoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "queued" => Ok(Self::Queued),
            "running" => Ok(Self::Running),
            "succeeded" => Ok(Self::Succeeded),
            "infeasible" => Ok(Self::Infeasible),
            "failed" => Ok(Self::Failed),
            "cancelled" => Ok(Self::Cancelled),
            _ => Err(StoreError::CorruptDatabase),
        }
    }
}

/// One immutable status transition event.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ExperimentEvent {
    pub sequence: i64,
    pub status: ExperimentStatus,
    pub occurred_at_unix_ms: i64,
    pub details: Value,
}

/// Artifact metadata attached to an experiment under a named role.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactAttachment {
    pub role: String,
    pub artifact: ArtifactRecord,
}

/// Result of pruning indexed artifacts that have no experiment role references.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ArtifactGcReport {
    /// Artifact index rows removed from SQLite.
    pub index_rows_removed: usize,
    /// Object files removed after the database transaction committed.
    pub files_removed: usize,
    /// Object files already absent when their unreferenced rows were pruned.
    pub files_already_missing: usize,
}

/// SQLite-backed experiment journal. Each store serializes access to its connection;
/// SQLite transactions provide atomic state plus event updates.
pub struct ExperimentStore {
    connection: Mutex<Connection>,
}

impl ExperimentStore {
    /// Opens or creates a database file and applies the supported schema migration.
    pub fn open(path: &Path) -> Result<Self, StoreError> {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent).map_err(StoreError::Io)?;
        }
        let connection = Connection::open(path).map_err(StoreError::Sqlite)?;
        connection
            .busy_timeout(std::time::Duration::from_secs(5))
            .map_err(StoreError::Sqlite)?;
        connection
            .pragma_update(None, "foreign_keys", "ON")
            .map_err(StoreError::Sqlite)?;
        connection
            .pragma_update(None, "journal_mode", "WAL")
            .map_err(StoreError::Sqlite)?;
        migrate(connection)
    }

    /// Inserts a queued experiment and its initial event in one transaction.
    pub fn create(&self, spec: &ExperimentSpec) -> Result<ExperimentRecord, StoreError> {
        spec.validate()?;
        let timestamp = now_unix_ms()?;
        let configuration =
            serde_json::to_string(&spec.configuration).map_err(StoreError::Serialization)?;
        let tensor_contract = spec
            .configuration
            .get("tensor_contract")
            .filter(|value| !value.is_null());
        if let Some(contract) = tensor_contract {
            let typed: crate::input_contract::TensorContractV2 =
                serde_json::from_value(contract.clone()).map_err(StoreError::Serialization)?;
            typed
                .validate()
                .map_err(|_| StoreError::InvalidTensorContract)?;
        }
        let tensor_contract_json = tensor_contract
            .map(serde_json::to_string)
            .transpose()
            .map_err(StoreError::Serialization)?;
        let protocol_version = if tensor_contract_json.is_some() { 2 } else { 1 };
        let connection = self.lock()?;
        let transaction = connection
            .unchecked_transaction()
            .map_err(StoreError::Sqlite)?;
        transaction
            .execute(
                "INSERT INTO experiments (id, status, created_at_unix_ms, updated_at_unix_ms, configuration_json, source_model_sha256, validation_manifest_sha256, calibration_manifest_sha256, tensor_contract_json, protocol_version) VALUES (?1, 'queued', ?2, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    spec.id,
                    timestamp,
                    configuration,
                    spec.source_model_sha256,
                    spec.validation_manifest_sha256,
                    spec.calibration_manifest_sha256,
                    tensor_contract_json,
                    protocol_version,
                ],
            )
            .map_err(StoreError::Sqlite)?;
        insert_event(
            &transaction,
            &spec.id,
            ExperimentStatus::Queued,
            timestamp,
            &serde_json::json!({"source": "created"}),
        )?;
        transaction.commit().map_err(StoreError::Sqlite)?;
        Ok(ExperimentRecord {
            id: spec.id.clone(),
            status: ExperimentStatus::Queued,
            created_at_unix_ms: timestamp,
            updated_at_unix_ms: timestamp,
            configuration: spec.configuration.clone(),
            source_model_sha256: spec.source_model_sha256.clone(),
            validation_manifest_sha256: spec.validation_manifest_sha256.clone(),
            calibration_manifest_sha256: spec.calibration_manifest_sha256.clone(),
            tensor_contract: tensor_contract.cloned(),
            protocol_version,
        })
    }

    /// Transitions an experiment and appends its event atomically.
    pub fn transition(
        &self,
        id: &str,
        next_status: ExperimentStatus,
        details: &Value,
    ) -> Result<ExperimentRecord, StoreError> {
        if !details.is_object() {
            return Err(StoreError::EventDetailsMustBeObject);
        }
        let timestamp = now_unix_ms()?;
        let mut connection = self.lock()?;
        let transaction = connection.transaction().map_err(StoreError::Sqlite)?;
        let mut record = get_record(&transaction, id)?.ok_or(StoreError::UnknownExperiment)?;
        if !is_valid_transition(record.status, next_status) {
            return Err(StoreError::InvalidTransition {
                from: record.status,
                to: next_status,
            });
        }
        transaction
            .execute(
                "UPDATE experiments SET status = ?2, updated_at_unix_ms = ?3 WHERE id = ?1",
                params![id, next_status.as_str(), timestamp],
            )
            .map_err(StoreError::Sqlite)?;
        insert_event(&transaction, id, next_status, timestamp, details)?;
        transaction.commit().map_err(StoreError::Sqlite)?;
        record.status = next_status;
        record.updated_at_unix_ms = timestamp;
        Ok(record)
    }

    /// Appends a progress event without changing the experiment's current status.
    /// The status read and event insert share one transaction so worker-stage evidence
    /// cannot be appended against a stale lifecycle state.
    pub fn record_event(&self, id: &str, details: &Value) -> Result<ExperimentEvent, StoreError> {
        if !details.is_object() {
            return Err(StoreError::EventDetailsMustBeObject);
        }
        let timestamp = now_unix_ms()?;
        let mut connection = self.lock()?;
        let transaction = connection.transaction().map_err(StoreError::Sqlite)?;
        let record = get_record(&transaction, id)?.ok_or(StoreError::UnknownExperiment)?;
        insert_event(&transaction, id, record.status, timestamp, details)?;
        let sequence = transaction
            .query_row(
                "SELECT MAX(sequence) FROM experiment_events WHERE experiment_id = ?1",
                [id],
                |row| row.get(0),
            )
            .map_err(StoreError::Sqlite)?;
        transaction.commit().map_err(StoreError::Sqlite)?;
        Ok(ExperimentEvent {
            sequence,
            status: record.status,
            occurred_at_unix_ms: timestamp,
            details: details.clone(),
        })
    }

    /// Loads one experiment or returns `None` when the ID is unknown.
    pub fn get(&self, id: &str) -> Result<Option<ExperimentRecord>, StoreError> {
        get_record(&*self.lock()?, id)
    }

    /// Lists queued/running experiments for startup recovery, ordered reproducibly.
    pub fn list_incomplete(&self) -> Result<Vec<ExperimentRecord>, StoreError> {
        let connection = self.lock()?;
        let mut statement = connection
            .prepare("SELECT id, status, created_at_unix_ms, updated_at_unix_ms, configuration_json, source_model_sha256, validation_manifest_sha256, calibration_manifest_sha256, tensor_contract_json, protocol_version FROM experiments WHERE status IN ('queued','running') ORDER BY created_at_unix_ms, id")
            .map_err(StoreError::Sqlite)?;
        let rows = statement
            .query_map([], map_record)
            .map_err(StoreError::Sqlite)?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(StoreError::Sqlite)
    }

    /// Lists all experiments newest first, with ID as a stable tie-breaker.
    pub fn list_all(&self) -> Result<Vec<ExperimentRecord>, StoreError> {
        let connection = self.lock()?;
        let mut statement = connection
            .prepare("SELECT id, status, created_at_unix_ms, updated_at_unix_ms, configuration_json, source_model_sha256, validation_manifest_sha256, calibration_manifest_sha256, tensor_contract_json, protocol_version FROM experiments ORDER BY created_at_unix_ms DESC, id")
            .map_err(StoreError::Sqlite)?;
        let rows = statement
            .query_map([], map_record)
            .map_err(StoreError::Sqlite)?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(StoreError::Sqlite)
    }

    /// Marks journal entries left queued/running by a process interruption as failed.
    /// This records an explicit recovery event; it does not claim that work was resumed.
    pub fn recover_interrupted(&self) -> Result<Vec<ExperimentRecord>, StoreError> {
        let incomplete = self.list_incomplete()?;
        incomplete
            .iter()
            .map(|record| {
                self.transition(
                    &record.id,
                    ExperimentStatus::Failed,
                    &serde_json::json!({
                        "reason": "process_interrupted",
                        "recovery": "explicit_cli_recovery",
                        "previous_status": record.status,
                    }),
                )
            })
            .collect()
    }

    /// Returns append-only lifecycle events in sequence order.
    pub fn events(&self, id: &str) -> Result<Vec<ExperimentEvent>, StoreError> {
        let connection = self.lock()?;
        let mut statement = connection
            .prepare("SELECT sequence, status, occurred_at_unix_ms, details_json FROM experiment_events WHERE experiment_id = ?1 ORDER BY sequence")
            .map_err(StoreError::Sqlite)?;
        let rows = statement
            .query_map([id], |row| {
                let status_text: String = row.get(1)?;
                let details_text: String = row.get(3)?;
                let status = status_text.parse().map_err(|_| {
                    rusqlite::Error::FromSqlConversionFailure(
                        1,
                        rusqlite::types::Type::Text,
                        Box::new(std::io::Error::other("invalid experiment status")),
                    )
                })?;
                let details = serde_json::from_str(&details_text).map_err(|error| {
                    rusqlite::Error::FromSqlConversionFailure(
                        3,
                        rusqlite::types::Type::Text,
                        Box::new(error),
                    )
                })?;
                Ok(ExperimentEvent {
                    sequence: row.get(0)?,
                    status,
                    occurred_at_unix_ms: row.get(2)?,
                    details,
                })
            })
            .map_err(StoreError::Sqlite)?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(StoreError::Sqlite)
    }

    /// Saves a validated candidate comparison snapshot for an existing experiment.
    /// Re-saving the same candidate ID replaces its current snapshot atomically.
    pub fn save_candidate_record(
        &self,
        experiment_id: &str,
        candidate_id: &str,
        record: &Value,
    ) -> Result<(), StoreError> {
        if !valid_store_id(candidate_id)
            || !record.is_object()
            || record.get("candidate_id").and_then(Value::as_str) != Some(candidate_id)
            || !record
                .get("state")
                .and_then(Value::as_str)
                .is_some_and(|state| {
                    matches!(
                        state,
                        "pending"
                            | "running"
                            | "validated"
                            | "feasible"
                            | "rejected"
                            | "unsupported"
                            | "failed"
                            | "cancelled"
                            | "timed_out"
                    )
                })
        {
            return Err(StoreError::InvalidCandidateRecord);
        }
        let encoded = serde_json::to_string(record).map_err(StoreError::Serialization)?;
        let timestamp = now_unix_ms()?;
        let mut connection = self.lock()?;
        let transaction = connection.transaction().map_err(StoreError::Sqlite)?;
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM experiments WHERE id = ?1)",
                [experiment_id],
                |row| row.get(0),
            )
            .map_err(StoreError::Sqlite)?;
        if !exists {
            return Err(StoreError::UnknownExperiment);
        }
        transaction.execute(
            "INSERT INTO candidate_records (experiment_id, candidate_id, record_json, updated_at_unix_ms) VALUES (?1, ?2, ?3, ?4) ON CONFLICT(experiment_id, candidate_id) DO UPDATE SET record_json = excluded.record_json, updated_at_unix_ms = excluded.updated_at_unix_ms",
            params![experiment_id, candidate_id, encoded, timestamp],
        ).map_err(StoreError::Sqlite)?;
        transaction.commit().map_err(StoreError::Sqlite)
    }

    /// Loads candidate snapshots in stable candidate ID order.
    pub fn candidate_records(&self, experiment_id: &str) -> Result<Vec<Value>, StoreError> {
        let connection = self.lock()?;
        let mut statement = connection.prepare(
            "SELECT record_json FROM candidate_records WHERE experiment_id = ?1 ORDER BY candidate_id",
        ).map_err(StoreError::Sqlite)?;
        let rows = statement
            .query_map([experiment_id], |row| {
                let value: String = row.get(0)?;
                serde_json::from_str(&value).map_err(|error| {
                    rusqlite::Error::FromSqlConversionFailure(
                        0,
                        rusqlite::types::Type::Text,
                        Box::new(error),
                    )
                })
            })
            .map_err(StoreError::Sqlite)?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(StoreError::Sqlite)
    }

    /// Stores measured ONNX Runtime profiling evidence without changing benchmark records.
    pub fn save_operator_profile(
        &self,
        profile_id: &str,
        experiment_id: Option<&str>,
        model_sha256: &str,
        candidate_id: &str,
        profile: &Value,
    ) -> Result<(), StoreError> {
        if !valid_store_id(profile_id)
            || !valid_store_id(candidate_id)
            || !is_sha256(model_sha256)
            || !profile.is_object()
            || profile.get("schema_version").and_then(Value::as_u64) != Some(1)
            || profile.get("operators").and_then(Value::as_array).is_none()
        {
            return Err(StoreError::InvalidOperatorProfile);
        }
        let encoded = serde_json::to_string(profile).map_err(StoreError::Serialization)?;
        let mut connection = self.lock()?;
        let transaction = connection.transaction().map_err(StoreError::Sqlite)?;
        if let Some(id) = experiment_id {
            let exists: bool = transaction
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM experiments WHERE id = ?1)",
                    [id],
                    |row| row.get(0),
                )
                .map_err(StoreError::Sqlite)?;
            if !exists {
                return Err(StoreError::UnknownExperiment);
            }
        }
        transaction.execute(
            "INSERT INTO operator_profiles (profile_id, experiment_id, model_sha256, candidate_id, profile_json, created_at_unix_ms) VALUES (?1, ?2, ?3, ?4, ?5, ?6) ON CONFLICT(profile_id) DO UPDATE SET experiment_id=excluded.experiment_id, model_sha256=excluded.model_sha256, candidate_id=excluded.candidate_id, profile_json=excluded.profile_json, created_at_unix_ms=excluded.created_at_unix_ms",
            params![profile_id, experiment_id, model_sha256, candidate_id, encoded, now_unix_ms()?],
        ).map_err(StoreError::Sqlite)?;
        transaction.commit().map_err(StoreError::Sqlite)
    }

    /// Restores structured profile evidence by its stable profile identity.
    pub fn operator_profile(&self, profile_id: &str) -> Result<Option<Value>, StoreError> {
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT profile_json FROM operator_profiles WHERE profile_id=?1",
                [profile_id],
                |row| {
                    let encoded: String = row.get(0)?;
                    serde_json::from_str(&encoded).map_err(|error| {
                        rusqlite::Error::FromSqlConversionFailure(
                            0,
                            rusqlite::types::Type::Text,
                            Box::new(error),
                        )
                    })
                },
            )
            .optional()
            .map_err(StoreError::Sqlite)
    }

    pub fn operator_profiles(&self, experiment_id: &str) -> Result<Vec<Value>, StoreError> {
        let connection = self.lock()?;
        let mut statement = connection.prepare("SELECT profile_json FROM operator_profiles WHERE experiment_id=?1 ORDER BY created_at_unix_ms, profile_id").map_err(StoreError::Sqlite)?;
        let rows = statement
            .query_map([experiment_id], |row| {
                let encoded: String = row.get(0)?;
                serde_json::from_str(&encoded).map_err(|error| {
                    rusqlite::Error::FromSqlConversionFailure(
                        0,
                        rusqlite::types::Type::Text,
                        Box::new(error),
                    )
                })
            })
            .map_err(StoreError::Sqlite)?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(StoreError::Sqlite)
    }

    /// Verifies a digest-derived object and atomically associates it with one experiment role.
    pub fn attach_artifact(
        &self,
        artifact_store: &ArtifactStore,
        experiment_id: &str,
        role: &str,
        artifact: &ArtifactRecord,
    ) -> Result<(), StoreError> {
        if role.is_empty()
            || role.len() > 64
            || !role.bytes().all(|byte| {
                byte.is_ascii_lowercase()
                    || byte.is_ascii_digit()
                    || matches!(byte, b'-' | b'_' | b'.')
            })
        {
            return Err(StoreError::InvalidArtifactRole);
        }
        if !is_sha256(&artifact.sha256)
            || artifact.relative_path != format!("{}/{}", &artifact.sha256[..2], artifact.sha256)
        {
            return Err(StoreError::InvalidArtifactRecord);
        }
        let byte_size =
            i64::try_from(artifact.byte_size).map_err(|_| StoreError::InvalidArtifactRecord)?;
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(StoreError::Sqlite)?;
        artifact_store
            .verify_record(artifact)
            .map_err(StoreError::ArtifactVerification)?;
        transaction
            .execute(
                "INSERT INTO artifacts (sha256, byte_size, relative_path) VALUES (?1, ?2, ?3) ON CONFLICT(sha256) DO NOTHING",
                params![artifact.sha256, byte_size, artifact.relative_path],
            )
            .map_err(StoreError::Sqlite)?;
        let stored = transaction
            .query_row(
                "SELECT byte_size, relative_path FROM artifacts WHERE sha256 = ?1",
                [&artifact.sha256],
                |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)),
            )
            .map_err(StoreError::Sqlite)?;
        if stored.0 != byte_size || stored.1 != artifact.relative_path {
            return Err(StoreError::ArtifactMetadataConflict);
        }
        let existing_role: Option<String> = transaction
            .query_row(
                "SELECT artifact_sha256 FROM experiment_artifacts WHERE experiment_id = ?1 AND role = ?2",
                params![experiment_id, role],
                |row| row.get(0),
            )
            .optional()
            .map_err(StoreError::Sqlite)?;
        if let Some(existing) = existing_role {
            if existing == artifact.sha256 {
                transaction.commit().map_err(StoreError::Sqlite)?;
                return Ok(());
            }
            return Err(StoreError::ArtifactRoleAlreadyBound);
        }
        transaction
            .execute(
                "INSERT INTO experiment_artifacts (experiment_id, role, artifact_sha256) VALUES (?1, ?2, ?3)",
                params![experiment_id, role, artifact.sha256],
            )
            .map_err(StoreError::Sqlite)?;
        transaction.commit().map_err(StoreError::Sqlite)
    }

    /// Lists experiment artifacts in stable role order.
    pub fn artifacts(&self, experiment_id: &str) -> Result<Vec<ArtifactAttachment>, StoreError> {
        let connection = self.lock()?;
        let mut statement = connection
            .prepare("SELECT ea.role, a.sha256, a.byte_size, a.relative_path FROM experiment_artifacts ea JOIN artifacts a ON a.sha256 = ea.artifact_sha256 WHERE ea.experiment_id = ?1 ORDER BY ea.role")
            .map_err(StoreError::Sqlite)?;
        let rows = statement
            .query_map([experiment_id], |row| {
                let byte_size: i64 = row.get(2)?;
                let byte_size = u64::try_from(byte_size).map_err(|_| {
                    rusqlite::Error::FromSqlConversionFailure(
                        2,
                        rusqlite::types::Type::Integer,
                        Box::new(std::io::Error::other("negative artifact size")),
                    )
                })?;
                Ok(ArtifactAttachment {
                    role: row.get(0)?,
                    artifact: ArtifactRecord {
                        sha256: row.get(1)?,
                        byte_size,
                        relative_path: row.get(3)?,
                    },
                })
            })
            .map_err(StoreError::Sqlite)?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(StoreError::Sqlite)
    }

    /// Sweeps aged digest objects absent from SQLite while holding a write transaction,
    /// preventing an artifact attachment from racing the filesystem scan.
    pub fn sweep_unindexed_artifacts(
        &self,
        artifact_store: &ArtifactStore,
        minimum_age: std::time::Duration,
    ) -> Result<usize, StoreError> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(StoreError::Sqlite)?;
        let indexed = {
            let mut statement = transaction
                .prepare("SELECT sha256 FROM artifacts ORDER BY sha256")
                .map_err(StoreError::Sqlite)?;
            let rows = statement
                .query_map([], |row| row.get(0))
                .map_err(StoreError::Sqlite)?;
            rows.collect::<Result<std::collections::HashSet<String>, _>>()
                .map_err(StoreError::Sqlite)?
        };
        let removed = artifact_store
            .sweep_unindexed(&indexed, minimum_age)
            .map_err(StoreError::ArtifactVerification)?;
        transaction.commit().map_err(StoreError::Sqlite)?;
        Ok(removed)
    }

    /// Prunes indexed artifact rows with no experiment references, then removes their objects.
    /// Holding an immediate SQLite transaction prevents a concurrent attachment from racing the
    /// selection. The transaction commits before files are removed, so a crash leaves only an
    /// unindexed object that a later dedicated filesystem sweep can safely identify.
    pub fn collect_unreferenced_artifacts(
        &self,
        artifact_store: &ArtifactStore,
    ) -> Result<ArtifactGcReport, StoreError> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(StoreError::Sqlite)?;
        let records = {
            let mut statement = transaction
                .prepare("SELECT a.sha256, a.byte_size, a.relative_path FROM artifacts a WHERE NOT EXISTS (SELECT 1 FROM experiment_artifacts ea WHERE ea.artifact_sha256 = a.sha256) ORDER BY a.sha256")
                .map_err(StoreError::Sqlite)?;
            let rows = statement
                .query_map([], |row| {
                    let byte_size: i64 = row.get(1)?;
                    let byte_size = u64::try_from(byte_size).map_err(|_| {
                        rusqlite::Error::FromSqlConversionFailure(
                            1,
                            rusqlite::types::Type::Integer,
                            Box::new(std::io::Error::other("negative artifact size")),
                        )
                    })?;
                    Ok(ArtifactRecord {
                        sha256: row.get(0)?,
                        byte_size,
                        relative_path: row.get(2)?,
                    })
                })
                .map_err(StoreError::Sqlite)?;
            rows.collect::<Result<Vec<_>, _>>()
                .map_err(StoreError::Sqlite)?
        };
        let index_rows_removed = transaction
            .execute("DELETE FROM artifacts WHERE NOT EXISTS (SELECT 1 FROM experiment_artifacts ea WHERE ea.artifact_sha256 = artifacts.sha256)", [])
            .map_err(StoreError::Sqlite)?;
        transaction.commit().map_err(StoreError::Sqlite)?;

        let mut report = ArtifactGcReport {
            index_rows_removed,
            ..ArtifactGcReport::default()
        };
        for record in records {
            if artifact_store
                .remove_record(&record)
                .map_err(StoreError::ArtifactVerification)?
            {
                report.files_removed += 1;
            } else {
                report.files_already_missing += 1;
            }
        }
        Ok(report)
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Connection>, StoreError> {
        self.connection.lock().map_err(|_| StoreError::Poisoned)
    }
}

fn migrate(connection: Connection) -> Result<ExperimentStore, StoreError> {
    let mut version: i64 = connection
        .pragma_query_value(None, "user_version", |row| row.get(0))
        .map_err(StoreError::Sqlite)?;
    if version > SCHEMA_VERSION {
        return Err(StoreError::UnsupportedSchema(version));
    }
    if version == 0 {
        connection
            .execute_batch(
                "BEGIN IMMEDIATE;
                CREATE TABLE experiments (
                    id TEXT PRIMARY KEY NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('queued','running','succeeded','infeasible','failed','cancelled')),
                    created_at_unix_ms INTEGER NOT NULL,
                    updated_at_unix_ms INTEGER NOT NULL,
                    configuration_json TEXT NOT NULL CHECK (json_valid(configuration_json)),
                    source_model_sha256 TEXT NOT NULL CHECK (length(source_model_sha256) = 64),
                    validation_manifest_sha256 TEXT NOT NULL CHECK (length(validation_manifest_sha256) = 64),
                    calibration_manifest_sha256 TEXT CHECK (calibration_manifest_sha256 IS NULL OR length(calibration_manifest_sha256) = 64)
                );
                CREATE TABLE experiment_events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
                    status TEXT NOT NULL CHECK (status IN ('queued','running','succeeded','infeasible','failed','cancelled')),
                    occurred_at_unix_ms INTEGER NOT NULL,
                    details_json TEXT NOT NULL CHECK (json_valid(details_json))
                );
                CREATE INDEX experiments_status_created ON experiments(status, created_at_unix_ms, id);
                CREATE INDEX experiment_events_by_experiment ON experiment_events(experiment_id, sequence);
                PRAGMA user_version = 1;
                COMMIT;",
            )
            .map_err(StoreError::Sqlite)?;
        version = 1;
    }
    if version == 1 {
        connection
            .execute_batch(
                "BEGIN IMMEDIATE;
                CREATE TABLE artifacts (
                    sha256 TEXT PRIMARY KEY NOT NULL CHECK (length(sha256) = 64),
                    byte_size INTEGER NOT NULL CHECK (byte_size >= 0),
                    relative_path TEXT NOT NULL UNIQUE
                );
                CREATE TABLE experiment_artifacts (
                    experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK (length(role) BETWEEN 1 AND 64),
                    artifact_sha256 TEXT NOT NULL REFERENCES artifacts(sha256),
                    PRIMARY KEY (experiment_id, role)
                );
                CREATE INDEX experiment_artifacts_by_digest ON experiment_artifacts(artifact_sha256);
                PRAGMA user_version = 2;
                COMMIT;",
            )
            .map_err(StoreError::Sqlite)?;
    }
    if version < 3 {
        connection.execute_batch(
            "BEGIN IMMEDIATE;
            CREATE TABLE candidate_records (
                experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
                candidate_id TEXT NOT NULL CHECK (length(candidate_id) BETWEEN 1 AND 128),
                record_json TEXT NOT NULL CHECK (json_valid(record_json) AND json_type(record_json) = 'object'),
                updated_at_unix_ms INTEGER NOT NULL,
                PRIMARY KEY (experiment_id, candidate_id)
            );
            PRAGMA user_version = 3;
            COMMIT;"
        ).map_err(StoreError::Sqlite)?;
        version = 3;
    }
    if version < 4 {
        connection.execute_batch(
            "BEGIN IMMEDIATE;
            ALTER TABLE experiments ADD COLUMN tensor_contract_json TEXT CHECK (tensor_contract_json IS NULL OR (json_valid(tensor_contract_json) AND json_type(tensor_contract_json) = 'object'));
            ALTER TABLE experiments ADD COLUMN protocol_version INTEGER NOT NULL DEFAULT 1 CHECK (protocol_version IN (1,2));
            PRAGMA user_version = 4;
            COMMIT;"
        ).map_err(StoreError::Sqlite)?;
        version = 4;
    }
    if version < 5 {
        connection.execute_batch(
            "BEGIN IMMEDIATE;
            CREATE TABLE operator_profiles (
                profile_id TEXT PRIMARY KEY NOT NULL CHECK (length(profile_id) BETWEEN 1 AND 128),
                experiment_id TEXT REFERENCES experiments(id) ON DELETE CASCADE,
                model_sha256 TEXT NOT NULL CHECK (length(model_sha256) = 64),
                candidate_id TEXT NOT NULL CHECK (length(candidate_id) BETWEEN 1 AND 128),
                profile_json TEXT NOT NULL CHECK (json_valid(profile_json) AND json_type(profile_json) = 'object'),
                created_at_unix_ms INTEGER NOT NULL
            );
            CREATE INDEX operator_profiles_by_experiment ON operator_profiles(experiment_id, created_at_unix_ms);
            PRAGMA user_version = 5;
            COMMIT;"
        ).map_err(StoreError::Sqlite)?;
    }
    Ok(ExperimentStore {
        connection: Mutex::new(connection),
    })
}

fn get_record(connection: &Connection, id: &str) -> Result<Option<ExperimentRecord>, StoreError> {
    connection
        .query_row(
            "SELECT id, status, created_at_unix_ms, updated_at_unix_ms, configuration_json, source_model_sha256, validation_manifest_sha256, calibration_manifest_sha256, tensor_contract_json, protocol_version FROM experiments WHERE id = ?1",
            [id],
            map_record,
        )
        .optional()
        .map_err(StoreError::Sqlite)
}

fn map_record(row: &rusqlite::Row<'_>) -> rusqlite::Result<ExperimentRecord> {
    let status_text: String = row.get(1)?;
    let configuration_text: String = row.get(4)?;
    let status = status_text.parse().map_err(|_| {
        rusqlite::Error::FromSqlConversionFailure(
            1,
            rusqlite::types::Type::Text,
            Box::new(std::io::Error::other("invalid experiment status")),
        )
    })?;
    let configuration = serde_json::from_str(&configuration_text).map_err(|error| {
        rusqlite::Error::FromSqlConversionFailure(4, rusqlite::types::Type::Text, Box::new(error))
    })?;
    let contract_text: Option<String> = row.get(8)?;
    let tensor_contract = contract_text
        .map(|text| serde_json::from_str(&text))
        .transpose()
        .map_err(|error| {
            rusqlite::Error::FromSqlConversionFailure(
                8,
                rusqlite::types::Type::Text,
                Box::new(error),
            )
        })?;
    let protocol_version = row.get::<_, i64>(9)?;
    let protocol_version = u32::try_from(protocol_version).map_err(|_| {
        rusqlite::Error::FromSqlConversionFailure(
            9,
            rusqlite::types::Type::Integer,
            Box::new(std::io::Error::other("invalid worker protocol version")),
        )
    })?;
    Ok(ExperimentRecord {
        id: row.get(0)?,
        status,
        created_at_unix_ms: row.get(2)?,
        updated_at_unix_ms: row.get(3)?,
        configuration,
        source_model_sha256: row.get(5)?,
        validation_manifest_sha256: row.get(6)?,
        calibration_manifest_sha256: row.get(7)?,
        tensor_contract,
        protocol_version,
    })
}

fn insert_event(
    transaction: &Transaction<'_>,
    id: &str,
    status: ExperimentStatus,
    timestamp: i64,
    details: &Value,
) -> Result<(), StoreError> {
    let details = serde_json::to_string(details).map_err(StoreError::Serialization)?;
    transaction
        .execute(
            "INSERT INTO experiment_events (experiment_id, status, occurred_at_unix_ms, details_json) VALUES (?1, ?2, ?3, ?4)",
            params![id, status.as_str(), timestamp, details],
        )
        .map(|_| ())
        .map_err(StoreError::Sqlite)
}

fn is_valid_transition(from: ExperimentStatus, to: ExperimentStatus) -> bool {
    matches!(
        (from, to),
        (ExperimentStatus::Queued, ExperimentStatus::Running)
            | (ExperimentStatus::Queued, ExperimentStatus::Failed)
            | (ExperimentStatus::Queued, ExperimentStatus::Cancelled)
            | (ExperimentStatus::Running, ExperimentStatus::Succeeded)
            | (ExperimentStatus::Running, ExperimentStatus::Infeasible)
            | (ExperimentStatus::Running, ExperimentStatus::Failed)
            | (ExperimentStatus::Running, ExperimentStatus::Cancelled)
    )
}

fn now_unix_ms() -> Result<i64, StoreError> {
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| StoreError::ClockBeforeEpoch)?;
    i64::try_from(duration.as_millis()).map_err(|_| StoreError::ClockOutOfRange)
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn valid_store_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}

#[derive(Debug)]
pub enum StoreError {
    Io(std::io::Error),
    Sqlite(rusqlite::Error),
    Serialization(serde_json::Error),
    ArtifactVerification(ArtifactError),
    InvalidExperimentId,
    ConfigurationMustBeObject,
    InvalidTensorContract,
    InvalidSha256,
    InvalidArtifactRole,
    InvalidArtifactRecord,
    ArtifactMetadataConflict,
    ArtifactRoleAlreadyBound,
    CalibrationValidationManifestSame,
    EventDetailsMustBeObject,
    InvalidCandidateRecord,
    InvalidOperatorProfile,
    UnknownExperiment,
    InvalidTransition {
        from: ExperimentStatus,
        to: ExperimentStatus,
    },
    UnsupportedSchema(i64),
    CorruptDatabase,
    Poisoned,
    ClockBeforeEpoch,
    ClockOutOfRange,
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "experiment store filesystem error: {error}"),
            Self::Sqlite(error) => write!(f, "experiment store database error: {error}"),
            Self::Serialization(error) => write!(f, "experiment metadata serialization failed: {error}"),
            Self::ArtifactVerification(error) => write!(f, "could not verify experiment artifact: {error}"),
            Self::InvalidExperimentId => f.write_str("experiment ID must contain 1..=128 ASCII letters, digits, '.', '_' or '-'"),
            Self::ConfigurationMustBeObject => f.write_str("experiment configuration must be a JSON object"),
            Self::InvalidTensorContract => f.write_str("experiment tensor_contract is malformed or unsupported"),
            Self::InvalidSha256 => f.write_str("experiment model and dataset fingerprints must be lowercase SHA-256 hex"),
            Self::InvalidArtifactRole => f.write_str("artifact role must contain 1..=64 lowercase ASCII letters, digits, '.', '_' or '-'"),
            Self::InvalidArtifactRecord => f.write_str("artifact metadata has an invalid digest, path, or byte size"),
            Self::ArtifactMetadataConflict => f.write_str("stored artifact metadata conflicts with an existing digest"),
            Self::ArtifactRoleAlreadyBound => f.write_str("artifact role is already bound to another digest for this experiment"),
            Self::CalibrationValidationManifestSame => f.write_str("calibration and validation manifests must have different hashes"),
            Self::EventDetailsMustBeObject => f.write_str("experiment event details must be a JSON object"),
            Self::InvalidCandidateRecord => f.write_str("candidate record must be an object with a matching candidate_id and supported state"),
            Self::InvalidOperatorProfile => f.write_str("operator profile requires a valid identity, model hash, candidate ID, and schema-v1 operator data"),
            Self::UnknownExperiment => f.write_str("experiment ID does not exist"),
            Self::InvalidTransition { from, to } => write!(f, "experiment cannot transition from {from:?} to {to:?}"),
            Self::UnsupportedSchema(version) => write!(f, "database schema version {version} is newer than supported version {SCHEMA_VERSION}"),
            Self::CorruptDatabase => f.write_str("experiment database contains an unknown status value"),
            Self::Poisoned => f.write_str("experiment store lock was poisoned"),
            Self::ClockBeforeEpoch => f.write_str("system clock is before the Unix epoch"),
            Self::ClockOutOfRange => f.write_str("system clock timestamp is out of range"),
        }
    }
}

impl std::error::Error for StoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Sqlite(error) => Some(error),
            Self::Serialization(error) => Some(error),
            Self::ArtifactVerification(error) => Some(error),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ExperimentSpec, ExperimentStatus, ExperimentStore, StoreError};
    use crate::artifacts::ArtifactStore;
    use rusqlite::Connection;
    use serde_json::json;
    use std::path::PathBuf;

    fn temp_db() -> PathBuf {
        std::env::temp_dir().join(format!(
            "quantforge-store-{}-{}.sqlite",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ))
    }

    fn spec(id: &str) -> ExperimentSpec {
        ExperimentSpec {
            id: id.to_owned(),
            configuration: json!({"objective": "p50-latency", "seed": 42}),
            source_model_sha256: "a".repeat(64),
            validation_manifest_sha256: "b".repeat(64),
            calibration_manifest_sha256: Some("c".repeat(64)),
        }
    }

    #[test]
    fn persists_lifecycle_atomically_and_filters_incomplete_runs() {
        let path = temp_db();
        let store = ExperimentStore::open(&path).expect("open store");
        let created = store.create(&spec("run-1")).expect("create experiment");
        assert_eq!(created.status, ExperimentStatus::Queued);
        store
            .transition(
                "run-1",
                ExperimentStatus::Running,
                &json!({"worker": "started"}),
            )
            .expect("start run");
        assert_eq!(store.list_incomplete().expect("incomplete").len(), 1);
        assert_eq!(store.list_all().expect("history").len(), 1);
        store
            .transition(
                "run-1",
                ExperimentStatus::Succeeded,
                &json!({"result": "done"}),
            )
            .expect("complete run");
        assert!(store.list_incomplete().expect("incomplete").is_empty());
        let history = store.list_all().expect("history");
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].status, ExperimentStatus::Succeeded);
        assert_eq!(store.events("run-1").expect("events").len(), 3);
        drop(store);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn appends_progress_events_without_changing_experiment_status() {
        let path = temp_db();
        let store = ExperimentStore::open(&path).expect("store");
        store
            .create(&ExperimentSpec {
                id: "progress-run".into(),
                configuration: serde_json::json!({"workflow":"optimize"}),
                source_model_sha256: "a".repeat(64),
                validation_manifest_sha256: "b".repeat(64),
                calibration_manifest_sha256: Some("c".repeat(64)),
            })
            .expect("experiment");
        store
            .transition(
                "progress-run",
                ExperimentStatus::Running,
                &serde_json::json!({}),
            )
            .expect("running");
        let event = store
            .record_event(
                "progress-run",
                &serde_json::json!({"candidate_id":"static-1","stage":"quantizing"}),
            )
            .expect("append progress");
        assert_eq!(event.status, ExperimentStatus::Running);
        assert_eq!(event.details["stage"], "quantizing");
        assert_eq!(
            store.get("progress-run").expect("read").unwrap().status,
            ExperimentStatus::Running
        );
        let history = store.events("progress-run").expect("history");
        assert_eq!(
            history.last().expect("progress event").details["candidate_id"],
            "static-1"
        );
        drop(store);
        std::fs::remove_file(path).expect("cleanup");
    }

    #[test]
    fn candidate_snapshots_roundtrip_upsert_and_require_experiment() {
        let path = temp_db();
        let store = ExperimentStore::open(&path).expect("open store");
        store.create(&spec("run-candidates")).expect("create");
        let first = json!({"candidate_id":"dynamic-1","state":"validated","latency":12.0});
        store
            .save_candidate_record("run-candidates", "dynamic-1", &first)
            .expect("save");
        let updated = json!({"candidate_id":"dynamic-1","state":"feasible","latency":10.0});
        store
            .save_candidate_record("run-candidates", "dynamic-1", &updated)
            .expect("upsert");
        let second = json!({"candidate_id":"static-2","state":"rejected"});
        store
            .save_candidate_record("run-candidates", "static-2", &second)
            .expect("save second");
        let unsupported = json!({"candidate_id":"unsupported-3","state":"unsupported"});
        store
            .save_candidate_record("run-candidates", "unsupported-3", &unsupported)
            .expect("save unsupported outcome");
        let timed_out = json!({"candidate_id":"timed-out-4","state":"timed_out"});
        store
            .save_candidate_record("run-candidates", "timed-out-4", &timed_out)
            .expect("save timed out outcome");
        assert_eq!(
            store.candidate_records("run-candidates").expect("load"),
            vec![updated, second, timed_out, unsupported]
        );
        assert!(matches!(
            store.save_candidate_record(
                "missing",
                "id",
                &json!({"candidate_id":"id","state":"pending"})
            ),
            Err(StoreError::UnknownExperiment)
        ));
        assert!(matches!(
            store.save_candidate_record("run-candidates", "different", &first),
            Err(StoreError::InvalidCandidateRecord)
        ));
        drop(store);
        let reopened = ExperimentStore::open(&path).expect("reopen");
        assert_eq!(
            reopened
                .candidate_records("run-candidates")
                .expect("persisted")
                .len(),
            4
        );
        drop(reopened);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_invalid_transitions_without_mutating_state_or_history() {
        let path = temp_db();
        let store = ExperimentStore::open(&path).expect("open store");
        store.create(&spec("run-2")).expect("create");
        assert!(matches!(
            store.transition("run-2", ExperimentStatus::Succeeded, &json!({})),
            Err(StoreError::InvalidTransition { .. })
        ));
        assert_eq!(store.events("run-2").expect("events").len(), 1);
        assert_eq!(
            store.get("run-2").expect("record").expect("present").status,
            ExperimentStatus::Queued
        );
        drop(store);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn recovers_queued_and_running_runs_after_reopening() {
        let path = temp_db();
        {
            let store = ExperimentStore::open(&path).expect("open store");
            store.create(&spec("run-a")).expect("create queued");
            store.create(&spec("run-b")).expect("create running");
            store
                .transition("run-b", ExperimentStatus::Running, &json!({}))
                .expect("start");
        }
        let reopened = ExperimentStore::open(&path).expect("reopen store");
        let incomplete = reopened.list_incomplete().expect("recoverable runs");
        assert_eq!(incomplete.len(), 2);
        assert_eq!(incomplete[0].id, "run-a");
        assert_eq!(incomplete[1].id, "run-b");
        drop(reopened);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn explicit_recovery_marks_only_incomplete_runs_failed_with_reason() {
        let path = temp_db();
        let store = ExperimentStore::open(&path).expect("open store");
        store.create(&spec("queued-run")).expect("create queued");
        store.create(&spec("running-run")).expect("create running");
        store
            .transition("running-run", ExperimentStatus::Running, &json!({}))
            .expect("start run");
        store
            .create(&spec("complete-run"))
            .expect("create completed fixture");
        store
            .transition("complete-run", ExperimentStatus::Running, &json!({}))
            .expect("start completed fixture");
        store
            .transition("complete-run", ExperimentStatus::Succeeded, &json!({}))
            .expect("complete fixture");

        let recovered = store.recover_interrupted().expect("recover incomplete");
        assert_eq!(recovered.len(), 2);
        assert!(recovered
            .iter()
            .all(|record| record.status == ExperimentStatus::Failed));
        assert!(store.list_incomplete().expect("incomplete").is_empty());
        for id in ["queued-run", "running-run"] {
            let events = store.events(id).expect("events");
            assert_eq!(
                events.last().expect("recovery event").status,
                ExperimentStatus::Failed
            );
            assert_eq!(
                events.last().expect("recovery event").details["reason"],
                "process_interrupted"
            );
        }
        assert_eq!(
            store
                .get("complete-run")
                .expect("record")
                .expect("present")
                .status,
            ExperimentStatus::Succeeded
        );
        drop(store);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn refuses_malformed_identity_and_same_calibration_validation_manifest() {
        let mut invalid = spec("../escape");
        assert!(matches!(
            invalid.validate(),
            Err(StoreError::InvalidExperimentId)
        ));
        invalid = spec("run-3");
        invalid.calibration_manifest_sha256 = Some(invalid.validation_manifest_sha256.clone());
        assert!(matches!(
            invalid.validate(),
            Err(StoreError::CalibrationValidationManifestSame)
        ));
    }

    #[test]
    fn migrates_v1_database_and_indexes_verified_artifact_roles() {
        let root = std::env::temp_dir().join(format!(
            "quantforge-artifact-index-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).expect("create test root");
        let database = root.join("experiments.sqlite");
        {
            let legacy = Connection::open(&database).expect("open legacy database");
            legacy
                .execute_batch(
                    "CREATE TABLE experiments (id TEXT PRIMARY KEY NOT NULL, status TEXT NOT NULL, created_at_unix_ms INTEGER NOT NULL, updated_at_unix_ms INTEGER NOT NULL, configuration_json TEXT NOT NULL, source_model_sha256 TEXT NOT NULL, validation_manifest_sha256 TEXT NOT NULL, calibration_manifest_sha256 TEXT);
                    CREATE TABLE experiment_events (sequence INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE, status TEXT NOT NULL, occurred_at_unix_ms INTEGER NOT NULL, details_json TEXT NOT NULL);
                    PRAGMA user_version = 1;",
                )
                .expect("create v1 schema");
        }
        let store = ExperimentStore::open(&database).expect("migrate to schema v2");
        store.create(&spec("run-artifact")).expect("create run");
        let source = root.join("model.onnx");
        std::fs::write(&source, b"model bytes").expect("write model");
        let artifacts = ArtifactStore::open(&root.join("artifacts")).expect("open artifacts");
        let artifact = artifacts.ingest(&source).expect("ingest model");
        artifacts.verify_record(&artifact).expect("verify model");
        store
            .attach_artifact(&artifacts, "run-artifact", "baseline-model", &artifact)
            .expect("index artifact");
        store
            .attach_artifact(&artifacts, "run-artifact", "baseline-model", &artifact)
            .expect("idempotent attach");
        let mut forged = artifact.clone();
        forged.relative_path = "../../model.onnx".to_owned();
        assert!(matches!(
            store.attach_artifact(&artifacts, "run-artifact", "forged", &forged),
            Err(StoreError::InvalidArtifactRecord)
        ));
        let second_source = root.join("candidate.onnx");
        std::fs::write(&second_source, b"different model").expect("write candidate");
        let second = artifacts.ingest(&second_source).expect("ingest candidate");
        assert!(matches!(
            store.attach_artifact(&artifacts, "run-artifact", "baseline-model", &second),
            Err(StoreError::ArtifactRoleAlreadyBound)
        ));
        assert_eq!(
            store.artifacts("run-artifact").expect("attachments").len(),
            1
        );
        drop(artifacts);
        drop(store);
        std::fs::remove_dir_all(root).expect("remove test root");
    }

    #[test]
    fn schema_v4_roundtrips_typed_contract_and_marks_legacy_rows_v1() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "quantforge-schema4-{}-{nonce}.sqlite",
            std::process::id()
        ));
        let store = ExperimentStore::open(&path).unwrap();
        let mut typed = spec("typed-run");
        typed.configuration["tensor_contract"] = serde_json::json!({
            "schema_version": 2,
            "inputs": [{"name":"x","element_type":"float32","shape":["batch",3],"layout":"nc","source":"f0,f1,f2"}],
            "outputs": [{"name":"scores","element_type":"float32","shape":["batch",2],"layout":"nc"}],
            "output_adapter": {"kind":"scores","tensor":"scores","class_dimension":1,"labels":["a","b"],"logits":true,"top_k":1}
        });
        let record = store.create(&typed).expect("persist typed experiment");
        assert_eq!(record.protocol_version, 2);
        assert_eq!(
            record.tensor_contract.as_ref().unwrap()["inputs"][0]["name"],
            "x"
        );
        let legacy = store
            .create(&spec("legacy-run"))
            .expect("persist legacy experiment");
        assert_eq!(legacy.protocol_version, 1);
        drop(store);
        let reopened = ExperimentStore::open(&path).unwrap();
        let restored = reopened.get("typed-run").unwrap().unwrap();
        assert_eq!(restored.protocol_version, 2);
        assert_eq!(restored.tensor_contract, record.tensor_contract);
        assert_eq!(
            reopened
                .get("legacy-run")
                .unwrap()
                .unwrap()
                .protocol_version,
            1
        );
        drop(reopened);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn schema_v5_profiles_roundtrip_without_changing_candidate_measurements() {
        let path = temp_db();
        let store = ExperimentStore::open(&path).unwrap();
        store.create(&spec("profile-run")).unwrap();
        let profile = json!({"schema_version":1,"unit":"microseconds","operators":[
            {"node_name":"Conv_0","operator_type":"Conv","execution_provider":"CPUExecutionProvider","invocation_count":2,"total_duration_us":8.0,"average_duration_us":4.0}
        ],"unmatched_events":[]});
        store
            .save_operator_profile(
                "profile-1",
                Some("profile-run"),
                &"a".repeat(64),
                "baseline",
                &profile,
            )
            .unwrap();
        assert_eq!(
            store.operator_profile("profile-1").unwrap(),
            Some(profile.clone())
        );
        drop(store);
        let reopened = ExperimentStore::open(&path).unwrap();
        assert_eq!(
            reopened.operator_profiles("profile-run").unwrap(),
            vec![profile]
        );
        assert_eq!(
            reopened.get("profile-run").unwrap().unwrap().status,
            ExperimentStatus::Queued
        );
        drop(reopened);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn garbage_collection_removes_only_unreferenced_indexed_objects() {
        let root = std::env::temp_dir().join(format!(
            "quantforge-artifact-gc-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).expect("create test root");
        let db_path = root.join("experiments.sqlite");
        let store = ExperimentStore::open(&db_path).expect("open journal");
        store.create(&spec("gc-run")).expect("create experiment");
        let source = root.join("model.onnx");
        let orphan_source = root.join("orphan.onnx");
        std::fs::write(&source, b"referenced").expect("write source");
        std::fs::write(&orphan_source, b"unreferenced").expect("write orphan");
        let artifact_store = ArtifactStore::open(&root.join("artifacts")).expect("open objects");
        let referenced = artifact_store.ingest(&source).expect("ingest referenced");
        let orphan = artifact_store
            .ingest(&orphan_source)
            .expect("ingest orphan");
        store
            .attach_artifact(&artifact_store, "gc-run", "model", &referenced)
            .expect("attach referenced object");
        {
            let connection = store.lock().expect("lock journal");
            connection
                .execute(
                    "INSERT INTO artifacts (sha256, byte_size, relative_path) VALUES (?1, ?2, ?3)",
                    rusqlite::params![orphan.sha256, orphan.byte_size as i64, orphan.relative_path],
                )
                .expect("index orphan object");
        }
        let report = store
            .collect_unreferenced_artifacts(&artifact_store)
            .expect("collect orphans");
        assert_eq!(report.index_rows_removed, 1);
        assert_eq!(report.files_removed, 1);
        assert!(artifact_store.verify_record(&referenced).is_ok());
        assert!(matches!(
            artifact_store.verify_record(&orphan),
            Err(crate::artifacts::ArtifactError::Io(error))
                if error.kind() == std::io::ErrorKind::NotFound
        ));
        drop(store);
        std::fs::remove_dir_all(root).expect("remove test root");
    }
}
