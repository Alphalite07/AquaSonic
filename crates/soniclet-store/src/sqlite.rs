use crate::error::{StoreError, StoreResult};
use crate::model::{ReviewStatus, SelectionRecord};
use chrono::{DateTime, Utc};
use rusqlite::{params, Connection};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

/// Deployment-grouped AI dataset split (prevents temporal "Clever Hans" data leakage — ADR #10).
#[derive(Debug, Clone)]
pub struct DeploymentSplit {
    pub train: Vec<SelectionRecord>,
    pub val: Vec<SelectionRecord>,
}

/// Crash-safe SQLite project store (PAMGuard dual-storage paradigm with WAL mode).
pub struct ProjectDatabase {
    conn: Connection,
}

impl ProjectDatabase {
    pub fn open(path: &Path) -> StoreResult<Self> {
        if path.is_dir() {
            return Err(StoreError::Io {
                path: path.to_path_buf(),
                source: std::io::Error::new(
                    std::io::ErrorKind::IsADirectory,
                    "database path is a directory",
                ),
            });
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                return Err(StoreError::Io {
                    path: path.to_path_buf(),
                    source: std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!("parent directory '{}' does not exist", parent.display()),
                    ),
                });
            }
        }
        let conn = Connection::open(path)?;
        let db = Self { conn };
        db.init_schema()?;
        Ok(db)
    }

    pub fn open_in_memory() -> StoreResult<Self> {
        let conn = Connection::open_in_memory()?;
        let db = Self { conn };
        db.init_schema()?;
        Ok(db)
    }

    fn init_schema(&self) -> StoreResult<()> {
        self.conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;
             CREATE TABLE IF NOT EXISTS selections (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 deployment_id TEXT NOT NULL,
                 source_file TEXT NOT NULL,
                 channel INTEGER NOT NULL,
                 begin_time_sec REAL NOT NULL,
                 end_time_sec REAL NOT NULL,
                 low_freq_hz REAL NOT NULL,
                 high_freq_hz REAL NOT NULL,
                 label TEXT NOT NULL,
                 confidence REAL NOT NULL,
                 detector_source TEXT NOT NULL,
                 review_status TEXT NOT NULL,
                 spl_rms_db REAL,
                 peak_freq_hz REAL,
                 notes TEXT NOT NULL,
                 created_utc TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_sel_file_time ON selections(source_file, begin_time_sec);
             CREATE INDEX IF NOT EXISTS idx_sel_label_review ON selections(label, review_status);
             CREATE INDEX IF NOT EXISTS idx_sel_deploy ON selections(deployment_id);",
        )?;
        Ok(())
    }

    pub fn insert_selection(&self, rec: &SelectionRecord) -> StoreResult<i64> {
        rec.validate().map_err(StoreError::InvalidRecord)?;
        self.conn.execute(
            "INSERT INTO selections (
                deployment_id, source_file, channel, begin_time_sec, end_time_sec,
                low_freq_hz, high_freq_hz, label, confidence, detector_source,
                review_status, spl_rms_db, peak_freq_hz, notes, created_utc
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
            params![
                rec.deployment_id,
                rec.source_file,
                rec.channel,
                rec.begin_time_sec,
                rec.end_time_sec,
                rec.low_freq_hz,
                rec.high_freq_hz,
                rec.label,
                rec.confidence,
                rec.detector_source,
                rec.review_status.as_str(),
                rec.spl_rms_db,
                rec.peak_freq_hz,
                rec.notes,
                rec.created_utc.to_rfc3339(),
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn insert_batch(&mut self, records: &[SelectionRecord]) -> StoreResult<usize> {
        for rec in records {
            rec.validate().map_err(StoreError::InvalidRecord)?;
        }
        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO selections (
                    deployment_id, source_file, channel, begin_time_sec, end_time_sec,
                    low_freq_hz, high_freq_hz, label, confidence, detector_source,
                    review_status, spl_rms_db, peak_freq_hz, notes, created_utc
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
            )?;
            for rec in records {
                stmt.execute(params![
                    rec.deployment_id,
                    rec.source_file,
                    rec.channel,
                    rec.begin_time_sec,
                    rec.end_time_sec,
                    rec.low_freq_hz,
                    rec.high_freq_hz,
                    rec.label,
                    rec.confidence,
                    rec.detector_source,
                    rec.review_status.as_str(),
                    rec.spl_rms_db,
                    rec.peak_freq_hz,
                    rec.notes,
                    rec.created_utc.to_rfc3339(),
                ])?;
            }
        }
        tx.commit()?;
        Ok(records.len())
    }

    pub fn query_all(&self) -> StoreResult<Vec<SelectionRecord>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, deployment_id, source_file, channel, begin_time_sec, end_time_sec,
                    low_freq_hz, high_freq_hz, label, confidence, detector_source,
                    review_status, spl_rms_db, peak_freq_hz, notes, created_utc
             FROM selections ORDER BY source_file ASC, begin_time_sec ASC",
        )?;
        let rows = stmt.query_map([], map_row)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn update_review(
        &self,
        id: i64,
        status: ReviewStatus,
        new_label: Option<&str>,
    ) -> StoreResult<()> {
        let rows = if let Some(lbl) = new_label {
            self.conn.execute(
                "UPDATE selections SET review_status = ?1, label = ?2 WHERE id = ?3",
                params![status.as_str(), lbl, id],
            )?
        } else {
            self.conn.execute(
                "UPDATE selections SET review_status = ?1 WHERE id = ?2",
                params![status.as_str(), id],
            )?
        };
        if rows == 0 {
            return Err(StoreError::NotFound(id));
        }
        Ok(())
    }

    pub fn delete_selection(&self, id: i64) -> StoreResult<()> {
        let rows = self
            .conn
            .execute("DELETE FROM selections WHERE id = ?1", params![id])?;
        if rows == 0 {
            return Err(StoreError::NotFound(id));
        }
        Ok(())
    }

    pub fn count_by_label(&self) -> StoreResult<BTreeMap<String, usize>> {
        let mut stmt = self
            .conn
            .prepare("SELECT label, COUNT(*) FROM selections GROUP BY label ORDER BY label")?;
        let rows = stmt.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as usize))
        })?;
        let mut map = BTreeMap::new();
        for r in rows {
            let (k, v) = r?;
            map.insert(k, v);
        }
        Ok(map)
    }

    /// Split verified selections into Train & Validation strictly grouped by `deployment_id`
    /// (falling back to `source_file` if only one deployment exists) so adjacent clips NEVER leak!
    pub fn deployment_grouped_split(&self, val_fraction: f64) -> StoreResult<DeploymentSplit> {
        if !val_fraction.is_finite() || !(0.0..=1.0).contains(&val_fraction) {
            return Err(StoreError::InvalidRecord(format!(
                "val_fraction must lie in [0, 1], got {}",
                val_fraction
            )));
        }
        let all: Vec<SelectionRecord> = self
            .query_all()?
            .into_iter()
            .filter(|r| {
                matches!(
                    r.review_status,
                    ReviewStatus::Confirmed | ReviewStatus::Relabeled
                )
            })
            .collect();

        let mut deploy_groups: Vec<String> = all
            .iter()
            .map(|r| r.deployment_id.clone())
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        deploy_groups.sort();

        let use_file_key = deploy_groups.len() < 2;
        let mut keys: Vec<String> = if use_file_key {
            all.iter()
                .map(|r| r.source_file.clone())
                .collect::<HashSet<_>>()
                .into_iter()
                .collect()
        } else {
            deploy_groups
        };
        keys.sort();

        let n_val = ((keys.len() as f64) * val_fraction.clamp(0.05, 0.5))
            .round()
            .max(if keys.len() > 1 { 1.0 } else { 0.0 }) as usize;
        let val_keys: HashSet<String> = keys.into_iter().rev().take(n_val).collect();

        let mut train = Vec::new();
        let mut val = Vec::new();
        for rec in all {
            let k = if use_file_key {
                &rec.source_file
            } else {
                &rec.deployment_id
            };
            if val_keys.contains(k) {
                val.push(rec);
            } else {
                train.push(rec);
            }
        }
        Ok(DeploymentSplit { train, val })
    }
}

fn map_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<SelectionRecord> {
    let status_s: String = row.get(11)?;
    let created_s: String = row.get(15)?;
    let created_utc = DateTime::parse_from_rfc3339(&created_s)
        .map(|d| d.with_timezone(&Utc))
        .map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(15, rusqlite::types::Type::Text, Box::new(e))
        })?;
    let review_status = match status_s.as_str() {
        "Unreviewed" => ReviewStatus::Unreviewed,
        "Confirmed" => ReviewStatus::Confirmed,
        "Rejected" => ReviewStatus::Rejected,
        "Relabeled" => ReviewStatus::Relabeled,
        other => {
            return Err(rusqlite::Error::FromSqlConversionFailure(
                11,
                rusqlite::types::Type::Text,
                format!("unknown review_status '{}'", other).into(),
            ))
        }
    };

    Ok(SelectionRecord {
        id: row.get(0)?,
        deployment_id: row.get(1)?,
        source_file: row.get(2)?,
        channel: row.get::<_, u16>(3)?,
        begin_time_sec: row.get(4)?,
        end_time_sec: row.get(5)?,
        low_freq_hz: row.get(6)?,
        high_freq_hz: row.get(7)?,
        label: row.get(8)?,
        confidence: row.get(9)?,
        detector_source: row.get(10)?,
        review_status,
        spl_rms_db: row.get(12)?,
        peak_freq_hz: row.get(13)?,
        notes: row.get(14)?,
        created_utc,
    })
}
