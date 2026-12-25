//! Soniclet Workspace persistence (`.soniclet.json`) — saves and restores full analysis sessions.

use crate::error::{StoreError, StoreResult};
use crate::model::SelectionRecord;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Serializable Soniclet v1.0.0 (2027) project workspace (`.soniclet.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SonicletWorkspace {
    pub schema_version: String,
    pub software: String,
    pub version: String,
    pub name: String,
    pub source_files: Vec<String>,
    pub active_preset_id: Option<String>,
    pub nfft: usize,
    pub overlap_pct: f64,
    pub window_len: Option<usize>,
    pub shrimp_veto_enabled: bool,
    pub selections: Vec<SelectionRecord>,
    pub notes: String,
}

impl Default for SonicletWorkspace {
    fn default() -> Self {
        Self {
            schema_version: "1.0.0".into(),
            software: "Soniclet".into(),
            version: "1.0.0".into(),
            name: "Untitled Soniclet Workspace".into(),
            source_files: Vec::new(),
            active_preset_id: None,
            nfft: 1024,
            overlap_pct: 50.0,
            window_len: None,
            shrimp_veto_enabled: false,
            selections: Vec::new(),
            notes: String::new(),
        }
    }
}

/// Save a `SonicletWorkspace` to disk as pretty-printed JSON (`.soniclet.json`).
pub fn save_workspace(workspace: &SonicletWorkspace, path: &Path) -> StoreResult<()> {
    let json = serde_json::to_string_pretty(workspace)?;
    std::fs::write(path, json).map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Load a `SonicletWorkspace` from a `.soniclet.json` file on disk.
pub fn load_workspace(path: &Path) -> StoreResult<SonicletWorkspace> {
    let raw = std::fs::read_to_string(path).map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(serde_json::from_str(&raw)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_save_and_load_roundtrips_cleanly() {
        let ws = SonicletWorkspace {
            name: "Arabian Sea Survey 2027".into(),
            source_files: vec!["deploy_01.x.wav".into()],
            active_preset_id: Some("sousa_plumbea".into()),
            shrimp_veto_enabled: true,
            notes: "Monsoon coastal PAM".into(),
            ..Default::default()
        };
        let path = std::env::temp_dir().join("soniclet_test_ws.soniclet.json");
        save_workspace(&ws, &path).unwrap();
        let loaded = load_workspace(&path).unwrap();
        assert_eq!(loaded.name, ws.name);
        assert_eq!(loaded.active_preset_id, Some("sousa_plumbea".into()));
        assert!(loaded.shrimp_veto_enabled);
        let _ = std::fs::remove_file(&path);
    }
}
