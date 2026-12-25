use serde::{Deserialize, Serialize};
#[cfg(not(target_arch = "wasm32"))]
use sysinfo::System;

/// Detect total installed physical RAM on Windows, macOS, and Linux in bytes.
/// On WebAssembly (`wasm32`), returns a safe 2 GB virtual ceiling (512 MB default cache).
pub fn detect_system_ram_bytes() -> u64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut sys = System::new();
        sys.refresh_memory();
        sys.total_memory().max(1024 * 1024 * 1024)
    }
    #[cfg(target_arch = "wasm32")]
    {
        2 * 1024 * 1024 * 1024
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryPreset {
    Eco512MB,
    Balanced2GB,
    Workstation4GB,
    HighRam8GB,
    Extreme16GB,
    Auto25Pct,
    Custom,
}

impl MemoryPreset {
    pub const ALL: [MemoryPreset; 7] = [
        MemoryPreset::Auto25Pct,
        MemoryPreset::Eco512MB,
        MemoryPreset::Balanced2GB,
        MemoryPreset::Workstation4GB,
        MemoryPreset::HighRam8GB,
        MemoryPreset::Extreme16GB,
        MemoryPreset::Custom,
    ];

    pub fn label(self) -> &'static str {
        match self {
            MemoryPreset::Auto25Pct => "Auto (25% of System RAM)",
            MemoryPreset::Eco512MB => "Eco Laptop (512 MB)",
            MemoryPreset::Balanced2GB => "Balanced (2 GB)",
            MemoryPreset::Workstation4GB => "Workstation (4 GB)",
            MemoryPreset::HighRam8GB => "High-RAM (8 GB)",
            MemoryPreset::Extreme16GB => "Extreme (16 GB)",
            MemoryPreset::Custom => "Custom Slider",
        }
    }
}

/// User-configurable memory & decode ceilings (live-adjustable from Settings!).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MemoryBudgetConfig {
    pub preset: MemoryPreset,
    pub total_budget_mb: usize,
    pub system_ram_mb: usize,
}

impl MemoryBudgetConfig {
    pub fn auto_detect() -> Self {
        let sys_mb = (detect_system_ram_bytes() / (1024 * 1024)) as usize;
        // Default generously to 25% of physical RAM (clamped 512 MB .. 8192 MB)
        let default_mb = (sys_mb / 4).clamp(512, 8192);
        Self {
            preset: MemoryPreset::Auto25Pct,
            total_budget_mb: default_mb,
            system_ram_mb: sys_mb.max(1024),
        }
    }

    pub fn apply_preset(&mut self, preset: MemoryPreset) {
        self.preset = preset;
        self.total_budget_mb = match preset {
            MemoryPreset::Auto25Pct => (self.system_ram_mb / 4).clamp(512, 8192),
            MemoryPreset::Eco512MB => 512,
            MemoryPreset::Balanced2GB => 2048,
            MemoryPreset::Workstation4GB => 4096,
            MemoryPreset::HighRam8GB => 8192,
            MemoryPreset::Extreme16GB => 16384,
            MemoryPreset::Custom => self.total_budget_mb.clamp(256, 32768),
        };
    }

    pub fn audio_cache_bytes(&self) -> usize {
        // 45% to hot decoded audio pages
        ((self.total_budget_mb as u64) * 1024 * 1024 * 45 / 100) as usize
    }

    pub fn spec_cache_bytes(&self) -> usize {
        // 55% to hot spectrogram & LTSA tiles
        ((self.total_budget_mb as u64) * 1024 * 1024 * 55 / 100) as usize
    }

    /// Maximum single-viewport frames scales smoothly with user's chosen RAM budget!
    pub fn max_viewport_frames(&self) -> usize {
        // At 2 GB -> 16M frames; at 4 GB -> 32M frames; at 512 MB -> 4M frames
        (self.total_budget_mb * 8_000).clamp(2_000_000, 128_000_000)
    }

    /// Maximum overview LTSA frames decoded into RAM scales with RAM budget!
    pub fn max_overview_ltsa_frames(&self) -> u64 {
        ((self.total_budget_mb as u64) * 60_000).clamp(12_000_000, 1_000_000_000)
    }
}