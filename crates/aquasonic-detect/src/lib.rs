pub mod airgun;
pub mod bled;
pub mod fin_whale;
pub mod pamguard;
pub mod ship;
pub mod spice;
pub mod types;
pub mod vad;
pub mod xcorr;

pub use airgun::{run_airgun_detector, AirgunConfig};
pub use bled::{run_bled, BledConfig};
pub use fin_whale::{run_fin_whale_index, FinWhaleConfig, FinWhaleIndexResult};
pub use pamguard::{
    chinese_whispers_cluster_clicks, classify_clicks_pamguard, estimate_tdoa_bearing,
    generate_blue_whale_bcall_template, generate_fish_chorus_template, identify_click_trains,
    run_gpl_detector, run_whistle_and_moan, BearingEstimate, ClassifiedClick, GplConfig,
    PamGuardClickPreset, WhistleContour, WhistleMoanConfig,
};
pub use ship::{run_ship_detector, ShipDetectorConfig};
pub use spice::{run_spice_click_detector, ClickDetection, SpiceClickConfig};
pub use types::DetectionEvent;
pub use vad::{run_vad_segmenter, VadConfig};
pub use xcorr::{run_template_match, TemplateMatchConfig};
