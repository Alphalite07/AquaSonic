pub mod airgun;
pub mod bled;
pub mod fin_whale;
pub mod fish;
pub mod localize;
pub mod pamguard;
pub mod rocca;
pub mod ship;
pub mod sperm_ipi;
pub mod spice;
pub mod types;
pub mod vad;
pub mod veto;
pub mod xcorr;

pub use airgun::{run_airgun_detector, AirgunConfig};
pub use bled::{run_bled, BledConfig};
pub use fin_whale::{run_fin_whale_index, FinWhaleConfig, FinWhaleIndexResult};
pub use fish::{run_fish_chorus_detector, FishChorusBout, FishChorusConfig, FishChorusResult};
pub use localize::{
    beamform_scan_response, delay_and_sum_beamform, localize_2d_tdoa, Localization2D,
};
pub use pamguard::{
    chinese_whispers_cluster_clicks, classify_clicks_pamguard, estimate_tdoa_bearing,
    generate_blue_whale_bcall_template, generate_fish_chorus_template, identify_click_trains,
    match_click_waveform_template, run_gpl_detector, run_right_whale_upsweep_detector,
    run_whistle_and_moan, BearingEstimate, ClassifiedClick, GplConfig, PamGuardClickPreset,
    WhistleContour, WhistleMoanConfig,
};
pub use rocca::{
    classify_encounter, extract_rocca_50_features, predict_whistle, train_rocca_rf,
    RoccaEncounterResult, RoccaFeatures, RoccaPrediction, RoccaRandomForest, RoccaRfConfig,
    FEATURE_NAMES as ROCCA_FEATURE_NAMES,
};
pub use ship::{run_ship_detector, ShipDetectorConfig};
pub use sperm_ipi::{estimate_sperm_whale_ipi, SpermIpiResult};
pub use spice::{
    run_spice_batch_detector, run_spice_click_detector, ClickDetection, SpiceBatchConfig,
    SpiceBatchOutput, SpiceClickConfig, SpiceClickFull, SpiceThresholdMode,
};
pub use types::DetectionEvent;
pub use vad::{run_vad_segmenter, VadConfig};
pub use veto::{
    compute_reef_snap_ecology, detect_and_mask_impulses, reef_ecology_to_csv, ReefSnapEcology,
    VetoConfig, VetoResult,
};
pub use xcorr::{run_template_match, TemplateMatchConfig};
