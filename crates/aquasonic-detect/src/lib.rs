pub mod bled;
pub mod ship;
pub mod spice;
pub mod types;
pub mod vad;
pub mod xcorr;

pub use bled::{run_bled, BledConfig};
pub use ship::{run_ship_detector, ShipDetectorConfig};
pub use spice::{run_spice_click_detector, ClickDetection, SpiceClickConfig};
pub use types::DetectionEvent;
pub use vad::{run_vad_segmenter, VadConfig};
pub use xcorr::{run_template_match, TemplateMatchConfig};
