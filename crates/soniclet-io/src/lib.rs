pub mod ltsa;
pub mod sniff;
pub mod sud_hrp;
pub mod universal;
pub mod xwav;

pub use ltsa::{Ltsa64File, LtsaDirectoryEntry, LtsaFile, LtsaHeader};
pub use sniff::{sniff_bytes, sniff_file, ContainerKind};
pub use sud_hrp::{inspect_hrp_bytes, inspect_sud_bytes, HrpHeaderInfo, SudHeaderInfo};
pub use universal::{AudioFileHealth, AudioMetadata, UniversalAudioSource};
pub use xwav::{HarpHeader, HarpRawFileEntry, WavHeader, XwavHeader};
