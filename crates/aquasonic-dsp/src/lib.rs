pub mod filter;
pub mod metrics;
pub mod soundscape;
pub mod spectral;
pub mod windows;

pub use filter::{
    design_butterworth_sos, design_fir_windowed_sinc, filtfilt_fir, filtfilt_fir_paged_with_halo,
    sosfiltfilt, FilterBand, SecondOrderSection,
};
pub use metrics::{
    compute_decidecade_bands, compute_ecoacoustic_indices, compute_selection_metrics,
    DecidecadeBand, EcoacousticIndices, SelectionMetrics,
};
pub use soundscape::{
    compute_hybrid_millidecades, compute_soundscape_percentiles, decimate_signal,
    export_hybrid_millidecade_csv, HybridMillidecadeBin, SoundscapePercentiles,
};
pub use spectral::{
    compute_ltsa_columns, compute_mel_spectrogram, compute_spectrogram, compute_welch_psd,
    LtsaConfig, LtsaResult, SpectrogramConfig, SpectrogramResult, WelchResult,
};
pub use windows::{generate_window, WindowKind};
