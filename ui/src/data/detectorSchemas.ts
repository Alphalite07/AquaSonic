export type ParamFieldKind = 'number' | 'boolean' | 'select' | 'text';

export interface DetectorParamField {
  key: string;
  label: string;
  unit?: string;
  kind: ParamFieldKind;
  defaultValue: number | boolean | string;
  min?: number;
  max?: number;
  step?: number;
  options?: Array<{ value: string; label: string }>;
  help?: string;
}

export interface DetectorSchema {
  id: string;
  title: string;
  basis: string;
  supportsTpws?: boolean;
  commonlyModified: DetectorParamField[];
  advanced: DetectorParamField[];
}

export const SPICE_SCHEMA: DetectorSchema = {
  id: 'spice',
  title: 'SPICE-Detector Batch v1.0 (Frasier 2020)',
  basis: 'Scripps Triton SPICE-Detector 2-Stage LR/HR + TPWS1.mat',
  supportsTpws: true,
  commonlyModified: [
    {
      key: 'threshold_mode',
      label: 'Threshold Mode',
      kind: 'select',
      defaultValue: 'snr_db',
      options: [
        { value: 'db_pp', label: 'P-P RL Threshold (dBpp, Calibrated)' },
        { value: 'snr_db', label: 'SNR RL Threshold (dB, Adaptive)' },
      ],
    },
    { key: 'db_pp_threshold', label: 'P-P RL Threshold', unit: 'dBpp', kind: 'number', defaultValue: 118, min: 40, max: 200, step: 1 },
    { key: 'snr_threshold_db', label: 'SNR RL Threshold', unit: 'dB', kind: 'number', defaultValue: 10, min: 2, max: 40, step: 0.5 },
    { key: 'min_dur_us', label: 'Min Click Duration', unit: 'μs', kind: 'number', defaultValue: 30, min: 10, max: 500, step: 5 },
    { key: 'max_dur_us', label: 'Max Click Duration', unit: 'μs', kind: 'number', defaultValue: 1200, min: 100, max: 10000, step: 25 },
    { key: 'cut_peak_below_khz', label: 'Peak Freq Min', unit: 'kHz', kind: 'number', defaultValue: 5, min: 0.5, max: 200, step: 1 },
    { key: 'cut_peak_above_khz', label: 'Peak Freq Max', unit: 'kHz', kind: 'number', defaultValue: 100, min: 2, max: 250, step: 1 },
    { key: 'd_ev_min', label: 'Envelope Ratio Min', kind: 'number', defaultValue: -0.5, min: -1, max: 1, step: 0.05 },
    { key: 'd_ev_max', label: 'Envelope Ratio Max', kind: 'number', defaultValue: 0.9, min: -1, max: 1, step: 0.05 },
    { key: 'clip_threshold', label: 'Clip Threshold', unit: '[0-1]', kind: 'number', defaultValue: 0.98, min: 0, max: 1, step: 0.01 },
    { key: 'rm_loner_clicks', label: 'Remove Isolated Detections', kind: 'boolean', defaultValue: false },
    { key: 'max_neighbor_sec', label: 'Max Neighbor Gap', unit: 's', kind: 'number', defaultValue: 10, min: 0.1, max: 120, step: 0.5 },
    { key: 'rm_echos', label: 'Remove Echoes (Keep Louder)', kind: 'boolean', defaultValue: false },
    { key: 'lock_out_sec', label: 'Echo Min Gap', unit: 's', kind: 'number', defaultValue: 0.001, min: 0.0001, max: 0.05, step: 0.0005 },
    { key: 'save_noise', label: 'Save Preceding Noise', kind: 'boolean', defaultValue: true },
    { key: 'save_for_tpws', label: 'Prepare TPWS1.mat Payload', kind: 'boolean', defaultValue: true },
  ],
  advanced: [
    { key: 'filter_order', label: 'Butterworth Filter Order', kind: 'number', defaultValue: 5, min: 2, max: 8, step: 1 },
    { key: 'lr_buffer_sec', label: 'Low-Res Buffer', unit: 's', kind: 'number', defaultValue: 0.0025, min: 0.0002, max: 0.05, step: 0.0005 },
    { key: 'hr_buffer_sec', label: 'Hi-Res Buffer', unit: 's', kind: 'number', defaultValue: 0.00025, min: 0.00005, max: 0.005, step: 0.00005 },
    { key: 'merge_thr_us', label: 'Detection Merge Threshold', unit: 'μs', kind: 'number', defaultValue: 100, min: 10, max: 2000, step: 10 },
    { key: 'energy_prctile', label: 'Energy Percentile Onset', unit: '%', kind: 'number', defaultValue: 70, min: 10, max: 99, step: 1 },
    { key: 'energy_thr', label: 'Envelope Duration Energy Frac', kind: 'number', defaultValue: 0.25, min: 0.05, max: 0.9, step: 0.05 },
    { key: 'frame_length_us', label: 'FFT Frame Length', unit: 'μs', kind: 'number', defaultValue: 2000, min: 200, max: 10000, step: 100 },
    { key: 'ts_win_samples', label: 'TPWS MSN Waveform Samples', kind: 'number', defaultValue: 200, min: 64, max: 1024, step: 16 },
  ],
};

const GENERIC_ENERGY_SCHEMA = (id: string, title: string, basis: string): DetectorSchema => ({
  id,
  title,
  basis,
  commonlyModified: [
    { key: 'snr_threshold_db', label: 'SNR / Trigger Threshold', unit: 'dB', kind: 'number', defaultValue: 6, min: 1, max: 40, step: 0.5 },
    { key: 'min_duration_sec', label: 'Min Event Duration', unit: 's', kind: 'number', defaultValue: 0.05, min: 0.005, max: 300, step: 0.05 },
    { key: 'max_duration_sec', label: 'Max Event Duration', unit: 's', kind: 'number', defaultValue: 30, min: 0.1, max: 7200, step: 1 },
    { key: 'merge_gap_sec', label: 'Merge Gap', unit: 's', kind: 'number', defaultValue: 0.15, min: 0, max: 60, step: 0.05 },
  ],
  advanced: [
    { key: 'background_window_sec', label: 'Background Median Window', unit: 's', kind: 'number', defaultValue: 10, min: 1, max: 3600, step: 1 },
    { key: 'filter_order', label: 'Pre-Filter Butterworth Order', kind: 'number', defaultValue: 4, min: 2, max: 8, step: 1 },
  ],
});

const DETECTOR_SCHEMAS: Record<string, DetectorSchema> = {
  spice: SPICE_SCHEMA,
  bled: GENERIC_ENERGY_SCHEMA('bled', 'Raven Pro BLED (Band-Limited Energy)', 'Cornell Raven Pro Sliding-Median BLED'),
  click_classifier: {
    id: 'click_classifier',
    title: 'PAMGuard Basic Delphinid Click Classifier',
    basis: 'PAMGuard Test/Control Band Power Classifier',
    commonlyModified: [
      { key: 'snr_threshold_db', label: 'TKEO-MAD Trigger', unit: '×MAD', kind: 'number', defaultValue: 10, min: 4, max: 40, step: 1 },
      { key: 'min_tc_ratio_db', label: 'Min Test/Control Ratio', unit: 'dB', kind: 'number', defaultValue: 6, min: 0, max: 30, step: 0.5 },
    ],
    advanced: [
      { key: 'max_ici_ms', label: 'CTI Max ICI', unit: 'ms', kind: 'number', defaultValue: 250, min: 20, max: 2000, step: 10 },
      { key: 'cosine_threshold', label: 'Chinese Whispers Cosine', kind: 'number', defaultValue: 0.75, min: 0.3, max: 0.99, step: 0.05 },
    ],
  },
  nbhf: {
    id: 'nbhf',
    title: 'PAMGuard NBHF Porpoise / Kogia Classifier',
    basis: 'PAMGuard 110–145 kHz Narrowband High-Frequency',
    commonlyModified: [
      { key: 'snr_threshold_db', label: 'TKEO-MAD Trigger', unit: '×MAD', kind: 'number', defaultValue: 10, min: 4, max: 40, step: 1 },
      { key: 'min_tc_ratio_db', label: 'NBHF Test/Control Ratio', unit: 'dB', kind: 'number', defaultValue: 6, min: 1, max: 30, step: 0.5 },
    ],
    advanced: [
      { key: 'control_low_khz', label: 'Control Band Low', unit: 'kHz', kind: 'number', defaultValue: 40, min: 10, max: 95, step: 5 },
      { key: 'control_high_khz', label: 'Control Band High', unit: 'kHz', kind: 'number', defaultValue: 90, min: 20, max: 110, step: 5 },
    ],
  },
  beaked: {
    id: 'beaked',
    title: 'PAMGuard Beaked Whale FM Sweep Classifier',
    basis: 'Baumann-Pickering (2013) / PAMGuard Upsweep',
    commonlyModified: [
      { key: 'snr_threshold_db', label: 'TKEO-MAD Trigger', unit: '×MAD', kind: 'number', defaultValue: 10, min: 4, max: 40, step: 1 },
      { key: 'min_sweep_khz_per_ms', label: 'Min FM Upsweep Slope', unit: 'kHz/ms', kind: 'number', defaultValue: 5, min: 1, max: 80, step: 1 },
    ],
    advanced: [
      { key: 'max_ici_ms', label: 'CTI Max ICI', unit: 'ms', kind: 'number', defaultValue: 500, min: 50, max: 2000, step: 25 },
    ],
  },
  click_template: {
    id: 'click_template',
    title: 'PAMGuard Matched-Template Click Classifier',
    basis: 'PAMGuard Normalized Waveform Cross-Correlation',
    commonlyModified: [
      { key: 'snr_threshold_db', label: 'Min Waveform NCC (×12)', kind: 'number', defaultValue: 8, min: 4, max: 11, step: 0.5 },
    ],
    advanced: [
      { key: 'ts_win_samples', label: 'Template Window Samples', kind: 'number', defaultValue: 128, min: 32, max: 512, step: 16 },
    ],
  },
  cti: {
    id: 'cti',
    title: 'PAMGuard Click Train Identification (CTI)',
    basis: 'MacAulay et al. (2020) ICI Regularity Linking',
    commonlyModified: [
      { key: 'snr_threshold_db', label: 'TKEO-MAD Trigger', unit: '×MAD', kind: 'number', defaultValue: 10, min: 4, max: 40, step: 1 },
      { key: 'max_ici_ms', label: 'Max Inter-Click Interval', unit: 'ms', kind: 'number', defaultValue: 250, min: 10, max: 2000, step: 10 },
      { key: 'min_clicks', label: 'Min Clicks per Train', kind: 'number', defaultValue: 3, min: 2, max: 50, step: 1 },
    ],
    advanced: [
      { key: 'ici_tolerance_frac', label: 'ICI Consistency Tolerance', kind: 'number', defaultValue: 0.35, min: 0.05, max: 0.9, step: 0.05 },
    ],
  },
  chinese_whispers: {
    id: 'chinese_whispers',
    title: 'Calibrated Chinese Whispers Click Clustering',
    basis: 'Biemann (2006) / Frasier et al. (2017) Spectral Graph',
    commonlyModified: [
      { key: 'snr_threshold_db', label: 'TKEO-MAD Trigger', unit: '×MAD', kind: 'number', defaultValue: 10, min: 4, max: 40, step: 1 },
      { key: 'cosine_threshold', label: 'Spectral Cosine Edge Threshold', kind: 'number', defaultValue: 0.75, min: 0.3, max: 0.99, step: 0.05 },
    ],
    advanced: [
      { key: 'iterations', label: 'Graph Label Iterations', kind: 'number', defaultValue: 12, min: 2, max: 50, step: 1 },
    ],
  },
  whistle: GENERIC_ENERGY_SCHEMA('whistle', 'PAMGuard Whistle & Moan Tracker', 'Gillespie et al. (2013) Connected-Component Ridge'),
  rocca: GENERIC_ENERGY_SCHEMA('rocca', 'PAMGuard ROCCA 50-Feature + Random Forest', 'Oswald et al. (2007) Whistle & Encounter Classifier'),
  gpl: GENERIC_ENERGY_SCHEMA('gpl', 'PAMGuard GPL Whale Detector', 'Helble et al. (2012) Generalized Power-Law'),
  airgun: {
    id: 'airgun',
    title: 'Triton Airgun Seismic Detector',
    basis: 'Scripps Triton Airgun-Detector (5th-Order LP + IPI)',
    commonlyModified: [
      { key: 'snr_threshold_db', label: 'Envelope MAD Multiplier', kind: 'number', defaultValue: 6, min: 2, max: 30, step: 0.5 },
      { key: 'min_ipi_sec', label: 'Min Shot IPI', unit: 's', kind: 'number', defaultValue: 4, min: 1, max: 30, step: 0.5 },
      { key: 'max_ipi_sec', label: 'Max Shot IPI', unit: 's', kind: 'number', defaultValue: 25, min: 5, max: 60, step: 1 },
      { key: 'min_consecutive_shots', label: 'Min Consecutive Shots', kind: 'number', defaultValue: 3, min: 2, max: 20, step: 1 },
    ],
    advanced: [
      { key: 'ipi_tolerance_frac', label: 'IPI Regularity Tolerance', kind: 'number', defaultValue: 0.25, min: 0.05, max: 0.6, step: 0.05 },
    ],
  },
  fin_whale: GENERIC_ENERGY_SCHEMA('fin_whale', 'Triton FinWhaleIndex 20 Hz', 'Nieukirk et al. (2012) / Triton 20 Hz LTSA Index'),
  ship: GENERIC_ENERGY_SCHEMA('ship', 'Triton Ship-Detector (Vessel Transit)', 'Solsona-Berga et al. (2020) LTSA Broadband Vessel'),
  fish_chorus: GENERIC_ENERGY_SCHEMA('fish_chorus', 'Triton Fish Chorus & Pulse-Train', 'McCauley & Cato (2000) Rhythmic Chorus Remora'),
  sperm_ipi: {
    id: 'sperm_ipi',
    title: 'Sperm Whale Cepstral IPI & Body Length',
    basis: 'Gordon (1991) / Rhinelander & Dawson (2004)',
    commonlyModified: [
      { key: 'snr_threshold_db', label: 'Click MAD Multiplier', kind: 'number', defaultValue: 8, min: 3, max: 30, step: 0.5 },
      { key: 'min_ipi_ms', label: 'Min Quefrency IPI', unit: 'ms', kind: 'number', defaultValue: 2.0, min: 1.0, max: 6.0, step: 0.2 },
      { key: 'max_ipi_ms', label: 'Max Quefrency IPI', unit: 'ms', kind: 'number', defaultValue: 9.0, min: 4.0, max: 15.0, step: 0.5 },
    ],
    advanced: [
      { key: 'click_window_ms', label: 'Cepstral Snippet Length', unit: 'ms', kind: 'number', defaultValue: 25, min: 10, max: 60, step: 5 },
    ],
  },
  right_whale: GENERIC_ENERGY_SCHEMA('right_whale', 'PAMGuard Right Whale Upsweep Edge', 'Gillespie (2004) NARW Arched Upsweep Edge Kernel'),
  xcorr: GENERIC_ENERGY_SCHEMA('xcorr', '2D ZNCC Spectrogram Cross-Correlation', 'Mellinger & Clark (2000) / Raven Template Match'),
  xcorr_blue_bcall: GENERIC_ENERGY_SCHEMA('xcorr_blue_bcall', 'Triton Blue Whale B-Call 2D Kernel', 'Scripps Bm-Bcall-Detector (48→44 Hz 3rd Harmonic)'),
  xcorr_fish: GENERIC_ENERGY_SCHEMA('xcorr_fish', 'Triton Fish Chorus 2D Kernel', '2D ZNCC Low-Frequency Pulse-Train Template'),
  bearing: {
    id: 'bearing',
    title: 'PAMGuard Stereo TDOA Bearing',
    basis: 'Knapp & Carter (1976) GCC-PHAT',
    commonlyModified: [
      { key: 'hydrophone_spacing_m', label: 'Hydrophone Spacing', unit: 'm', kind: 'number', defaultValue: 2.0, min: 0.05, max: 500, step: 0.1 },
      { key: 'sound_speed_mps', label: 'Sound Speed (c)', unit: 'm/s', kind: 'number', defaultValue: 1500, min: 300, max: 1600, step: 5 },
    ],
    advanced: [
      { key: 'min_corr', label: 'Min GCC-PHAT Peak', kind: 'number', defaultValue: 0.15, min: 0.01, max: 0.99, step: 0.05 },
    ],
  },
  beamformer: {
    id: 'beamformer',
    title: 'Delay-and-Sum Array Beamformer & 2D Localizer',
    basis: 'PAMGuard ULA Spatial Steering + Gauss-Newton 2D',
    commonlyModified: [
      { key: 'hydrophone_spacing_m', label: 'Element Spacing', unit: 'm', kind: 'number', defaultValue: 0.5, min: 0.05, max: 200, step: 0.1 },
      { key: 'sound_speed_mps', label: 'Sound Speed (c)', unit: 'm/s', kind: 'number', defaultValue: 1500, min: 300, max: 1600, step: 5 },
    ],
    advanced: [
      { key: 'scan_step_deg', label: 'Angular Scan Step', unit: '°', kind: 'number', defaultValue: 5, min: 1, max: 15, step: 1 },
    ],
  },
  reef_snap: {
    id: 'reef_snap',
    title: 'Snapping-Shrimp Cavitation Veto & Reef Ecology',
    basis: 'Au & Banks (1998) / Versluis (2000) / Lillis (2017)',
    commonlyModified: [
      { key: 'window_sec', label: 'Snap-Rate Integration Bin', unit: 's', kind: 'number', defaultValue: 10, min: 1, max: 300, step: 1 },
      { key: 'kurtosis_threshold', label: 'Excess Kurtosis Trigger (κ)', kind: 'number', defaultValue: 5.0, min: 1, max: 50, step: 0.5 },
    ],
    advanced: [
      { key: 'lf_anchor_low_hz', label: 'LF Cavitation Anchor Min', unit: 'Hz', kind: 'number', defaultValue: 2000, min: 500, max: 8000, step: 250 },
      { key: 'lf_anchor_high_hz', label: 'LF Cavitation Anchor Max', unit: 'Hz', kind: 'number', defaultValue: 10000, min: 4000, max: 20000, step: 500 },
    ],
  },
  vad: GENERIC_ENERGY_SCHEMA('vad', 'Energy VAD Segmenter', 'Adaptive Frame-Energy Voice/Call Activity'),
};

export function getDetectorSchema(id: string): DetectorSchema {
  return DETECTOR_SCHEMAS[id] ?? GENERIC_ENERGY_SCHEMA(id, id, 'Soniclet Acoustic Detector');
}

export function buildDefaultDetectorParams(id: string): Record<string, number | boolean | string> {
  const schema = getDetectorSchema(id);
  const out: Record<string, number | boolean | string> = {};
  for (const f of [...schema.commonlyModified, ...schema.advanced]) {
    out[f.key] = f.defaultValue;
  }
  return out;
}
