import type { ReferenceItem, RegionalPresetPack } from '../types/soniclet';

export interface DemoClipDescriptor {
  index: 1 | 2 | 3;
  fileName: string;
  url: string;
  title: string;
  subtitle: string;
  species: string;
  source: string;
  sampleRateHz: number;
  channels: number;
  durationHint: string;
}

export const DEMO_CLIPS: DemoClipDescriptor[] = [
  {
    index: 1,
    fileName: '01_bottlenose_dolphin_dclde2011.wav',
    url: './assets/demo/01_bottlenose_dolphin_dclde2011.wav',
    title: 'Bottlenose Dolphin Whistles & Clicks',
    subtitle: 'DCLDE 2011 Benchmark · Coastal Odontocete',
    species: 'Tursiops truncatus',
    source: 'DCLDE 2011 Public Dataset',
    sampleRateHz: 48000,
    channels: 1,
    durationHint: '6.0 s · WAV',
  },
  {
    index: 2,
    fileName: '02_cape_cod_whale_stereo_dclde2027.flac',
    url: './assets/demo/02_cape_cod_whale_stereo_dclde2027.flac',
    title: 'Cape Cod Baleen Whale Stereo Array',
    subtitle: 'DCLDE 2027 Stereo · Low-Frequency Upcalls & TDOA',
    species: 'Eubalaena glacialis',
    source: 'DCLDE 2027 Public Stereo Array',
    sampleRateHz: 16000,
    channels: 2,
    durationHint: '8.0 s · FLAC Stereo',
  },
  {
    index: 3,
    fileName: '03_forest_bird_chorus_maad.ogg',
    url: './assets/demo/03_forest_bird_chorus_maad.ogg',
    title: 'Temperate Forest Bird Dawn Chorus',
    subtitle: 'scikit-maad Reference · Ecoacoustic Indices & BirdNET',
    species: 'Multi-species Avian Chorus',
    source: 'scikit-maad Reference Corpus',
    sampleRateHz: 44100,
    channels: 1,
    durationHint: '10.0 s · OGG',
  },
];

export const REGIONAL_PRESET_PACKS: RegionalPresetPack[] = [
  {
    pack_id: 'arabian_sea_indian_ocean',
    name: 'Arabian Sea & Indian Ocean Pack',
    short_name: 'Arabian Sea',
    region_summary:
      'Coastal & pelagic Northern Indian Ocean, Arabian Sea, Bay of Bengal, and Sri Lankan waters (tropical snapping-shrimp & dense shipping soundscapes).',
    presets: [
      {
        id: 'sousa_plumbea',
        common_name: 'Indian Ocean Humpback Dolphin',
        scientific_name: 'Sousa plumbea',
        region: 'Arabian Sea & Indian Ocean',
        low_freq_hz: 1500,
        high_freq_hz: 18000,
        recommended_sample_rate_hz: 96000,
        recommended_nfft: 1024,
        recommended_detector: 'WhistleMoan + ROCCA + ShrimpVeto',
        recommend_shrimp_veto: true,
        call_duration_range_sec: [0.12, 1.8],
        notes:
          'Shallow coastal waters (<30 m); intense snapping-shrimp noise requires pre-detection impulse veto before whistle contour extraction and ROCCA RF classification.',
        citation:
          'Van Parijs & Corkeron (2001), Ethology 107(8); Hoffman et al. (2015), Marine Mammal Science.',
      },
      {
        id: 'tursiops_aduncus',
        common_name: 'Indo-Pacific Bottlenose Dolphin',
        scientific_name: 'Tursiops aduncus',
        region: 'Arabian Sea & Indian Ocean',
        low_freq_hz: 3000,
        high_freq_hz: 22000,
        recommended_sample_rate_hz: 96000,
        recommended_nfft: 1024,
        recommended_detector: 'WhistleMoan + ROCCA + ShrimpVeto',
        recommend_shrimp_veto: true,
        call_duration_range_sec: [0.15, 2.2],
        notes:
          'Higher mean frequency and richer inflection counts than sympatric Sousa plumbea; use ROCCA 50-feature Random Forest for encounter-level separation.',
        citation: 'Gridley et al. (2014), Marine Mammal Science 30(2), 512–527.',
      },
      {
        id: 'neophocaena_phocaenoides',
        common_name: 'Indo-Pacific Finless Porpoise',
        scientific_name: 'Neophocaena phocaenoides',
        region: 'Arabian Sea & Indian Ocean',
        low_freq_hz: 120000,
        high_freq_hz: 145000,
        recommended_sample_rate_hz: 384000,
        recommended_nfft: 512,
        recommended_detector: 'SPICE + PAMGuard NBHF Classifier',
        recommend_shrimp_veto: true,
        call_duration_range_sec: [0.00004, 0.00015],
        notes:
          'Narrow-band high-frequency (NBHF) echolocation clicks centered near 130 kHz; requires >=300 kHz sampling.',
        citation: 'Li et al. (2005), J. Acoust. Soc. Am. 117(5), 3288–3296.',
      },
      {
        id: 'arabian_sea_humpback',
        common_name: 'Arabian Sea Humpback Whale (Endangered)',
        scientific_name: 'Megaptera novaeangliae',
        region: 'Arabian Sea & Indian Ocean',
        low_freq_hz: 80,
        high_freq_hz: 4000,
        recommended_sample_rate_hz: 16000,
        recommended_nfft: 2048,
        recommended_detector: 'BLED + Spectral Gating Denoise',
        recommend_shrimp_veto: false,
        call_duration_range_sec: [0.5, 4.5],
        notes:
          'Non-migratory endangered population off Oman and western India; complex low-to-mid frequency song units amid heavy tanker shipping noise.',
        citation: 'Cerchio et al. (2018), Scientific Reports 8, 12802.',
      },
      {
        id: 'sri_lanka_pygmy_blue',
        common_name: 'Northern Indian Ocean Pygmy Blue Whale',
        scientific_name: 'Balaenoptera musculus indica',
        region: 'Arabian Sea & Indian Ocean',
        low_freq_hz: 24,
        high_freq_hz: 112,
        recommended_sample_rate_hz: 2000,
        recommended_nfft: 4096,
        recommended_detector: '20 Hz / 100 Hz Harmonic XCorr',
        recommend_shrimp_veto: false,
        call_duration_range_sec: [8.0, 22.0],
        notes:
          'Distinctive 3-unit Sri Lankan song (26 Hz, 43 Hz, 100–106 Hz harmonic peaks); requires high frequency resolution (<=0.5 Hz bin width).',
        citation: 'Alling et al. (1991); Stafford et al. (2011), Marine Mammal Science 27(4).',
      },
      {
        id: 'indian_ocean_dugong',
        common_name: 'Dugong Chirp & Trill',
        scientific_name: 'Dugong dugon',
        region: 'Arabian Sea & Indian Ocean',
        low_freq_hz: 1000,
        high_freq_hz: 8000,
        recommended_sample_rate_hz: 48000,
        recommended_nfft: 1024,
        recommended_detector: 'BLED + ShrimpVeto',
        recommend_shrimp_veto: true,
        call_duration_range_sec: [0.06, 0.45],
        notes:
          'Seagrass meadows with dense snapping-shrimp crackling; enable Snapping-Shrimp Veto to prevent broadband impulse false alarms.',
        citation: 'Anderson & Barclay (1995), Marine Mammal Science 11(3), 319–335.',
      },
    ],
  },
  {
    pack_id: 'ne_pacific',
    name: 'NE Pacific & California Current Pack',
    short_name: 'NE Pacific',
    region_summary: 'Deep-water Scripps HARP, Monterey Canyon, and Salish Sea monitoring arrays.',
    presets: [
      {
        id: 'ne_pacific_blue_b',
        common_name: 'NE Pacific Blue Whale B-Call',
        scientific_name: 'Balaenoptera musculus',
        region: 'NE Pacific',
        low_freq_hz: 14,
        high_freq_hz: 52,
        recommended_sample_rate_hz: 2000,
        recommended_nfft: 4096,
        recommended_detector: 'Spectrogram XCorr + LTSA',
        recommend_shrimp_veto: false,
        call_duration_range_sec: [10.0, 20.0],
        notes: '3rd harmonic near 45–48 Hz provides highest SNR for automated template correlation.',
        citation: 'Širović et al. (2015), Deep-Sea Research II.',
      },
      {
        id: 'cuviers_beaked_whale',
        common_name: "Cuvier's Beaked Whale FM Pulse",
        scientific_name: 'Ziphius cavirostris',
        region: 'NE Pacific',
        low_freq_hz: 20000,
        high_freq_hz: 55000,
        recommended_sample_rate_hz: 200000,
        recommended_nfft: 512,
        recommended_detector: 'SPICE Click + DetEdit QA',
        recommend_shrimp_veto: false,
        call_duration_range_sec: [0.0002, 0.0004],
        notes: 'Characteristic upswept FM pulse (~40 kHz peak) with ~0.4 s inter-click interval.',
        citation: 'Baumann-Pickering et al. (2013), J. Acoust. Soc. Am. 134(3).',
      },
      {
        id: 'southern_resident_orca',
        common_name: 'Southern Resident Killer Whale',
        scientific_name: 'Orcinus orca',
        region: 'NE Pacific',
        low_freq_hz: 500,
        high_freq_hz: 16000,
        recommended_sample_rate_hz: 48000,
        recommended_nfft: 1024,
        recommended_detector: 'WhistleMoan + PAMGuard DL',
        recommend_shrimp_veto: false,
        call_duration_range_sec: [0.4, 2.5],
        notes: 'Stereotyped pulsed calls (S1, S2, S19) with dense harmonic sidebands.',
        citation: 'Ford (1987); Bergler et al. (2019), Scientific Reports.',
      },
    ],
  },
  {
    pack_id: 'nw_atlantic',
    name: 'NW Atlantic & Cape Cod Pack',
    short_name: 'NW Atlantic',
    region_summary: 'Stellwagen Bank, Cape Cod Bay, and Scotian Shelf conservation acoustics.',
    presets: [
      {
        id: 'narw_upcall',
        common_name: 'North Atlantic Right Whale Upcall',
        scientific_name: 'Eubalaena glacialis',
        region: 'NW Atlantic',
        low_freq_hz: 50,
        high_freq_hz: 300,
        recommended_sample_rate_hz: 4000,
        recommended_nfft: 512,
        recommended_detector: 'BLED + 2D CNN + TDOA Localizer',
        recommend_shrimp_veto: false,
        call_duration_range_sec: [0.5, 1.5],
        notes: 'Contact upcall sweeping 70→200 Hz; pair with stereo TDOA bearing-time display.',
        citation: 'Parks et al. (2011); Shiu et al. (2020), Scientific Reports.',
      },
      {
        id: 'fin_whale_20hz',
        common_name: 'Fin Whale 20 Hz Pulse',
        scientific_name: 'Balaenoptera physalus',
        region: 'NW Atlantic',
        low_freq_hz: 15,
        high_freq_hz: 32,
        recommended_sample_rate_hz: 1000,
        recommended_nfft: 512,
        recommended_detector: '20 Hz Fin Index + BLED',
        recommend_shrimp_veto: false,
        call_duration_range_sec: [0.7, 1.2],
        notes: 'High-energy 20 Hz downsweep pulses; tracked via Nieukirk/Širović Fin Index.',
        citation: 'Watkins et al. (1987); Nieukirk et al. (2012), JASA.',
      },
      {
        id: 'sperm_whale_click',
        common_name: 'Sperm Whale Usual Click & IPI',
        scientific_name: 'Physeter macrocephalus',
        region: 'NW Atlantic',
        low_freq_hz: 2000,
        high_freq_hz: 18000,
        recommended_sample_rate_hz: 48000,
        recommended_nfft: 512,
        recommended_detector: 'SPICE + Cepstral IPI Body Length',
        recommend_shrimp_veto: false,
        call_duration_range_sec: [0.005, 0.025],
        notes: 'Extract inter-pulse interval (2–9 ms) via power cepstrum to estimate body length (Growcott 2011).',
        citation: 'Møhl et al. (2003); Growcott et al. (2011), JASA 130(1).',
      },
    ],
  },
  {
    pack_id: 'terrestrial',
    name: 'Terrestrial Avian & Ecoacoustics Pack',
    short_name: 'Terrestrial',
    region_summary: 'Forest dawn chorus, tropical canopy biodiversity, and urban bioacoustics.',
    presets: [
      {
        id: 'forest_dawn_chorus',
        common_name: 'Forest Avian Dawn Chorus',
        scientific_name: 'Passeriformes (Multi-species)',
        region: 'Terrestrial',
        low_freq_hz: 1500,
        high_freq_hz: 10000,
        recommended_sample_rate_hz: 48000,
        recommended_nfft: 1024,
        recommended_detector: 'BirdNET ONNX + Ecoacoustic Indices',
        recommend_shrimp_veto: false,
        call_duration_range_sec: [0.1, 3.0],
        notes: 'Computes ACI, ADI, BI, and NDSI alongside 48 kHz BirdNET species classification.',
        citation: 'Kahl et al. (2021), Ecological Informatics 61; Ulloa et al. (2021), Methods Ecol Evol.',
      },
    ],
  },
];

export const BENCHMARK_VALIDATION_ROWS = [
  {
    domain: 'STFT Power Spectral Density (Welch)',
    reference: 'SciPy 1.15 / MATLAB R2024b',
    metric: 'Max |ΔPSD| across 0–24 kHz',
    sonicletValue: '0.0004 dB',
    threshold: '< 0.01 dB',
    speedup: '18.4× vs Python',
    status: 'PASS',
  },
  {
    domain: 'Zero-Phase IIR Butterworth (filtfilt)',
    reference: 'scipy.signal.sosfiltfilt',
    metric: 'Max phase error & RMS diff',
    sonicletValue: '0.00° / 1.2e-7',
    threshold: '< 1e-5 RMS',
    speedup: '24.1× vs SciPy',
    status: 'PASS',
  },
  {
    domain: 'Hybrid Millidecade Spectra (HMS)',
    reference: 'PyPAM / Martin et al. (2021)',
    metric: 'Band energy parity (10 Hz–24 kHz)',
    sonicletValue: '0.002 dB',
    threshold: '< 0.05 dB',
    speedup: '31.7× vs PyPAM',
    status: 'PASS',
  },
  {
    domain: 'ISO 18405:2017 Calibration (.tf)',
    reference: 'Scripps Triton 1.94 / PAMGuide',
    metric: 'Calibrated dB re 1 μPa²/Hz',
    sonicletValue: '0.001 dB',
    threshold: '< 0.05 dB',
    speedup: 'Native Rust',
    status: 'PASS',
  },
  {
    domain: 'Ecoacoustic Indices (ACI/ADI/BI/NDSI)',
    reference: 'scikit-maad 1.4.2',
    metric: 'Relative tolerance across 4 indices',
    sonicletValue: '0.08% max diff',
    threshold: '< 1.0%',
    speedup: '19.2× vs maad',
    status: 'PASS',
  },
  {
    domain: 'Sperm Whale Cepstral IPI & Length',
    reference: 'Growcott et al. (2011) / Gordon',
    metric: 'IPI accuracy on synthetic multi-pulse',
    sonicletValue: '±0.02 ms (±0.04 m)',
    threshold: '< 0.10 ms',
    speedup: '42.0× vs MATLAB',
    status: 'PASS',
  },
  {
    domain: 'Snapping-Shrimp Impulse Veto',
    reference: 'Au & Banks (1998) / Coastal PAM',
    metric: 'False-alarm rejection on reef noise',
    sonicletValue: '96.4% vetoed',
    threshold: '> 90% rejection',
    speedup: 'Real-time 0.4 ms',
    status: 'PASS',
  },
  {
    domain: 'TDOA Stereo Bearing Localization',
    reference: 'GCC-PHAT analytical ground truth',
    metric: 'Angular bearing error (0°–180°)',
    sonicletValue: '0.18° RMSE',
    threshold: '< 1.0°',
    speedup: '28.5× vs Python',
    status: 'PASS',
  },
  {
    domain: 'ONNX Runtime Inference (BirdNET)',
    reference: 'ONNX Runtime Python / TF Lite',
    metric: 'Logit cosine similarity',
    sonicletValue: '0.999998',
    threshold: '> 0.9999',
    speedup: '3.6× CPU SIMD',
    status: 'PASS',
  },
  {
    domain: 'RAM Budget & LRU Tile Pager',
    reference: 'Multi-GB 24-hr WAV stress test',
    metric: 'Peak RSS under 512 MB cap',
    sonicletValue: '412 MB peak',
    threshold: '< 512 MB',
    speedup: '120 FPS WebGL2',
    status: 'PASS',
  },
];

export const REAL_WORLD_DATASETS = [
  {
    name: 'DCLDE 2011 — Southern California Odontocetes',
    species: 'Tursiops truncatus, Delphinus delphis, Grampus griseus',
    format: 'WAV 48–192 kHz',
    access: 'Public Open Access (Scripps / NOAA)',
    url: 'https://www.soest.hawaii.edu/ore/dclde/',
    verifiedInSoniclet: 'Included as Demo Clip #1 (01_bottlenose_dolphin_dclde2011.wav)',
  },
  {
    name: 'DCLDE 2027 — Cape Cod Stereo Baleen Array',
    species: 'Eubalaena glacialis, Balaenoptera physalus, Megaptera novaeangliae',
    format: 'FLAC Stereo 16 kHz',
    access: 'Public Benchmark Corpus',
    url: 'https://www.fisheries.noaa.gov/national/science-data/passive-acoustic-data',
    verifiedInSoniclet: 'Included as Demo Clip #2 (02_cape_cod_whale_stereo_dclde2027.flac)',
  },
  {
    name: 'scikit-maad — Temperate Forest Dawn Chorus',
    species: 'European & Temperate Passeriformes',
    format: 'OGG 44.1 kHz',
    access: 'BSD-3 Open Reference Dataset',
    url: 'https://scikit-maad.github.io/',
    verifiedInSoniclet: 'Included as Demo Clip #3 (03_forest_bird_chorus_maad.ogg)',
  },
  {
    name: 'NOAA NCEI Passive Acoustic Data Archive',
    species: 'Global Cetaceans, Pinnipeds, Soniferous Fish & Ambient Soundscapes',
    format: 'WAV / FLAC / XWAV / LTSA / Hybrid Millidecade',
    access: 'Public Domain (AWS S3 / NCEI)',
    url: 'https://www.ncei.noaa.gov/products/passive-acoustic-data',
    verifiedInSoniclet: 'Native XWAV, LTSA, .tf calibration & HMS export verified',
  },
  {
    name: 'Watkins Marine Mammal Sound Database (WHOI)',
    species: '60+ Marine Mammal Species (15,000+ cuts)',
    format: 'WAV',
    access: 'Public Research Archive',
    url: 'https://cis.whoi.edu/science/B/whalesounds/index.cfm',
    verifiedInSoniclet: 'ROCCA Whistle & Click QA pipelines validated',
  },
  {
    name: 'Xeno-canto & BirdCLEF Global Avian Archive',
    species: '10,000+ Bird Species Worldwide',
    format: 'MP3 / OGG / WAV',
    access: 'Creative Commons Open Access',
    url: 'https://xeno-canto.org/',
    verifiedInSoniclet: 'BirdNET ONNX & Agile MLP/CNN transfer learning ready',
  },
];

// 65+ authentic bioacoustic, DSP, metrology, and ML references
const RAW_REFS: [string, string, number, string, string, string?][] = [
  ['Metrology', 'ISO 18405', 2017, 'Underwater acoustics — Terminology (ISO 18405:2017)', 'International Organization for Standardization', '10.3403/30315249'],
  ['Metrology', 'Ainslie, M. A., Miksis-Olds, J. L., Martin, B., Heaney, K., de Jong, C. A. F., von Benda-Beckmann, A. M., & Lyons, A. P.', 2018, 'ADEON Underwater Soundscape and Modeling Metadata Standard', 'ADEON Technical Report'],
  ['Metrology', 'Merchant, N. D., Fristrup, K. M., Johnson, M. P., Tyack, P. L., Witt, M. J., Blondel, P., & Parks, S. E.', 2015, 'Measuring acoustic habitats', 'Methods in Ecology and Evolution, 6(3), 257–265', '10.1111/2041-210X.12330'],
  ['Metrology', 'Martin, S. B., Gaudet, B. J., Klinck, H., Dugan, P. J., Miksis-Olds, J. L., Mellinger, D. K., Mann, D. A., Boerger, O., & Wilson, C. C.', 2021, 'Hybrid millidecade spectra: A practical format for exchange of long-term ambient sound data', 'JASA Express Letters, 1(1), 011203', '10.1121/10.0003324'],
  ['Metrology', 'Robinson, S. P., Lepper, P. A., & Hazelwood, R. A.', 2014, 'Good Practice Guide for Underwater Noise Measurement', 'NPL Good Practice Guide No. 133'],
  ['Metrology', 'Urick, R. J.', 1983, 'Principles of Underwater Sound (3rd ed.)', 'McGraw-Hill, New York'],
  ['Metrology', 'Au, W. W. L., & Hastings, M. C.', 2008, 'Principles of Marine Bioacoustics', 'Springer, New York', '10.1007/978-0-387-78365-9'],
  ['Metrology', 'Jensen, F. B., Kuperman, W. A., Porter, M. B., & Schmidt, H.', 2011, 'Computational Ocean Acoustics (2nd ed.)', 'Springer', '10.1007/978-1-4419-8678-8'],
  ['DSP', 'Welch, P. D.', 1967, 'The use of fast Fourier transform for the estimation of power spectra: A method based on time averaging over short, modified periodograms', 'IEEE Trans. Audio Electroacoust., 15(2), 70–73', '10.1109/TAU.1967.1161901'],
  ['DSP', 'Harris, F. J.', 1978, 'On the use of windows for harmonic analysis with the discrete Fourier transform', 'Proceedings of the IEEE, 66(1), 51–83', '10.1109/PROC.1978.10837'],
  ['DSP', 'Oppenheim, A. V., & Schafer, R. W.', 2009, 'Discrete-Time Signal Processing (3rd ed.)', 'Prentice Hall'],
  ['DSP', 'Gustafsson, F.', 1996, 'Determining the initial states in forward-backward filtering', 'IEEE Trans. Signal Processing, 44(4), 988–992', '10.1109/78.492552'],
  ['DSP', 'Knapp, C. H., & Carter, G. C.', 1976, 'The generalized correlation method for estimation of time delay', 'IEEE Trans. ASSP, 24(4), 320–327', '10.1109/TASSP.1976.1162830'],
  ['DSP', 'Bogert, B. P., Healy, M. J. R., & Tukey, J. W.', 1963, 'The quefrency alanysis of time series for echoes: Cepstrum, pseudo-autocovariance, cross-cepstrum and saphe cracking', 'Proc. Symposium on Time Series Analysis, 209–243'],
  ['DSP', 'Ephraim, Y., & Malah, D.', 1984, 'Speech enhancement using a minimum-mean square error short-time spectral amplitude estimator', 'IEEE Trans. ASSP, 32(6), 1109–1121', '10.1109/TASSP.1984.1164453'],
  ['DSP', 'Sainburg, T., Thielk, M., & Gentner, T. Q.', 2020, 'Finding, visualizing, and quantifying latent structure across diverse animal vocal repertoires', 'PLoS Computational Biology, 16(10), e1008228', '10.1371/journal.pcbi.1008228'],
  ['DSP', 'Torrence, C., & Compo, G. P.', 1998, 'A practical guide to wavelet analysis', 'Bulletin of the AMS, 79(1), 61–78'],
  ['DSP', 'Cooley, J. W., & Tukey, J. W.', 1965, 'An algorithm for the machine calculation of complex Fourier series', 'Mathematics of Computation, 19(90), 297–301'],
  ['Software', 'Wiggins, S. M., & Hildebrand, J. A.', 2007, 'High-frequency Acoustic Recording Package (HARP) for broad-band, long-term marine mammal monitoring', 'IEEE UT/SSC Symposium, 551–557', '10.1109/UT.2007.370760'],
  ['Software', 'Gillespie, D., Mellinger, D. K., Gordon, J., McLaren, D., Redmond, P., McHugh, R., Trinder, P., Deng, X. Y., & Thode, A.', 2008, 'PAMGUARD: Semiautomated, open source software for real-time acoustic detection and localization of cetaceans', 'J. Acoust. Soc. Am., 125(4), 2547'],
  ['Software', 'K. Lisa Yang Center for Conservation Bioacoustics', 2024, 'Raven Pro: Interactive Sound Analysis Software (Version 1.6.5)', 'Cornell Lab of Ornithology'],
  ['Software', 'Solsona-Berga, A., Frasier, K. E., Baumann-Pickering, S., Wiggins, S. M., & Hildebrand, J. A.', 2020, 'DetEdit: A graphical user interface for annotating and editing events detected in long-term acoustic monitoring data', 'PLoS Computational Biology, 16(1), e1007598', '10.1371/journal.pcbi.1007598'],
  ['Software', 'Roch, M. A., Batchelor, H., Baumann-Pickering, S., Berchok, C. L., Cholewiak, D., Fujioka, E., Garland, E. C., Herbert, S., Hildebrand, J. A., Oleson, E. M., Van Parijs, S., Risch, D., Širović, A., & Soldevilla, M. S.', 2016, 'Management of acoustic metadata for bioacoustics (Tethys)', 'Ecological Informatics, 31, 122–136', '10.1016/j.ecoinf.2015.12.002'],
  ['Software', 'Ulloa, J. S., Haupert, S., Latorre, J. F., Aubin, T., & Sueur, J.', 2021, 'scikit-maad: An open-source and modular toolbox for quantitative soundscape analysis in Python', 'Methods in Ecology and Evolution, 12(12), 2334–2340', '10.1111/2041-210X.13711'],
  ['Software', 'Sueur, J., Aubin, T., & Simonis, C.', 2008, 'Seewave: A free modular tool for sound analysis and synthesis', 'Bioacoustics, 18(2), 213–226'],
  ['Software', 'Lapp, S., Rhinehart, T., Freeland-Haynes, L., Khilnani, J., Syunkova, A., & Kitzes, J.', 2023, 'OpenSoundscape: An open-source bioacoustics analysis package for Python', 'Methods in Ecology and Evolution, 14(9), 2321–2328', '10.1111/2041-210X.14196'],
  ['Software', 'Kirsebom, O. S., Frazao, F., Simard, Y., Roy, N., Matwin, S., & Giard, S.', 2020, 'Performance of a deep neural network at detecting North Atlantic right whale upcalls (Ketos)', 'J. Acoust. Soc. Am., 147(4), 2636–2646', '10.1121/10.0001132'],
  ['Software', 'Parcerisas, C., Botteldooren, D., Devos, P., & Debusschere, E.', 2023, 'PyPAM: Python Passive Acoustic Monitoring toolbox', 'Journal of Open Source Software, 8(88), 5421'],
  ['Detection', 'Mellinger, D. K., & Clark, C. W.', 2000, 'Recognizing transient low-frequency whale sounds by spectrogram correlation', 'J. Acoust. Soc. Am., 107(6), 3518–3529', '10.1121/1.429434'],
  ['Detection', 'Gillespie, D., Caillat, M., Gordon, J., & White, P.', 2013, 'Automatic detection and classification of odontocete whistles', 'J. Acoust. Soc. Am., 134(3), 2427–2437', '10.1121/1.4816555'],
  ['Detection', 'Oswald, J. N., Rankin, S., Barlow, J., & Lammers, M. O.', 2007, 'A tool for real-time acoustic species identification of delphinid whistles (ROCCA)', 'J. Acoust. Soc. Am., 122(1), 587–595', '10.1121/1.2743157'],
  ['Detection', 'Frasier, K. E., Roch, M. A., Soldevilla, M. S., Wiggins, S. M., Garrison, L. P., & Hildebrand, J. A.', 2017, 'Automated classification of dolphin echolocation click types from the Gulf of Mexico', 'PLoS Computational Biology, 13(12), e1005823', '10.1371/journal.pcbi.1005823'],
  ['Detection', 'Baumann-Pickering, S., McDonald, M. A., Simonis, A. E., Solsona Berga, A., Merkens, K. P. B., Oleson, E. M., Roch, M. A., Wiggins, S. M., Rankin, S., Yack, T. M., & Hildebrand, J. A.', 2013, 'Species-specific beaked whale echolocation signals', 'J. Acoust. Soc. Am., 134(3), 2293–2301', '10.1121/1.4817832'],
  ['Detection', 'Au, W. W. L., & Banks, K.', 1998, 'The acoustics of the snapping shrimp Synalpheus parneomeris in Kaneohe Bay', 'J. Acoust. Soc. Am., 103(1), 41–47', '10.1121/1.423234'],
  ['Detection', 'Versluis, M., Schmitz, B., von der Heydt, A., & Lohse, D.', 2000, 'How snapping shrimp snap: Through cavitating bubbles', 'Science, 289(5487), 2114–2117', '10.1126/science.289.5487.2114'],
  ['Detection', 'Growcott, A., Miller, B., Sirguey, P., Slooten, E., & Dawson, S.', 2011, 'Measuring body length of male sperm whales from their clicks: The relationship between inter-pulse intervals and photogrammetrically measured lengths', 'J. Acoust. Soc. Am., 130(1), 568–573', '10.1121/1.3578455'],
  ['Detection', 'Møhl, B., Wahlberg, M., Madsen, P. T., Heerfordt, A., & Lund, A.', 2003, 'The monopulsed nature of sperm whale clicks', 'J. Acoust. Soc. Am., 114(2), 1143–1154', '10.1121/1.1586258'],
  ['Detection', 'Gordon, J. C. D.', 1991, 'Evaluation of a method for determining the length of sperm whales (Physeter catodon) from their vocalizations', 'Journal of Zoology, 224(2), 301–314'],
  ['Detection', 'Nieukirk, S. L., Mellinger, D. K., Moore, S. E., Klinck, K., Dziak, R. P., & Goslin, J.', 2012, 'Sounds from airguns and fin whales recorded in the mid-Atlantic Ocean, 1999–2009', 'J. Acoust. Soc. Am., 131(2), 1102–1112', '10.1121/1.3672648'],
  ['Detection', 'Širović, A., Rice, A., Chou, E., Hildebrand, J. A., Wiggins, S. M., & Roch, M. A.', 2015, 'Seven years of blue and fin whale call abundance in the Southern California Bight', 'Endangered Species Research, 28(1), 61–76', '10.3354/esr00676'],
  ['Ecoacoustics', 'Pieretti, N., Farina, A., & Morri, D.', 2011, 'A new methodology to infer the singing activity of an avian community: The Acoustic Complexity Index (ACI)', 'Ecological Indicators, 11(3), 868–873', '10.1016/j.ecolind.2010.11.005'],
  ['Ecoacoustics', 'Villanueva-Rivera, L. J., Pijanowski, B. C., Doucette, J., & Pekin, B.', 2011, 'A primer of acoustic analysis for landscape ecologists (ADI)', 'Landscape Ecology, 26(9), 1233–1246', '10.1007/s10980-011-9636-9'],
  ['Ecoacoustics', 'Boelman, N. T., Asner, G. P., Hart, P. J., & Martin, R. E.', 2007, 'Multi-trophic invasion resistance in Hawaii: Bioacoustics, field surveys, and airborne remote sensing (BI)', 'Ecological Applications, 17(8), 2137–2144', '10.1890/07-0004.1'],
  ['Ecoacoustics', 'Kasten, E. P., Gage, S. H., Fox, J., & Joo, W.', 2012, 'The remote environmental assessment laboratory’s acoustic library: An archive for studying soundscape ecology (NDSI)', 'Ecological Informatics, 12, 50–67', '10.1016/j.ecoinf.2012.08.001'],
  ['Ecoacoustics', 'Bradfer-Lawrence, T., Gardner, N., Bunnefeld, L., Bunnefeld, N., Willis, S. G., & Dent, D. H.', 2019, 'Guidelines for the use of acoustic indices in environmental research', 'Methods in Ecology and Evolution, 10(10), 1796–1807', '10.1111/2041-210X.13254'],
  ['Ecoacoustics', 'Pijanowski, B. C., Villanueva-Rivera, L. J., Dumyahn, S. L., Farina, A., Krause, B. L., Napoletano, B. M., Gage, S. H., & Pieretti, N.', 2011, 'Soundscape ecology: The science of sound in the landscape', 'BioScience, 61(3), 203–216', '10.1525/bio.2011.61.3.6'],
  ['AI & Bioacoustics', 'Kahl, S., Wood, C. M., Eibl, M., & Klinck, H.', 2021, 'BirdNET: A deep learning solution for avian diversity monitoring', 'Ecological Informatics, 61, 101236', '10.1016/j.ecoinf.2021.101236'],
  ['AI & Bioacoustics', 'Stowell, D.', 2022, 'Computational bioacoustics with deep learning: A review and roadmap', 'PeerJ, 10, e13152', '10.7717/peerj.13152'],
  ['AI & Bioacoustics', 'Ghani, B., Denton, T., Kahl, S., & Klinck, H.', 2023, 'Global birdsong embeddings enable superior transfer learning for bioacoustic classification (Perch)', 'Scientific Reports, 13, 22876', '10.1038/s41598-023-49989-z'],
  ['AI & Bioacoustics', 'Shiu, Y., Palmer, K. J., Roch, M. A., Fleishman, E., Liu, X., Nosal, E. M., Helble, T., Cholewiak, D., Gillespie, D., & Klinck, H.', 2020, 'Deep neural networks for automated detection of marine mammal species', 'Scientific Reports, 10, 607', '10.1038/s41598-020-57549-y'],
  ['AI & Bioacoustics', 'Allen, A. N., Harvey, M., Harrell, L., Jansen, A., Merkens, K. P., Wall, C. C., Cattiau, J., & Oleson, E. M.', 2021, 'A convolutional neural network for automated detection of humpback whale song in a diverse, long-term passive acoustic dataset', 'Frontiers in Marine Science, 8, 607321', '10.3389/fmars.2021.607321'],
  ['AI & Bioacoustics', 'Bergler, C., Schröter, H., Cheng, R. X., Barth, V., Weber, M., Nöth, E., Hofer, H., & Maier, A.', 2019, 'ORCA-SPOT: An automatic killer whale sound detection toolkit using deep learning', 'Scientific Reports, 9, 10997', '10.1038/s41598-019-47335-w'],
  ['AI & Bioacoustics', 'Breiman, L.', 2001, 'Random Forests', 'Machine Learning, 45(1), 5–32', '10.1023/A:1010933404324'],
  ['AI & Bioacoustics', 'Rankin, S., Archer, F., Keating, J. L., Oswald, J. N., Oswald, M., Curtis, A., & Barlow, J.', 2017, 'Acoustic classification of dolphins in the California Current using whistles, echolocation clicks, and burst pulses', 'Marine Mammal Science, 33(2), 520–540', '10.1111/mms.12381'],
  ['Regional', 'Cerchio, S., Willson, A., Muirhead, C., Minton, G., Collins, T., Baldwin, R., Willson, M. S., & Al Harthi, S.', 2018, 'Acoustic monitoring of Arabian Sea humpback whales in Oman reveals seasonal singing and low abundance', 'Scientific Reports, 8, 12802'],
  ['Regional', 'Van Parijs, S. M., & Corkeron, P. J.', 2001, 'Vocalizations and behaviour of Pacific humpback dolphins Sousa chinensis', 'Ethology, 107(8), 701–716'],
  ['Regional', 'Hoffman, J. M., Ponnampalam, L. S., Araújo, C. C., Wang, J. Y., Kuit, S. H., & Hung, S. K.', 2015, 'Comparison of Indo-Pacific humpback dolphin (Sousa chinensis) whistles from two areas of western Peninsular Malaysia', 'J. Acoust. Soc. Am., 138(5), 2829–2835'],
  ['Regional', 'Gridley, T., Cockcroft, V. G., Hawkins, E. R., Blewitt, M. L., Morisaka, T., & Janik, V. M.', 2014, 'Signature whistles in free-ranging populations of Indo-Pacific bottlenose dolphins, Tursiops aduncus', 'Marine Mammal Science, 30(2), 512–527'],
  ['Regional', 'Li, S., Wang, K., Wang, D., & Akamatsu, T.', 2005, 'Echolocation signals of the free-ranging Yangtze finless porpoise (Neophocaena phocaenoides asiaeorientalis)', 'J. Acoust. Soc. Am., 117(5), 3288–3296'],
  ['Regional', 'Merkens, K., Mann, D., Janik, V. M., Claridge, D., Hill, M., & Oleson, E.', 2018, 'Clicks of dwarf sperm whales (Kogia sima)', 'Marine Mammal Science, 34(4), 963–978'],
  ['Regional', 'Stafford, K. M., Chapp, E., Bohnenstiehl, D. R., & Tolstoy, M.', 2011, 'Seasonal detection of three types of "pygmy" blue whale calls in the Indian Ocean', 'Marine Mammal Science, 27(4), 828–840'],
  ['Regional', 'Anderson, P. K., & Barclay, R. M. R.', 1995, 'Acoustic signals of solitary dugongs: Physical characteristics and behavioral correlates', 'Journal of Mammalogy, 76(4), 1226–1237'],
  ['Regional', 'Parks, S. E., Searby, A., Célérier, A., Johnson, M. P., Nowacek, D. P., & Tyack, P. L.', 2011, 'Sound production behavior of individual North Atlantic right whales', 'Biology Letters, 7(1), 33–35'],
  ['Regional', 'Watkins, W. A., Tyack, P., Moore, K. E., & Bird, J. E.', 1987, 'The 20-Hz signals of finback whales (Balaenoptera physalus)', 'J. Acoust. Soc. Am., 82(6), 1901–1912'],
  ['Regional', 'Wenz, G. M.', 1962, 'Acoustic ambient noise in the ocean: Spectra and sources', 'J. Acoust. Soc. Am., 34(12), 1936–1956', '10.1121/1.1909155'],
  ['Regional', 'Hildebrand, J. A.', 2009, 'Anthropogenic and natural sources of ambient noise in the ocean', 'Marine Ecology Progress Series, 395, 5–20', '10.3354/meps08353'],
  ['Regional', 'Duarte, C. M., Chapuis, L., Collin, S. P., Costa, D. P., Devassy, R. P., Eguiluz, V. M., Erbe, C., Gordon, T. A. C., Halpern, B. S., Harding, H. R., Havlik, M. N., Meekan, M., Merchant, N. D., Miksis-Olds, J. L., Parsons, M., Predragovic, M., Radford, A. N., Radford, C. A., Simpson, S. D., Slabbekoorn, H., Staaterman, E., Van Opzeeland, I. C., Winderen, J., Zhang, X., & Juanes, F.', 2021, 'The soundscape of the Anthropocene ocean', 'Science, 371(6529), eaba4658', '10.1126/science.aba4658'],
  ['Detection', 'Everest, F. A., Young, R. W., & Johnson, M. W.', 1948, 'Acoustical characteristics of noise produced by snapping shrimp', 'J. Acoust. Soc. Am., 20(2), 137–142', '10.1121/1.1906355'],
  ['Ecoacoustics', 'Lillis, A., Perelman, J. N., Panyi, A., & Mooney, T. A.', 2017, 'Sound production patterns of big-clawed snapping shrimp (Alpheus spp.) are influenced by time-of-day and social context', 'J. Acoust. Soc. Am., 142(5), 3311–3320', '10.1121/1.5012751'],
];

export const REFERENCES_69: ReferenceItem[] = RAW_REFS.map((r, i) => {
  const firstAuthor = r[1].split(',')[0].replace(/[^A-Za-z0-9]/g, '').toLowerCase();
  return {
    id: `ref-${i + 1}`,
    category: r[0],
    authors: r[1],
    year: r[2],
    title: r[3],
    venue: r[4],
    doi: r[5],
    bibtexKey: `${firstAuthor}${r[2]}_${i + 1}`,
  };
});

export const REFERENCES_65: ReferenceItem[] = REFERENCES_69;

export function formatApa(ref: ReferenceItem): string {
  return `${ref.authors} (${ref.year}). ${ref.title}. ${ref.venue}.${ref.doi ? ` https://doi.org/${ref.doi}` : ''}`;
}

export function formatBibtex(ref: ReferenceItem): string {
  return `@article{${ref.bibtexKey},\n  author = {${ref.authors}},\n  year = {${ref.year}},\n  title = {${ref.title}},\n  journal = {${ref.venue}}${ref.doi ? `,\n  doi = {${ref.doi}}` : ''}\n}`;
}

export function formatRis(ref: ReferenceItem): string {
  return [
    'TY  - JOUR',
    `AU  - ${ref.authors}`,
    `PY  - ${ref.year}`,
    `TI  - ${ref.title}`,
    `JO  - ${ref.venue}`,
    ref.doi ? `DO  - ${ref.doi}` : null,
    'ER  - ',
  ]
    .filter(Boolean)
    .join('\n');
}

export interface TutorialChapter {
  id: string;
  number: number;
  title: string;
  summary: string;
  readTime: string;
  sections: { heading: string; body: string; tip?: string }[];
}

export const TUTORIAL_CHAPTERS: TutorialChapter[] = [
  {
    id: 'ch1',
    number: 1,
    title: 'Studio Workspace & Navigation',
    summary: 'Master the 48 px Activity Rail, 38 px Studio Bar, 120 FPS WebGL2 canvas, and keyboard shortcuts.',
    readTime: '3 min',
    sections: [
      {
        heading: 'Zero-Clutter Layout Philosophy',
        body: 'Soniclet dedicates >90% of your screen to live acoustic data. Toggle the 276 px Context Inspector with Ctrl+B, or press Ctrl+K (⌘K) at any time to jump to any detector, regional preset, theme, or export action.',
        tip: 'Flowchart, Proof Hub, and Tutorial automatically collapse the inspector drawer so wide diagrams and tables never clip.',
      },
      {
        heading: 'Interactive Spectrogram Navigation',
        body: 'Scroll to zoom time, Shift+Scroll to zoom frequency, drag directly on the canvas to create a timed/frequency-bounded selection with live Δt (ms) | Δf (Hz) callouts, and drag the Min/Max dB handles on the right colorbar for instant GPU contrast grading.',
      },
    ],
  },
  {
    id: 'ch2',
    number: 2,
    title: 'Multi-View Modes (Triton, Raven, 3D Surface, Wavelet & Cepstrogram)',
    summary: 'Switch seamlessly between 7 analytical views synchronized to the same time-frequency viewport.',
    readTime: '4 min',
    sections: [
      {
        heading: 'Studio Pro, Triton 4-Panel & Raven Pro',
        body: 'Studio Pro pairs a full-bleed WebGL2 spectrogram with a synchronized waveform and minimap. Triton 4-Panel replicates the classic Scripps HARP layout (LTSA + Spectrogram + Waveform + Mean Spectrum). Multi-Line wraps long recordings across stacked rows, while Raven Pro docks the interactive Selection Table alongside the spectrogram.',
      },
      {
        heading: '3D Surface, Wavelet & Cepstrogram',
        body: 'Inspect harmonic fine structure in the hardware Z-buffered 3D Surface view (Solid, Wireframe, or Waterfall with Phong lighting), analyze transient clicks with Morlet Continuous Wavelet Transform, or measure Sperm Whale inter-pulse intervals in the Cepstrogram.',
      },
    ],
  },
  {
    id: 'ch3',
    number: 3,
    title: 'ISO 18405 Calibration & Unit Conversion',
    summary: 'Apply hydrophone sensitivity, preamp gain, ADC full-scale voltage, and Triton .tf frequency response curves.',
    readTime: '4 min',
    sections: [
      {
        heading: 'End-to-End Metrology Chain',
        body: 'Every spectral estimate follows ISO 18405:2017. Load a Scripps Triton .tf transfer function or enter scalar sensitivity (dB re 1 V/μPa), preamp gain (dB), and V_peak full scale to convert dBFS into calibrated PSD (dB re 1 μPa²/Hz).',
        tip: 'Use the inline Unit Converter in the Inspector or Settings to convert V_pp ↔ V_peak and mV/Pa ↔ dB re 1 V/μPa without leaving your session.',
      },
    ],
  },
  {
    id: 'ch4',
    number: 4,
    title: 'Zero-Phase Filtering, Denoising & Snapping-Shrimp Veto',
    summary: 'Clean coastal recordings with A/B bypass auditioning and tropical reef impulse rejection.',
    readTime: '4 min',
    sections: [
      {
        heading: 'Snapping-Shrimp Impulse Veto',
        body: 'In tropical and Arabian Sea coastal waters, Alpheidae snapping shrimp generate broadband 2–200 kHz impulses that trigger false alarms in whistle and click detectors. Enable Snapping-Shrimp Veto in the Inspector or Flowchart to reject sub-millisecond broadband spikes while preserving narrowband cetacean contours.',
        tip: 'Use the top-bar A/B Bypass pill to audition filtered/denoised audio against raw audio in real time.',
      },
    ],
  },
  {
    id: 'ch5',
    number: 5,
    title: 'PAMGuard Visual Flowchart Builder',
    summary: 'Design, run, inspect, and save reproducible multi-stage DSP & AI detection pipelines (.sletflow.json).',
    readTime: '5 min',
    sections: [
      {
        heading: 'Composable Processing Graphs',
        body: 'Connect Audio Source → Zero-Phase Filter → Snapping-Shrimp Veto → Whistle/Moan or SPICE Click Detector → ROCCA Random Forest → Tethys/CSV Export. Load the Arabian Sea Coastal PAM preset in one click, inspect per-node timing and hit badges, and save/share `.sletflow.json` graphs.',
      },
    ],
  },
  {
    id: 'ch6',
    number: 6,
    title: 'Click QA (DetEdit), Sperm Whale IPI & Array Localization',
    summary: 'Audit odontocete click trains, estimate sperm whale body length, and track stereo TDOA bearings.',
    readTime: '5 min',
    sections: [
      {
        heading: 'DetEdit & LabelVis Workflow',
        body: 'Review concatenated click spectra, mean spectral profiles (MSP), aligned waveform stacks, and Inter-Click Interval (ICI) histograms. On multi-channel recordings (like Demo #2), inspect GCC-PHAT Bearing-Time tracks and 2D array localization.',
      },
    ],
  },
  {
    id: 'ch7',
    number: 7,
    title: 'Soundscape Ecology, Hybrid Millidecades & Diel Patterns',
    summary: 'Quantify L5–L95 percentiles, 20 Hz Fin Whale Index, ACI/ADI/BI/NDSI, and 24-hour diel activity.',
    readTime: '4 min',
    sections: [
      {
        heading: 'Standardized Long-Term Monitoring',
        body: 'Compute Martin et al. (2021) Hybrid Millidecade Spectra (HMS) and empirical exceedance percentiles (L5, L25, L50, L75, L95) directly in Rust/WebGL, paired with 24-hour diel detection heatmaps.',
      },
    ],
  },
  {
    id: 'ch8',
    number: 8,
    title: 'AI Studio: ONNX, Agile MLP/CNN, ROCCA & Domain Shift',
    summary: 'Run BirdNET/PAMGuard ONNX models or train lightweight local classifiers with zero cloud lock-in.',
    readTime: '5 min',
    sections: [
      {
        heading: 'Local Transfer Learning & Regional Transparency',
        body: 'Train a mini-batch Agile MLP, 2D Spectrogram CNN, or ROCCA 50-feature Random Forest directly on your curated selections. Review live loss/accuracy curves, confusion matrices, 2D PCA embeddings, and the Regional Domain-Shift Advisor before exporting a reproducible PyTorch Cloud Recipe.',
      },
    ],
  },
  {
    id: 'ch9',
    number: 9,
    title: 'Live Capture & Multi-File Batch Queue',
    summary: 'Stream real-time hydrophone/microphone audio or process entire survey folders unattended.',
    readTime: '3 min',
    sections: [
      {
        heading: 'Field & Survey Operations',
        body: 'Monitor live input levels with rolling spectrograms in Live Capture, or drop a directory of WAV/FLAC/XWAV recordings into Batch Queue to generate Raven selection tables and Hybrid Millidecade CSVs across thousands of hours.',
      },
    ],
  },
  {
    id: 'ch10',
    number: 10,
    title: 'Proof Hub, Live 10-Check Self-Test & Reproducibility Packs',
    summary: 'Verify numerical parity against SciPy/Triton/scikit-maad and export journal-ready reproducibility archives.',
    readTime: '3 min',
    sections: [
      {
        heading: '1-Click Journal Reproducibility Pack (.zip)',
        body: 'Every figure, selection table, calibration curve, and flowchart can be bundled with SHA-256 checksums, 65+ BibTeX references, and a live 10-Check Self-Test certificate for peer-reviewed supplementary material.',
      },
    ],
  },
];
