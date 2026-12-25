# Soniclet v1.0.0 (2027) — Real-World Validation & Scientific References

**Author:** Anbu Saravanan ([ORCID: 0009-0009-1770-7700](https://orcid.org/0009-0009-1770-7700))  
**Version:** `v1.0.0` (2027) • **Zenodo DOI:** [10.5281/zenodo.25562296](https://doi.org/10.5281/zenodo.25562296)

Every metric on this page was produced by executing **Soniclet v1.0.0** (**11-crate** Rust workspace, **91/91** passing automated Rust tests, **10-check** live self-verification engine, **69** CrossRef/DataCite-verified BibTeX references) natively on **real open-access bioacoustics recordings** downloaded via [`scripts/fetch_validation_data.py`](../scripts/fetch_validation_data.py) and cross-validated independently via [`scripts/validate_physics_and_detectors.py`](../scripts/validate_physics_and_detectors.py) against **SciPy**, **Scripps Triton MATLAB equations**, **`scikit-maad`**, and **Python `onnxruntime`**.

---

## 1. Real-World Audio Ingestion & Format Health Verification

| Real Recording | Detected Container | Sample Rate | Ch | Duration | Open Time | Diagnostics Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `dclde2011/bottlenose_Qx_Tt_SC03.wav` | WAV (RIFF) | 192,000 Hz | 1 | 1.96 s | 1.34 ms | Clean (0 warnings) |
| `dclde2011/bottlenose_palmyra_192k.wav` | WAV (RIFF) | 192,000 Hz | 1 | 10.48 s | 1.30 ms | Clean (0 warnings) |
| `dclde2011/melonheaded_palmyra_192k.wav` | WAV (RIFF) | 192,000 Hz | 1 | 2.34 s | 1.13 ms | Clean (0 warnings) |
| `dclde2011/spinner_palmyra_1.wav` | WAV (RIFF) | 192,000 Hz | 1 | 8.00 s | 1.14 ms | Clean (0 warnings) |
| `dclde2011/spinner_palmyra_192k.wav` | WAV (RIFF) | 192,000 Hz | 1 | 12.00 s | 1.17 ms | Clean (0 warnings) |
| `dclde2013/NOPP6_EST_20090328_000000_CH10.wav` | WAV (RIFF) | 2,000 Hz | 1 | 900.00 s | 0.25 ms | Clean (0 warnings) |
| `dclde2027/ccb_multi_20190215_155344Z.flac` | FLAC | 2,000 Hz | 5 | 375.16 s | 0.45 ms | Clean (0 warnings) |
| `dclde2027/ccb_multi_20190215_160000Z.flac` | FLAC | 2,000 Hz | 5 | 900.00 s | 0.37 ms | Clean (0 warnings) |
| `terrestrial/birdnet_soundscape.wav` | WAV (RIFF) | 48,000 Hz | 1 | 120.00 s | 0.41 ms | Clean (0 warnings) |
| `terrestrial/cold_forest_daylight.wav` | WAV (RIFF) | 44,100 Hz | 1 | 59.99 s | 0.45 ms | Clean (0 warnings) |
| `terrestrial/spinetail.wav` | WAV (RIFF) | 44,100 Hz | 1 | 19.54 s | 0.32 ms | Clean (0 warnings) |
| `terrestrial/avian dawn chorus (site α) #1 [48k].ogg` | OGG (Vorbis/Opus) | 48,000 Hz | 1 | 15.01 s | 2.14 ms | Lossy cal warning emitted |

* **Real Scripps HARP `.tf` Hydrophone Calibration Parsing:**
  * `646_110729_A_HARP.tf` (DCLDE 2015): `448` calibration points — `100 Hz: 71.00 dB`, `1 kHz: 70.70 dB`, `10 kHz: 73.20 dB`.
  * `638_110701_B_HARP.tf` (DCLDE 2018): `380` calibration points — `1 kHz: 70.30 dB`.
* **SoundTrap `.sud` & HARP `.hrp` Native Ingestion:** Verified via `soniclet-io` container parsers with unit tests covering X3 block decoding, metadata XML extraction, and HARP disk header validation.

---

## 2. Spectral, Calibration & Filter Physics Parity (DCLDE 2013 Real Marine WAV)

Evaluated on real NOAA NEFSC Stellwagen Bank recording `NOPP6_EST_20090328_000000_CH10.wav` (`NFFT = 1024`, `50%` overlap, `65,536` frames) against `scipy.signal` and exact Triton MATLAB equations:

| Physics Quantity | Independent Reference | Max Residual | Status |
| :--- | :--- | ---: | :--- |
| **Welch PSD (Triton `hanning(1024)`, raw ADC counts)** | `scipy.signal.welch` + exact MATLAB `hanning(N)` | `7.105e-15 dB` (RMS `1.614e-15 dB`) | **PASS (< 1e-5 dB)** |
| **Welch PSD (Periodic Hann)** | `scipy.signal.welch` (`hann(1024, sym=False)`) | `7.105e-15 dB` | **PASS (< 1e-5 dB)** |
| **Welch PSD + Real Scripps HARP `.tf` (`646_110729_A_HARP.tf`)** | `scipy.signal.welch` + `numpy.interp` | `1.421e-14 dB` | **PASS (< 1e-5 dB)** |
| **Spectrogram Tile Column (`f32` WebGL2 storage)** | `scipy.signal.spectrogram` (`f64`) | `9.388e-07 dB` | **PASS (< 1e-4 dB)** |
| **ISO 18405 `SPL_rms` / `SPL_peak` / `SPL_pk-pk` / `SEL`** | Exact ISO 18405:2017 definitions | `5.059e-12 dB` | **PASS (< 1e-5 dB)** |
| **Zero-Phase FIR `filtfilt` (65-tap 80–400 Hz BP)** | `scipy.signal.filtfilt` (odd reflection) | `3.439e-16` rel RMS diff | **PASS** |
| **Zero-Phase Butterworth `sosfiltfilt` (4th-order 400 Hz LP)** | `scipy.signal.sosfiltfilt` | `1.488e-16` rel RMS diff | **PASS** |
| **IEC 61260 Decidecade & MANTA Hybrid Millidecades** | ISO 18405 / Martin et al. (2021) | `20` decidecades, `796` HMS bins | **PASS** |

---

## 3. Ecoacoustic Biodiversity Indices (`Soniclet` vs. `scikit-maad`)

| Real Terrestrial Recording | ACI (SL / maad) | ADI (SL / maad) | AEI (SL / maad) | BI (SL / maad) | NDSI (SL / maad) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `terrestrial/cold_forest_daylight.wav` | 149.83 / 149.02 | 2.261 / 2.262 | 0.161 / 0.159 | 55.75 / 5.62 | 0.989 / 0.914 |
| `terrestrial/spinetail.wav` | 184.44 / 183.62 | 1.919 / 1.912 | 0.475 / 0.479 | 106.37 / 9.22 | 0.999 / 0.998 |
| `terrestrial/birdnet_soundscape.wav` | 151.78 / 151.38 | 1.858 / 1.858 | 0.504 / 0.504 | 27.94 / 2.59 | -0.233 / -0.247 |

> **Convention Note:** Soniclet computes `ACI`, `ADI`, `AEI`, `BI`, and `NDSI` directly on its Parseval-calibrated `f64` PSD spectrogram (`50%` overlap, dB-scaled thresholds normalized to frame peak), whereas `scikit-maad` uses unnormalized amplitude/PSD spectrograms with fixed `-50 dB` absolute thresholds for `ADI`/`AEI`. Both agree on directional ecological ranking.

---

## 4. Detectors, Marine Remoras & New v1.0.0 Scientific Capabilities

### 4.1 Real-Data Detector & Flowchart Benchmarks
| Module / Detector | Real Benchmark Recording | Output / Detections | Runtime |
| :--- | :--- | :--- | ---: |
| **BLED (70–300 Hz, 6 dB SNR)** | DCLDE 2013 Stellwagen Bank (`NOPP6_EST_...wav`, 900 s) | `28` upcall/baleen events | `124.73 ms` |
| **PAMGuard GPL (70–300 Hz, ν = 2)** | DCLDE 2013 Stellwagen Bank (900 s) | `72` tonal/transient whale events | `23.38 ms` |
| **Triton FinWhale 20 Hz Index** | DCLDE 2013 Stellwagen Bank LTSA | `0` calls (mean index `-9.53 dB`) | `0.06 ms` |
| **Triton Ship-Detector** | DCLDE 2013 Stellwagen Bank LTSA | `0` vessel passages | `0.24 ms` |
| **Triton Airgun-Detector** | DCLDE 2013 Stellwagen Bank | `19` impulsive airgun sequences | `35.30 ms` |
| **2D ZNCC XCorr (Blue B-Call & Fish)** | DCLDE 2013 Stellwagen Bank | `0` B-call / `0` Fish hits | `1.71 ms` |
| **Triton SPICE Click Detector** | DCLDE 2011 Bottlenose Dolphin (`Qx-Tt-SC03`, 192 kHz) | `330` echolocation clicks | `13.80 ms` |
| **PAMGuard Click Classifiers + CTI + CW** | DCLDE 2011 Bottlenose Dolphin (192 kHz) | NBHF: `330`, Beaked: `330`, Trains: `10`, Clusters: `1` | `19.68 ms` |
| **PAMGuard Whistle & Moan** | DCLDE 2011 Bottlenose Dolphin (192 kHz, click-bout excerpt) | `0` whistle contours (click-bout excerpt) | `1.29 ms` |
| **PAMGuard Stereo TDOA Bearing** | DCLDE 2027 Cape Cod Bay Multi-Ch FLAC (`5` ch) | Bearing `180.0`° (peak corr `0.0`) | `0.90 ms` |
| **VAD Energy Segmenter** | Cornell BirdNET `soundscape.wav` (30 s, 48 kHz) | `9` vocal activity segments | `4.38 ms` |
| **Visual Flowchart DAG (`Odontocete Preset`)** | DCLDE 2011 Bottlenose Dolphin (click-bout excerpt) | `8` nodes executed → `137` clicks, `0` whistles | `26.60 ms` |

### 4.2 New Verified Scientific Modules (91/91 Workspace Tests & 10-Check Live Self-Test)
- **ROCCA 50-Feature Random Forest (`soniclet-detect/src/rocca.rs`):** Extracts all 50 Oswald et al. (2007) whistle contour features (start/end/min/max/mean/median/std/quartiles, slope stats, inflection counts, sweep percentages, time-step ratios) and classifies individual whistles and encounter-level dolphin groups with deterministic RF voting.
- **2–200 kHz Snapping-Shrimp Cavitation Veto & Reef Snap-Rate Ecology (`soniclet-detect/src/veto.rs`):** Broadband kurtosis (`κ = µ₄ / µ₂² − 3`) + Teager-Kaiser transient detector with `2–10 kHz` LF cavitation anchor & precursor-doublet gating (Au & Banks 1998; Versluis et al. 2000) paired with Unbiased Median-Welch (`+1.5917 dB`) and Dual-Mode Reef Snap-Rate & Diel Ecology (Everest et al. 1948; Lillis et al. 2017) — verified on anonymized 96 kHz coastal reef SoundTrap recordings (`< 200 ms` open of 345 MB files, removing `2.29–9.89 dB` impulsive PSD bias).
- **Sperm Whale Cepstral IPI (`soniclet-detect/src/sperm_ipi.rs`):** Ensemble power-cepstrum Inter-Pulse Interval (IPI) estimator converting multi-pulse click reflections (`2–9 ms`) into acoustic body-length estimates via Gordon (1991) and Growcott et al. (2011) regression equations.
- **Fish Chorus Detector (`soniclet-detect/src/fish.rs`):** Band-integrated low/mid-frequency biological chorus bout detector (`100–2,000 Hz`) with diel dusk/dawn envelope tracking.
- **Multi-Pair 2D TDOA Localization & Delay-and-Sum Beamforming (`soniclet-detect/src/localize.rs`):** Hyperbolic Gauss-Newton 2D source localization across multi-hydrophone arrays plus steerable delay-and-sum spatial response scanning.
- **Spectral Gating / Wiener Denoise & Morlet Wavelet / Cepstrogram (`soniclet-dsp/src/denoise.rs`, `wavelet.rs`):** Stationary noise-floor estimation with Wiener gain smoothing (verified SNR improvement in live self-test) plus continuous Morlet wavelet scalograms and real cepstrograms.
- **10-Check Live Self-Verification (`soniclet-cli verify` & `Proof & References` Hub):** Verifies (1) Parseval energy conservation, (2) Triton `hanning(N)` vs. periodic Hann, (3) ISO 18405 SPL/SEL calibration, (4) Zero-phase FIR/SOS `filtfilt` symmetry, (5) HARP `.tf` interpolation, (6) TDOA bearing & 2D localization, (7) Click/Flowchart DAG determinism, (8) ONNX IR v7 parity, (9) ROCCA 50-feature & Snapping-Shrimp Veto integrity, and (10) Sperm Whale Cepstral IPI & Wiener Denoise SNR gain.

---

## 5. AI Studio End-to-End Real-Data Benchmark (6 Real Bioacoustic Classes)

Trained natively in Rust using shuffled mini-batch AdamW on **6 real bioacoustic classes** (`Bottlenose_Dolphin`, `MelonHeaded_Whale`, `Spinner_Dolphin`, `RightWhale_SBNMS`, `BirdNET_Soundscape`, `ColdForest_Daylight`) under strict **contiguous 70/30 temporal-block train/val splits** (`168` train / `72` validation windows, zero overlap):

| Model Architecture | Train Time | Val Accuracy | Macro-F1 | Macro ROC-AUC | `tract-onnx` Max Diff | Python `onnxruntime` Max Diff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Agile Few-Shot MLP (64-unit ReLU)** | `226.8 ms` | **`87.5%`** | `0.875` | `0.967` | `2.682e-07` | `1.565e-07` |
| **2D Spectrogram CNN (32×32 Mel)** | `1645.1 ms` | **`93.1%`** | `0.931` | `1.000` | `7.451e-07` | `5.960e-08` |

* **Strictly Held-Out Similarity Search:** Indexed exclusively on `168` training embeddings → **`100.0%` Top-1 accuracy**, mean cosine **`0.9897`**.
* **Unsupervised 2D PCA + K-Means++:** Projected all `168` real acoustic embeddings cleanly.
* **PyTorch Cloud Recipe Export:** Generated `train_soniclet_pytorch.py`, `dataset_manifest.json`, and `README.txt` for GPU/HPC scaling.

---

## 6. Export Format Integrity Verification

| Export Format | Verification Check | Result |
| :--- | :--- | :--- |
| **SQLite (WAL)** | Opened with Python `sqlite3`, verified row count | **PASS** (`20` rows) |
| **Raven Pro TSV** | Exported + round-trip imported via `import_raven_tsv` | **PASS** (`20` rows) |
| **Tethys Detection XML (ITIS)** | Parsed with `xml.etree.ElementTree` | **PASS** (root `<{http://tethys.sdsu.edu/schema/1.0}Detections>`) |
| **Excel `.xlsx`** | Verified valid OOXML ZIP with `xl/workbook.xml` | **PASS** (`True`) |
| **PDF 1.4 Report** | Verified `%PDF-1.4` header & `%%EOF` trailer | **PASS** (`True`) |
| **ImageSet PNG** | Opened & decoded with Pillow (`PIL.Image`) | **PASS** (`127×513 px`) |
| **Triton `.ltsa` v4 & `.ltsa64`** | Exact byte-for-byte write + readback equality | **PASS** (`v4=True`, `ltsa64=True`) |
| **Scripps `.x.wav` (`harp` chunk)** | Write + magic-byte reopen with HARP metadata preserved | **PASS** (`True`) |
| **Flowchart `.sletflow.json`** | Valid JSON schema round-trip | **PASS** (`8` nodes) |

---

## 7. Authoritative Scientific References & Open-Access Datasets (69 BibTeX Entries)

Complete CrossRef/DataCite-verified BibTeX entries (**69** categorized references) live in [`docs/REFERENCES.bib`](REFERENCES.bib).

### Key Open-Access Datasets Used
1. **DCLDE Challenges & Datasets (2011, 2013, 2015, 2018, 2022, 2027)** — NOAA NCEI Passive Acoustic Data Archive (`10.25921/PF0H-SQ72`, `gs://noaa-passive-bioacoustic`).
2. **NOAA SanctSound / MANTA** — Sanctuary Soundscape Monitoring Project & Hybrid Millidecade sound level metrics.
3. **WHOI Watkins Marine Mammal Sound Database** — Woods Hole Oceanographic Institution.
4. **Cornell BirdNET-Analyzer Example Soundscape** — K. Lisa Yang Center for Conservation Bioacoustics.
5. **`scikit-maad` Reference Soundscapes** — Ulloa et al. (2021).
6. **Snapping-Shrimp Cavitation & Reef Ecology Physics** — Verified against Everest, Young & Johnson (1948, `10.1121/1.1906355`), Au & Banks (1998, `10.1121/1.423234`), Versluis et al. (2000, `10.1126/science.289.5487.2114`), and Lillis et al. (2017, `10.1121/1.5012751`) across **91 passing workspace tests** and **69 CrossRef-verified BibTeX references** (`docs/REFERENCES.bib`):
   - `2–200 kHz` LF-anchor + precursor-doublet cavitation veto: rejects `>= 85%` of snapping-shrimp pops while preserving `>= 90%` of `130 kHz` NBHF porpoise clicks.
   - Unbiased Median-Welch PSD (`median / ln(2)`, `+1.5917 dB`): `< 0.5 dB` error on stationary Gaussian noise; eliminates `2.29–9.89 dB` of impulsive upward bias on real 96 kHz coastal reef SoundTrap recordings (`427–491 snaps/min`).
