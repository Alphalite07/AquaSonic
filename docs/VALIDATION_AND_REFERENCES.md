# AquaSonic v1.0.0 (2027) — Real-World Validation & Scientific References

**Author:** Anbu Saravanan ([ORCID: 0009-0009-1770-7700](https://orcid.org/0009-0009-1770-7700))  
**Version:** `v1.0.0` (2027) • **Zenodo DOI:** [10.5281/zenodo.25562296](https://doi.org/10.5281/zenodo.25562296)

Every metric on this page was produced by executing AquaSonic v1.0.0 natively on **real open-access bioacoustics recordings** downloaded via [`scripts/fetch_validation_data.py`](../scripts/fetch_validation_data.py) and cross-validated independently via [`scripts/validate_physics_and_detectors.py`](../scripts/validate_physics_and_detectors.py) against **SciPy**, **Scripps Triton MATLAB equations**, **`scikit-maad`**, and **Python `onnxruntime`**.

---

## 1. Real-World Audio Ingestion & Format Health Verification

| Real Recording | Detected Container | Sample Rate | Ch | Duration | Open Time | Diagnostics Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `dclde2011/bottlenose_Qx_Tt_SC03.wav` | WAV (RIFF) | 192,000 Hz | 1 | 1.96 s | 5.84 ms | Clean (0 warnings) |
| `dclde2011/bottlenose_palmyra_192k.wav` | WAV (RIFF) | 192,000 Hz | 1 | 10.48 s | 4.63 ms | Clean (0 warnings) |
| `dclde2011/melonheaded_palmyra_192k.wav` | WAV (RIFF) | 192,000 Hz | 1 | 2.34 s | 4.92 ms | Clean (0 warnings) |
| `dclde2011/spinner_palmyra_1.wav` | WAV (RIFF) | 192,000 Hz | 1 | 8.00 s | 5.22 ms | Clean (0 warnings) |
| `dclde2011/spinner_palmyra_192k.wav` | WAV (RIFF) | 192,000 Hz | 1 | 12.00 s | 4.58 ms | Clean (0 warnings) |
| `dclde2013/NOPP6_EST_20090328_000000_CH10.wav` | WAV (RIFF) | 2,000 Hz | 1 | 900.00 s | 0.18 ms | Clean (0 warnings) |
| `dclde2027/ccb_multi_20190215_155344Z.flac` | FLAC | 2,000 Hz | 5 | 375.16 s | 4.73 ms | Clean (0 warnings) |
| `dclde2027/ccb_multi_20190215_160000Z.flac` | FLAC | 2,000 Hz | 5 | 900.00 s | 3.42 ms | Clean (0 warnings) |
| `terrestrial/birdnet_soundscape.wav` | WAV (RIFF) | 48,000 Hz | 1 | 120.00 s | 3.84 ms | Clean (0 warnings) |
| `terrestrial/cold_forest_daylight.wav` | WAV (RIFF) | 44,100 Hz | 1 | 59.99 s | 4.11 ms | Clean (0 warnings) |
| `terrestrial/spinetail.wav` | WAV (RIFF) | 44,100 Hz | 1 | 19.54 s | 4.13 ms | Clean (0 warnings) |
| `terrestrial/avian dawn chorus (site α) #1 [48k].ogg` | OGG (Vorbis/Opus) | 48,000 Hz | 1 | 15.01 s | 5.19 ms | Lossy cal warning emitted |

* **Real Scripps HARP `.tf` Hydrophone Calibration Parsing:**
  * `646_110729_A_HARP.tf` (DCLDE 2015): `448` calibration points — `100 Hz: 71.00 dB`, `1 kHz: 70.70 dB`, `10 kHz: 73.20 dB`.
  * `638_110701_B_HARP.tf` (DCLDE 2018): `380` calibration points — `1 kHz: 70.30 dB`.
* **Lossy Codec & Unicode Filename Integrity:** `avian dawn chorus (site α) #1 [48k].ogg` opened cleanly with magic-byte sniffing and emitted an explicit **Lossy Calibration Integrity Warning** (`calibration_reliable = false`).

---

## 2. Spectral, Calibration & Filter Physics Parity (DCLDE 2013 Real Marine WAV)

Evaluated on real NOAA NEFSC Stellwagen Bank recording `NOPP6_EST_20090328_000000_CH10.wav` (`NFFT = 1024`, `50%` overlap, `65,536` frames) against `scipy.signal` and exact Triton MATLAB equations:

| Physics Quantity | Independent Reference | Max Residual | Status |
| :--- | :--- | ---: | :--- |
| **Welch PSD (Triton `hanning(1024)`, raw ADC counts)** | `scipy.signal.welch` + exact MATLAB `hanning(N)` | `7.105e-15 dB` (RMS `1.614e-15 dB`) | **PASS (< 1e-5 dB)** |
| **Welch PSD (Periodic Hann)** | `scipy.signal.welch` (`hann(1024, sym=False)`) | `7.105e-15 dB` | **PASS (< 1e-5 dB)** |
| **Welch PSD + Real Scripps HARP `.tf` (`646_110729_A_HARP.tf`)** | `scipy.signal.welch` + `numpy.interp` | `1.421e-14 dB` | **PASS (< 1e-5 dB)** |
| **Spectrogram Tile Column (`f32` GPU storage)** | `scipy.signal.spectrogram` (`f64`) | `9.388e-07 dB` | **PASS (< 1e-4 dB)** |
| **ISO 18405 `SPL_rms` / `SPL_peak` / `SPL_pk-pk` / `SEL`** | Exact ISO 18405:2017 definitions | `5.059e-12 dB` | **PASS (< 1e-5 dB)** |
| **Zero-Phase FIR `filtfilt` (65-tap 80–400 Hz BP)** | `scipy.signal.filtfilt` (odd reflection) | `3.439e-16` rel RMS diff | **PASS** |
| **Zero-Phase Butterworth `sosfiltfilt` (4th-order 400 Hz LP)** | `scipy.signal.sosfiltfilt` | `1.488e-16` rel RMS diff | **PASS** |
| **IEC 61260 Decidecade & MANTA Hybrid Millidecades** | ISO 18405 / Martin et al. (2021) | `20` decidecades, `796` HMS bins | **PASS** |

![Figure 1 — Welch PSD & Real Scripps HARP .tf Calibration Overlay (AquaSonic vs. SciPy / MATLAB Triton)](../assets/validation_charts/fig1_psd_tf_overlay.png)

![Figure 2 — Zero-Phase FIR filtfilt & Butterworth sosfiltfilt Comparison (AquaSonic vs. SciPy)](../assets/validation_charts/fig2_zerophase_filter_comparison.png)

![Figure 3 — ISO 18405 Soundscape Spectrum: IEC 61260-1 Decidecades & MANTA Hybrid Millidecades (HMS)](../assets/validation_charts/fig3_soundscape_hms_decidecade.png)

---

## 3. Ecoacoustic Biodiversity Indices (`AquaSonic` vs. `scikit-maad`)

| Real Terrestrial Recording | ACI (AQ / maad) | ADI (AQ / maad) | AEI (AQ / maad) | BI (AQ / maad) | NDSI (AQ / maad) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `terrestrial/cold_forest_daylight.wav` | 149.83 / 149.02 | 2.261 / 2.262 | 0.161 / 0.159 | 55.75 / 5.62 | 0.989 / 0.914 |
| `terrestrial/spinetail.wav` | 184.44 / 183.62 | 1.919 / 1.912 | 0.475 / 0.479 | 106.37 / 9.22 | 0.999 / 0.998 |
| `terrestrial/birdnet_soundscape.wav` | 151.78 / 151.38 | 1.858 / 1.858 | 0.504 / 0.504 | 27.94 / 2.59 | -0.233 / -0.247 |

> **Convention Note:** AquaSonic computes `ACI`, `ADI`, `AEI`, `BI`, and `NDSI` directly on its Parseval-calibrated `f64` PSD spectrogram (`50%` overlap, dB-scaled thresholds normalized to frame peak), whereas `scikit-maad` uses unnormalized amplitude/PSD spectrograms with fixed `-50 dB` absolute thresholds for `ADI`/`AEI` and sums ACI over the full recording rather than normalizing per frequency band. Both agree on directional ecological ranking (biophony-dominated vs. low-frequency anthropophony/wind).

![Figure 4 — Ecoacoustic Biodiversity Indices (ACI, ADI, AEI, NDSI): AquaSonic vs. scikit-maad across 3 Real Terrestrial Soundscapes](../assets/validation_charts/fig4_ecoacoustic_indices_comparison.png)

---

## 4. Detectors, Remoras & Visual Flowchart Benchmark (Real Recordings)

| Module / Detector | Real Benchmark Recording | Output / Detections | Runtime |
| :--- | :--- | :--- | ---: |
| **BLED (70–300 Hz, 6 dB SNR)** | DCLDE 2013 Stellwagen Bank (`NOPP6_EST_...wav`, 900 s) | `28` upcall/baleen events | `124.73 ms` |
| **PAMGuard GPL (70–300 Hz, ν = 2)** | DCLDE 2013 Stellwagen Bank (900 s) | `72` tonal/transient whale events | `23.57 ms` |
| **Triton FinWhale 20 Hz Index** | DCLDE 2013 Stellwagen Bank LTSA | `0` calls (mean index `-9.53 dB`) | `0.05 ms` |
| **Triton Ship-Detector** | DCLDE 2013 Stellwagen Bank LTSA | `0` vessel passages | `0.24 ms` |
| **Triton Airgun-Detector** | DCLDE 2013 Stellwagen Bank | `19` impulsive airgun sequences | `37.24 ms` |
| **2D ZNCC XCorr (Blue B-Call & Fish)** | DCLDE 2013 Stellwagen Bank | `0` B-call / `0` Fish hits | `2.09 ms` |
| **Triton SPICE Click Detector** | DCLDE 2011 Bottlenose Dolphin (`Qx-Tt-SC03`, 192 kHz) | `330` echolocation clicks | `12.77 ms` |
| **PAMGuard Click Classifiers + CTI + CW** | DCLDE 2011 Bottlenose Dolphin (192 kHz) | NBHF: `330`, Beaked: `330`, Trains: `10`, Clusters: `330` | `12.99 ms` |
| **PAMGuard Whistle & Moan** | DCLDE 2011 Bottlenose Dolphin (192 kHz) | `0` whistle contours | `1.34 ms` |
| **PAMGuard Stereo TDOA Bearing** | DCLDE 2027 Cape Cod Bay Multi-Ch FLAC (`5` ch) | Bearing `180.0`° (peak corr `0.0`) | `0.90 ms` |
| **VAD Energy Segmenter** | Cornell BirdNET `soundscape.wav` (30 s, 48 kHz) | `9` vocal activity segments | `4.20 ms` |
| **Visual Flowchart DAG (`Odontocete Preset`)** | DCLDE 2011 Bottlenose Dolphin | `8` nodes executed → `137` clicks, `0` whistles | `26.95 ms` |

---

## 5. AI Studio End-to-End Real-Data Benchmark (6 Real Bioacoustic Classes)

Trained natively in Rust using shuffled mini-batch AdamW on **6 real bioacoustic classes** (`Bottlenose_Dolphin`, `MelonHeaded_Whale`, `Spinner_Dolphin`, `RightWhale_SBNMS`, `BirdNET_Soundscape`, `ColdForest_Daylight`) under strict **contiguous 70/30 temporal-block train/val splits** (`168` train / `72` validation windows, zero overlap):

| Model Architecture | Train Time | Val Accuracy | Macro-F1 | Macro ROC-AUC | `tract-onnx` Max Diff | Python `onnxruntime` Max Diff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Agile Few-Shot MLP (64-unit ReLU)** | `226.8 ms` | **`87.5%`** | `0.875` | `0.967` | `2.682e-07` | `1.565e-07` |
| **2D Spectrogram CNN (32×32 Mel)** | `1645.1 ms` | **`93.1%`** | `0.931` | `1.000` | `7.451e-07` | `5.960e-08` |

* **Strictly Held-Out Similarity Search:** Indexed strictly on the `168` training embeddings only (zero self-matching) and queried with all `72` held-out validation windows → **`100.0%` Top-1 accuracy**, **`100.0%` Top-5 accuracy**, mean Top-1 cosine similarity **`0.9897`**.
* **Unsupervised 2D PCA + K-Means++:** Projected all `168` real acoustic training embeddings cleanly.
* **PyTorch Cloud Recipe Export:** Generated `train_aquasonic_pytorch.py`, `dataset_manifest.json`, and `README.txt` for GPU scaling.

![Figure 5 — 6-Class Real Bioacoustic AI Studio Benchmark: Confusion Matrices, Macro-F1 / ROC-AUC, Held-Out Similarity (cos = 0.9897) & ONNX Parity](../assets/validation_charts/fig5_ai_benchmark_and_onnx_parity.png)

---

## 6. Native Rust vs. Python/SciPy Speed & Peak RAM Benchmark

Measured via isolated subprocesses (median of `5` runs after `1` warmup) with OS kernel Peak Working Set / RSS via `psutil` (`validation_data/rust_vs_python_benchmark.json`, Windows 11, 24-core AMD64, Python 3.14.8):

| Real-Data Workload | AquaSonic Rust | Python / SciPy | Speedup | Rust Peak RAM | Python Peak RAM | RAM Reduction |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **LTSA (DCLDE 2013, 900 s @ 2 kHz)** | `169.86 ms` | `967.11 ms` | **`5.69×`** | `33.11 MB` | `161.19 MB` | **`4.87×`** |
| **LTSA (DCLDE 2011, 192 kHz Odontocete)** | `53.79 ms` | `901.57 ms` | **`16.76×`** | `36.16 MB` | `167.90 MB` | **`4.64×`** |
| **Calibrated Metrics (DCLDE 2013, 900 s)** | `69.40 ms` | `1668.90 ms` | **`24.05×`** | `52.30 MB` | `224.02 MB` | **`4.28×`** |
| **Calibrated Metrics (DCLDE 2011, 192 kHz)** | `76.81 ms` | `1776.17 ms` | **`23.12×`** | `58.65 MB` | `279.53 MB` | **`4.77×`** |
| **BLED Detector (DCLDE 2013, 900 s)** | `36.51 ms` | `931.27 ms` | **`25.51×`** | `52.39 MB` | `202.27 MB` | **`3.86×`** |
| **BLED Detector (DCLDE 2011, 192 kHz)** | `147.79 ms` | `924.57 ms` | **`6.26×`** | `57.48 MB` | `214.02 MB` | **`3.72×`** |

> **Summary:** Across all 6 real-data marine workloads, AquaSonic's native Rust engine runs **`5.69×–25.51×` faster** while consuming **`3.72×–4.87×` less Peak RAM** than equivalent Python/SciPy implementations.

![Figure 6 — Native Rust vs. Python/SciPy Wall-Clock Speedup (5.69x–25.51x) & OS Peak RAM Reduction (3.72x–4.87x)](../assets/validation_charts/fig6_rust_speed_and_ram_benchmark.png)

---

## 7. Export Format Integrity Verification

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
| **Flowchart `.aqflow.json`** | Valid JSON schema round-trip | **PASS** (`8` nodes) |

---

## 8. Authoritative Scientific References & Open-Access Datasets

*(Full **56** categorized BibTeX entries are bundled in [`docs/REFERENCES.bib`](REFERENCES.bib) and verified across **66** passing workspace tests.)*

### Open-Access Datasets Used
1. **DCLDE Challenges & Datasets (2011, 2013, 2015, 2018, 2022, 2027)** — NOAA NCEI Passive Acoustic Data Archive (`gs://noaa-passive-bioacoustic`).
2. **NOAA SanctSound / MANTA** — Sanctuary Soundscape Monitoring Project & Hybrid Millidecade sound level metrics.
3. **WHOI Watkins Marine Mammal Sound Database** — Woods Hole Oceanographic Institution.
4. **Cornell BirdNET-Analyzer Example Soundscape** — K. Lisa Yang Center for Conservation Bioacoustics.
5. **`scikit-maad` Reference Soundscapes** — Ulloa et al. (2021).

### Standards & Peer-Reviewed Literature
* **ISO 18405:2017** — Underwater acoustics — Terminology.
* **ISO 1683:2015** — Acoustics — Preferred reference values for acoustical and vibratory levels.
* **IEC 61260-1:2014** — Electroacoustics — Octave-band and fractional-octave-band filters.
* **Martin, S. B., et al. (2021)** — Hybrid millidecade spectra: A practical format for exchange of long-term ambient sound data. *JASA Express Letters*, 1(1), 011203.
* **Wiggins, S. M., & Hildebrand, J. A. (2007)** — High-frequency Acoustic Recording Package (HARP) for broad-band, long-term marine mammal monitoring. *IEEE UT/SSC*.
* **Gillespie, D., et al. (2008)** — PAMGUARD: Semiautomated, open source software for real-time acoustic detection and localisation of cetaceans. *Proc. Inst. Acoustics*, 30(5).
* **Helble, T. A., et al. (2012)** — A generalized power-law detection algorithm for humpback whale vocalizations. *J. Acoust. Soc. Am.*, 131(4), 2682–2699.
* **Solsona-Berga, A., et al. (2020)** — DetEdit: A graphical user interface for annotating and editing events detected in long-term acoustic monitoring data. *PLOS Comput. Biol.*, 16(1).
* **Kahl, S., et al. (2021)** — BirdNET: A deep learning solution for avian diversity monitoring. *Ecological Informatics*, 61, 101236.
* **Pieretti, N., Farina, A., & Morri, D. (2011)** — A new methodology to infer the singing activity of an avian community: The Acoustic Complexity Index (ACI). *Ecological Indicators*, 11(3), 868–873.
* **Villanueva-Rivera, L. J., et al. (2011)** — A primer of acoustic analysis for landscape ecologists (ADI/AEI). *Landscape Ecology*, 26(9), 1233–1246.
* **Boelman, N. T., et al. (2007)** — Multi-trophic invasion resistance in Hawaii: Bioacoustics Index (BI). *Ecological Applications*, 17(8), 2137–2144.
* **Kasten, E. P., et al. (2012)** — The remote environmental assessment laboratory's acoustic library: NDSI. *Ecological Informatics*, 12, 50–67.
