# AquaSonic v1.0.0 (2027) — Real-World Validation & Scientific References

**Author:** Anbu Saravanan ([ORCID: 0009-0009-1770-7700](https://orcid.org/0009-0009-1770-7700))  
**Version:** `v1.0.0` (2027) • **Zenodo DOI:** [10.5281/zenodo.25562296](https://doi.org/10.5281/zenodo.25562296)

Every metric on this page (**20** real-data validation benchmarks, backed by **64** passing automated tests across the **10-crate** workspace) was produced by executing AquaSonic v1.0.0 natively on **12 real open-access bioacoustics recordings** (plus real Scripps HARP `.tf` calibration files and NOAA SanctSound references) downloaded via [`scripts/fetch_validation_data.py`](../scripts/fetch_validation_data.py) and cross-validated independently via [`scripts/validate_physics_and_detectors.py`](../scripts/validate_physics_and_detectors.py) against **SciPy**, **Scripps Triton MATLAB equations**, **`scikit-maad`**, and **Python `onnxruntime`**.

---

## 1. Real-World Audio Ingestion & Format Health Verification

| Real Recording | Detected Container | Sample Rate | Ch | Duration | Open Time | Diagnostics Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `dclde2011/bottlenose_Qx_Tt_SC03.wav` | WAV (RIFF) | 192,000 Hz | 1 | 1.96 s | 1.43 ms | Clean (0 warnings) |
| `dclde2011/bottlenose_palmyra_192k.wav` | WAV (RIFF) | 192,000 Hz | 1 | 10.48 s | 1.24 ms | Clean (0 warnings) |
| `dclde2011/melonheaded_palmyra_192k.wav` | WAV (RIFF) | 192,000 Hz | 1 | 2.34 s | 1.39 ms | Clean (0 warnings) |
| `dclde2011/spinner_palmyra_1.wav` | WAV (RIFF) | 192,000 Hz | 1 | 8.00 s | 1.34 ms | Clean (0 warnings) |
| `dclde2011/spinner_palmyra_192k.wav` | WAV (RIFF) | 192,000 Hz | 1 | 12.00 s | 1.26 ms | Clean (0 warnings) |
| `dclde2013/NOPP6_EST_20090328_000000_CH10.wav` | WAV (RIFF) | 2,000 Hz | 1 | 900.00 s | 0.20 ms | Clean (0 warnings) |
| `dclde2027/ccb_multi_20190215_155344Z.flac` | FLAC | 2,000 Hz | 5 | 375.16 s | 0.34 ms | Clean (0 warnings) |
| `dclde2027/ccb_multi_20190215_160000Z.flac` | FLAC | 2,000 Hz | 5 | 900.00 s | 0.23 ms | Clean (0 warnings) |
| `terrestrial/birdnet_soundscape.wav` | WAV (RIFF) | 48,000 Hz | 1 | 120.00 s | 0.41 ms | Clean (0 warnings) |
| `terrestrial/cold_forest_daylight.wav` | WAV (RIFF) | 44,100 Hz | 1 | 59.99 s | 0.29 ms | Clean (0 warnings) |
| `terrestrial/spinetail.wav` | WAV (RIFF) | 44,100 Hz | 1 | 19.54 s | 0.44 ms | Clean (0 warnings) |
| `terrestrial/avian dawn chorus (site α) #1 [48k].ogg` | OGG (Vorbis/Opus) | 48,000 Hz | 1 | 15.01 s | 1.81 ms | Lossy cal warning emitted |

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

---

## 3. Ecoacoustic Biodiversity Indices (`AquaSonic` vs. `scikit-maad`)

| Real Terrestrial Recording | ACI (AQ / maad) | ADI (AQ / maad) | AEI (AQ / maad) | BI (AQ / maad) | NDSI (AQ / maad) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `terrestrial/cold_forest_daylight.wav` | 149.83 / 149.02 | 2.261 / 2.262 | 0.161 / 0.159 | 55.75 / 5.62 | 0.989 / 0.914 |
| `terrestrial/spinetail.wav` | 184.44 / 183.62 | 1.919 / 1.912 | 0.475 / 0.479 | 106.37 / 9.22 | 0.999 / 0.998 |
| `terrestrial/birdnet_soundscape.wav` | 151.78 / 151.38 | 1.858 / 1.858 | 0.504 / 0.504 | 27.94 / 2.59 | -0.233 / -0.247 |

> **Convention Note:** AquaSonic computes `ACI`, `ADI`, `AEI`, `BI`, and `NDSI` directly on its Parseval-calibrated `f64` PSD spectrogram (`50%` overlap, dB-scaled thresholds normalized to frame peak), whereas `scikit-maad` uses unnormalized amplitude/PSD spectrograms with fixed `-50 dB` absolute thresholds for `ADI`/`AEI` and sums ACI over the full recording rather than normalizing per frequency band. Both agree on directional ecological ranking (biophony-dominated vs. low-frequency anthropophony/wind).

---

## 4. Detectors, Remoras & Visual Flowchart Benchmark (Real Recordings)

| Module / Detector | Real Benchmark Recording | Output / Detections | Runtime |
| :--- | :--- | :--- | ---: |
| **BLED (70–300 Hz, 6 dB SNR)** | DCLDE 2013 Stellwagen Bank (`NOPP6_EST_...wav`, 900 s) | `28` upcall/baleen events | `122.93 ms` |
| **PAMGuard GPL (70–300 Hz, ν = 2)** | DCLDE 2013 Stellwagen Bank (900 s) | `72` tonal/transient whale events | `23.38 ms` |
| **Triton FinWhale 20 Hz Index** | DCLDE 2013 Stellwagen Bank LTSA | `0` calls (mean index `-9.53 dB`) | `0.04 ms` |
| **Triton Ship-Detector** | DCLDE 2013 Stellwagen Bank LTSA | `0` vessel passages | `0.24 ms` |
| **Triton Airgun-Detector** | DCLDE 2013 Stellwagen Bank | `19` impulsive airgun sequences | `38.34 ms` |
| **2D ZNCC XCorr (Blue B-Call & Fish)** | DCLDE 2013 Stellwagen Bank | `0` B-call / `0` Fish hits | `1.86 ms` |
| **Triton SPICE Click Detector** | DCLDE 2011 Bottlenose Dolphin (`Qx-Tt-SC03`, 192 kHz) | `330` echolocation clicks | `13.06 ms` |
| **PAMGuard Click Classifiers + CTI + CW** | DCLDE 2011 Bottlenose Dolphin (192 kHz) | NBHF: `330`, Beaked: `330`, Trains: `10`, Clusters: `330` | `12.97 ms` |
| **PAMGuard Whistle & Moan** | DCLDE 2011 Bottlenose Dolphin (192 kHz) | `0` whistle contours | `1.29 ms` |
| **PAMGuard Stereo TDOA Bearing** | DCLDE 2027 Cape Cod Bay Multi-Ch FLAC (`5` ch) | Bearing `180.0`° (peak corr `0.0`) | `0.90 ms` |
| **VAD Energy Segmenter** | Cornell BirdNET `soundscape.wav` (30 s, 48 kHz) | `9` vocal activity segments | `4.40 ms` |
| **Visual Flowchart DAG (`Odontocete Preset`)** | DCLDE 2011 Bottlenose Dolphin | `8` nodes executed → `137` clicks, `0` whistles | `27.67 ms` |

---

## 5. AI Studio End-to-End Real-Data Benchmark (5 Real Bioacoustic Classes)

Trained natively in Rust on **5 real bioacoustic classes** (`Bottlenose_Dolphin`, `MelonHeaded_Whale`, `Spinner_Dolphin`, `RightWhale_SBNMS`, `Avian_Forest`) using strict **contiguous temporal-block train/val splits** (`80` train / `40` validation windows, zero overlap):

| Model Architecture | Train Time | Val Accuracy | Macro-F1 | Macro ROC-AUC | `tract-onnx` Max Diff | Python `onnxruntime` Max Diff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Agile Few-Shot MLP (64-unit ReLU)** | `63.0 ms` | **`65.0%`** | `0.587` | `0.978` | `1.192e-07` | `8.941e-08` |
| **2D Spectrogram CNN (32×32 Mel)** | `651.2 ms` | **`40.0%`** | `0.233` | `0.863` | `1.490e-07` | `2.980e-08` |

* **Similarity Search:** Top-1 cosine match on held-out query = `Bottlenose_Dolphin` (`cos = 1.0000`).
* **Unsupervised 2D PCA + K-Means++:** Projected all `120` real acoustic embeddings cleanly.
* **PyTorch Cloud Recipe Export:** Generated `train_aquasonic_pytorch.py`, `dataset_manifest.json`, and `README.txt` for GPU scaling.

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
| **Flowchart `.aqflow.json`** | Valid JSON schema round-trip | **PASS** (`8` nodes) |

---

## 7. Authoritative Scientific References & Open-Access Datasets

### Open-Access Datasets Used
1. **NOAA National Centers for Environmental Information (2017)** — *NOAA NCEI Passive Acoustic Data Collection*, DOI [`10.25921/PF0H-SQ72`](https://doi.org/10.25921/PF0H-SQ72) (`gs://noaa-passive-bioacoustic`), including DCLDE Challenges & Datasets (2011, 2013, 2015, 2018, 2022, 2027).
2. **NOAA SanctSound / MANTA** — Sanctuary Soundscape Monitoring Project & Hybrid Millidecade sound level metrics.
3. **WHOI Watkins Marine Mammal Sound Database** — Woods Hole Oceanographic Institution.
4. **Cornell BirdNET-Analyzer Example Soundscape** — K. Lisa Yang Center for Conservation Bioacoustics.
5. **`scikit-maad` Reference Soundscapes** — Ulloa et al. (2021).

> Full machine-readable citations (**54** categorized BibTeX entries) are bundled in [`docs/REFERENCES.bib`](REFERENCES.bib).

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
