# AquaSonic v1.0.0 (2027) — Complete Researcher & Colleague Tutorial Guide

**Author:** Anbu Saravanan ([ORCID: 0009-0009-1770-7700](https://orcid.org/0009-0009-1770-7700))  
**Version:** `v1.0.0` (2027) • **License:** MIT • **Zenodo DOI:** [10.5281/zenodo.25562296](https://doi.org/10.5281/zenodo.25562296)  
**Repository:** [https://github.com/Alphalite07/AquaSonic](https://github.com/Alphalite07/AquaSonic) • **Live Web App:** [https://alphalite07.github.io/AquaSonic/](https://alphalite07.github.io/AquaSonic/)

---

## Chapter 1: Welcome & 2-Minute Quick Start

**AquaSonic v1.0.0** is a standalone, native Rust bioacoustics and marine Passive Acoustic Monitoring (PAM) workstation that unifies the proven scientific workflows of **Scripps Triton**, **Cornell Raven Pro / BirdNET**, **PAMGuard**, and **Sonic Visualiser** into one fast, transparent application—with **zero MATLAB**, **zero MATLAB Runtime (MCR)**, **zero Python setup**, and **zero CUDA driver headaches**.

### Option A — Try Immediately in Your Browser (Zero Download)
1. Open **[https://alphalite07.github.io/AquaSonic/](https://alphalite07.github.io/AquaSonic/)** in Chrome, Edge, Firefox, or Safari.
2. AquaSonic automatically loads a real **NOAA DCLDE 2011 Bottlenose Dolphin (192 kHz)** recording right after first paint so you immediately see a live spectrogram, waveform, and Welch PSD.
3. Click **🎧 Load Demo** in the top bar to switch between **Bottlenose Dolphin (WAV)**, **Cape Cod Bay Stereo Whale (FLAC)**, and **Forest Bird Chorus (OGG)**—or drag & drop any local audio file straight onto the browser window.

### Option B — Standalone Desktop App (Windows, macOS Universal, Linux)
1. Download the pre-built release archive for your OS from [GitHub Releases](https://github.com/Alphalite07/AquaSonic/releases) (`AquaSonic-windows-x86_64.zip`, `AquaSonic-macos-universal.tar.gz`, or `AquaSonic-linux-x86_64.tar.gz`).
2. Unzip anywhere (even onto a USB drive) and double-click **`aquasonic-gui.exe`** (Windows) or **`AquaSonic.app`** (macOS).
3. Drag & drop **any** audio file (`WAV`, `RF64 > 4 GB`, `.x.wav`, `.x.flac`, `FLAC`, `MP3`, `OGG`, `M4A/AAC`, `AIFF`, `CAF`, `.ltsa`, `.ltsa64`, or `.tf` hydrophone calibration) into the window.

> **Tip — Zero Silent Errors:** Unlike legacy compiled MATLAB apps that freeze or close silently on Windows, AquaSonic displays every warning, byte offset, and calibration alert transparently in the docked **Diagnostics & Error Console** at the bottom of the window.

![Figure 1.1 — AquaSonic v1.0.0 Studio Pro running on real NOAA DCLDE 2027 Cape Cod Bay marine audio with live BLED detections, minimap scrubber, and Selection Table](../assets/screenshots/hero_studio_pro.png)

---

## Chapter 2: Guided Tour of the Interface

### 13 User-Selectable Workspace Interfaces
Use the **Interface** dropdown in the top toolbar to switch layouts in 1 click without closing your audio:

| Interface Preset | Best Suited For |
| :--- | :--- |
| **Studio Pro** | Everyday all-in-one browsing: Overview Minimap, Spectrogram, Waveform, Welch PSD, and docked Console / Selection Table |
| **Triton 4-Panel** | Linked Scripps Triton workflow: LTSA Overview + High-Res Spectrogram + Waveform Mipmap + Calibrated Welch PSD |
| **Raven Pro** | Large-file paged spectrogram + Selection Table + BLED & 2D ZNCC template matching |
| **PAMGuard** | Odontocete Click Classifier, Whistle & Moan contours, GPL whale detector & Stereo Bearing-Time (BT) display |
| **LabelVis Click QA** | Rapid click quality assurance: concatenated click spectra, mean MSP, waveform stack (MSN), and ICI histogram |
| **Soundscape / FinWhale** | Soundscape exceedance percentiles (L₅–L₉₅), Hybrid Millidecade Spectra (HMS), and 20 Hz Fin Whale Index |
| **Model Flowchart** | PAMGuard-style drag-and-drop visual DAG pipeline builder (`.aqflow.json`) with live per-node timing badges |
| **AI Studio** | BirdNET v2.4 ONNX scanning, Active Learning (`Y`/`N`), Agile Few-Shot MLP & 2D CNN training, Similarity Search & 2D PCA |
| **3D Surface** | Interactive GPU-accelerated Gouraud-shaded 3D Surface / Wireframe / Waterfall spectrogram |
| **Live Mic / Hydrophone** | Real-time scrolling spectrogram, VU meter, and direct WAV recording from any OS audio device or USB ADC |
| **File Inspector** | Magic-byte container sniff report, HARP / GUANO headers, clipping count, duty-cycle gap list, and calibration reliability |
| **Gold Standard & Proof** | Live 8/8 numerical self-verification, 20-benchmark metrology scorecard, dataset provenance, and 1-click PDF / Reproducibility Pack `.zip` / BibTeX export |
| **User Guide & Help** | Embedded offline searchable tutorial, keyboard shortcuts, calibration formulas, troubleshooting FAQ, and 56-entry BibTeX bibliography |

### Pro Studio Ergonomics, 4 Studio Themes & True Multi-Monitor Pop-Outs
- **Pro Studio Ergonomics:** Enable the **Harmonic Cursor (`1x–5x`)** to trace fundamental frequencies and harmonic overtone stacks directly on any spectrogram; **Right-Click** anywhere on the spectrogram canvas for instant zoom, selection, measurement, and export context menus; press **`?`** or **`F1`** at any time to open the **Keyboard Shortcuts** overlay; and monitor real-time DSP throughput via the **Live Rust Speedometer** in the top bar.
- **1-Click Journal Reproducibility Pack (`.zip`):** Package your active session parameters, detection tables (CSV/JSON/Raven TSV), live 8/8 verification certificate, and full `REFERENCES.bib` into one archival `.zip` archive ready for Zenodo, Dryad, or journal supplementary materials.
- **4 Studio Themes & RAM Manager:** Click **⚙ RAM / Theme** in the top bar to switch between **Obsidian Studio (Pro Dark)**, **Triton Deep Ocean**, **Raven Daylight (Light / Print)**, and **Ship Bridge Night-Watch (Dark-Adapted Red)**—and adjust your live RAM cache budget (**512 MB → 2 GB → 4 GB → 8 GB → 16 GB → Custom up to 32 GB**).
- **True Multi-Monitor Pop-Outs:** On Desktop, open **Pop Out Windows** to detach the Spectrogram, LTSA, 3D Surface, Model Flowchart, LabelVis Click QA, Bearing-Time, AI Studio, or Diagnostics Console into independent OS windows and drag them onto secondary monitors.

![Figure 2.1 — AquaSonic's 4 Studio Themes (Obsidian Studio, Triton Deep Ocean, Raven Daylight, Ship Bridge Night-Watch) rendered live on real DCLDE & terrestrial recordings](../assets/screenshots/themes_and_multiwindow.png)

---

## Chapter 3: Tutorial 1 — Marine PAM Workflow (Scripps Triton Parity)

1. **Open Marine Data & Calibration:** Drag a Scripps HARP `.x.wav` / `.x.flac` or NOAA DCLDE `.wav` recording into AquaSonic. Drag your hydrophone's `.tf` transfer function file (e.g. `646_110729_A_HARP.tf`) onto the window; AquaSonic immediately switches calibration to **Triton `.tf` (Water, 1 µPa)** and updates all PSD and SPL readouts.
2. **Switch to `Triton 4-Panel`:** Click anywhere on the top **LTSA** panel to jump the high-resolution Spectrogram, Waveform, and Welch PSD directly to that timestamp.
3. **Apply Live Zero-Phase Filtering:** In the left sidebar under **DSP Filter**, select **Bandpass Butterworth (SOS)** or **Bandpass FIR (`filtfilt`)**. AquaSonic automatically halo-pads each paged window so filtering works smoothly even inside multi-gigabyte recordings with zero phase distortion and zero edge artifacts.
4. **Run Marine Remoras:** Switch to **Soundscape / FinWhale** or click **Airgun-Detector**, **Ship-Detector**, or **FinWhale 20 Hz Index** in the sidebar.
5. **Inspect 3D Harmonics:** Switch to **3D Surface** to rotate, zoom, and inspect harmonic whale calls or dolphin whistles in Gouraud-shaded 3D with a calibrated `Time / Freq / dB` cage.
6. **Export Publication Products:** Open **Exports, Tethys XML, ImageSet & Decimate** to export **MANTA Hybrid Millidecade CSV**, **Tethys Detection XML (with automatic ITIS TSN species codes)**, **ImageSet PNG**, **Multi-Sheet Excel (`.xlsx`)**, **PDF 1.4 Report**, or **`.ltsa` v4 / `.ltsa64`**.

![Figure 3.1 — Linked Triton 4-Panel Workspace (LTSA + Spectrogram + Waveform + Welch PSD) on real NOAA DCLDE 2011 marine audio](../assets/screenshots/triton_4panel.png)

![Figure 3.2 — Gouraud-shaded 3D Surface Spectrogram revealing harmonic structure on real marine mammal vocalizations](../assets/screenshots/surface_3d.png)

---

## Chapter 4: Tutorial 2 — Odontocete Clicks, Whistles, Stereo Localization & Visual Flowchart (PAMGuard Parity)

1. **Detect & Classify Clicks:** Load a high-sample-rate odontocete recording (e.g. DCLDE 2011 `01_bottlenose_dolphin_dclde2011.wav` at 192 kHz). Run **SPICE + PAMGuard Click Classifier** (choose `Delphinid`, `NBHF Porpoise / Kogia`, `Beaked Whale FM Sweep`, or `Sperm Whale`). AquaSonic automatically runs **Click Train Identification (CTI)** and **Chinese Whispers** spectral clustering.
2. **Quality-Assure in `LabelVis Click QA`:** Switch to **LabelVis Click QA** to inspect the concatenated click spectrogram, mean power spectrum (`MSP`), normalized waveform stack (`MSN`), and Inter-Click Interval (ICI) histogram.
3. **Track Whistles & Stereo Bearings:** Load a multi-channel towed-array or autonomous array recording (e.g. DCLDE 2027 `02_cape_cod_whale_stereo_dclde2027.flac`) and switch to **PAMGuard** to run **Whistle & Moan**, **GPL Whale Detector**, and **Stereo TDOA Bearing** (`θ = arccos(c · Δt / d)`) on the Bearing-Time display.
4. **Build & Execute a Custom Visual Flowchart (`.aqflow.json`):** Switch to **Model Flowchart**, pick a preset (e.g. *Marine PAM All-in-One Chain*) or drag nodes onto the canvas, wire outputs to inputs, and click **▶ Run Flowchart**. Every node reports its live execution time in milliseconds and hit count in green badges, and all outputs flow into the Selection Table.

![Figure 4.1 — LabelVis Click QA displaying concatenated click spectra, mean MSP, waveform stack, and ICI distribution on real DCLDE 2011 Bottlenose Dolphin clicks](../assets/screenshots/labelvis_click_qa.png)

![Figure 4.2 — PAMGuard Modular Workspace with Stereo Bearing-Time Display on real DCLDE 2027 Cape Cod Bay multi-channel marine FLAC](../assets/screenshots/pamguard_bearing_time.png)

![Figure 4.3 — Interactive PAMGuard-Style Visual Model Flowchart DAG executed live on real audio with green per-node timing and hit badges](../assets/screenshots/flowchart_builder.png)

---

## Chapter 5: Tutorial 3 — Terrestrial Bioacoustics, BirdNET & Training Custom AI

1. **Open Lossy or Lossless Field Audio:** Load `03_forest_bird_chorus_maad.ogg` or any `.mp3`/`.wav`/`.flac` recording—even with spaces or Unicode symbols in the filename. Notice the Diagnostics Console immediately logs a **Lossy Calibration Integrity Warning** for `.ogg`/`.mp3` files so relative dB levels are never mistakenly published as absolute ISO 18405 SPL.
2. **Compute Ecoacoustic Indices:** Open the **Metrics & Cache** tab in the bottom dock to read live **ACI**, **ADI**, **AEI**, **BI**, and **NDSI** values for the active window.
3. **Run BirdNET v2.4 ONNX + Geo-Temporal Filtering:** In **AI Studio → Section 1**, load `BirdNET_GLOBAL_6K_V2.4_Model_FP32.onnx` + `labels.txt` (or any AquaSonic `model.json`), optionally enter Latitude, Longitude, and Week-of-Year for geo-temporal species filtering, and click **Scan Audio**.
4. **Active Learning (`Y` / `N`):** Click any detection row in the Selection Table and press **`Y`** (Confirm) or **`N`** (Reject) to triage hundreds of calls per minute.
5. **Train Your Own Custom AI Natively in Rust:**
   - **Agile Few-Shot MLP:** Trains a 64-unit ReLU classifier on AquaSonic's 128-D acoustic embeddings in **`226.8 ms`** on CPU (`87.5%` val accuracy, `F1 0.875`, `ROC-AUC 0.967` across 6 real bioacoustic classes) with strict contiguous temporal-block splitting (zero data leakage!).
   - **Custom 2D Spectrogram CNN:** Trains a full Conv2D Mel-spectrogram neural network from 10 Hz whales to 250 kHz bats/dolphins with shuffled mini-batch AdamW (`93.1%` val accuracy, `F1 0.931`, `ROC-AUC 1.000` in `1645.1 ms`).
   - Click **💾 Export Trained `.onnx` + `model.json`** (Desktop) to save a standards-compliant ONNX IR v7 model verified to **`1.565e-07` (MLP) / `5.960e-08` (CNN)** parity against Python `onnxruntime`, or click **🐍 Export PyTorch Cloud/HPC Recipe** to scale up on a GPU cluster.
   - Explore **Strictly Held-Out Similarity Search** (`100.0%` Top-1 accuracy, mean `cos = 0.9897`) and **Unsupervised 2D PCA + K-Means++** call clusters directly inside AI Studio.

![Figure 5.1 — AquaSonic AI Studio showing BirdNET/ONNX inference, native Agile Few-Shot MLP & 2D CNN training, evaluation metrics, and 2D PCA call clustering](../assets/screenshots/ai_studio.png)

---

## Chapter 6: Tutorial 4 — Live Monitoring & Ultrasonic / Infrasonic Listening

- **Listening Outside Human Hearing:** In the top transport bar, adjust the speed multiplier (`0.1x–10x`):
  - **Infrasonic Blue/Fin Whales (15–30 Hz):** Set speed to **`8.0x`–`10.0x`** to shift calls into the audible 150–300 Hz band.
  - **Ultrasonic Dolphins/Bats (30–120 kHz):** Set speed to **`0.1x`–`0.2x`** (10× time expansion) OR enable the **Heterodyne Mixer** and dial the local oscillator carrier frequency (e.g. `38,000 Hz`) to hear ultrasonic whistles in real time!
  - Works on both Desktop (`cpal`) and Browser (**Web Audio API**).
- **Live Mic / Hydrophone Monitoring (Desktop):** Switch to **Live Mic / Hydrophone**, click **🎙 Start Live Monitoring** for a real-time scrolling spectrogram + VU meter, and click **🔴 Start Recording WAV** to capture 16-bit PCM WAV files directly to disk.

---

## Chapter 7: Tutorial 5 — Headless Multi-Core CLI (`aquasonic`) for Lab Servers

Every core AquaSonic engine is also available as a zero-GUI, multi-core command-line executable (`aquasonic`) for HPC clusters, Linux servers, and automated deployment batch scripts:

```bash
# 1. Inspect any audio/LTSA file (magic-byte sniff, HARP/GUANO headers, health check)
aquasonic inspect recording.x.wav

# 2. Build multi-core BatchLTSA (.ltsa v4 Triton-compatible OR lossless .ltsa64)
aquasonic ltsa ./deployment_folder/ --output site_a.ltsa64 --tave 5.0 --nfft 1024 --tf hydrophone.tf

# 3. Compute ISO 18405 broadband metrics, decidecade bands & ecoacoustic indices -> JSON/Excel/PDF
aquasonic metrics recording.wav --tf hydrophone.tf --medium water --json metrics.json --xlsx report.xlsx --pdf report.pdf

# 4. Run automated detectors (bled | click | ship | vad) -> SQLite, Raven TSV, Audacity, CSV, Excel, PDF
aquasonic detect recording.wav --mode bled --low-hz 70 --high-hz 300 --snr-db 6.0 \
  --raven detections_raven.txt --db project.sqlite --xlsx summary.xlsx --pdf summary.pdf
```

---

## Chapter 8: Physics, Calibration & Diagnostics Reference

- **Two Explicit Calibration Modes:**
  1. **Triton Parity Mode:** Raw integer ADC counts + exact MATLAB interior `hanning(N)` (`w[k] = 0.5(1 − cos(2πk / (N + 1)))`) + linear/extrapolated `.tf` hydrophone sensitivity table (`dB re 1 µPa²/Hz`).
  2. **ISO 18405:2017 (Water, p₀ = 1 µPa) / ISO 1683:2015 (Air, p₀ = 20 µPa):** Full end-to-end sensor chain (`Sensitivity dB re V/µPa` + `Preamp Gain dB` + `ADC V_peak`).
- **Diagnostics & Crash Recovery:** Every error logs a timestamp, subsystem, file path, byte offset, and actionable hint. On Desktop, unexpected panics are written to `aquasonic_logs/crash-*.log` with a modal dialog and flagged on the next launch.
- **Troubleshooting FAQ:**
  - *My file has `.wav` extension but won't open as audio:* Check **File Inspector**—AquaSonic sniffs magic bytes and will tell you if it is actually a renamed `.ltsa`, `.flac`, or truncated header.
  - *Browser tab says file is too large:* WebAssembly tabs have a ~2 GB browser memory cap; use the native Desktop build for >2 GB `RF64`/`.x.wav` streaming and multi-monitor pop-outs.

---

## Chapter 9: Real-World Validation Summary & Complete References

All metrics below were measured reproducibly on real open-access NOAA DCLDE, SanctSound, BirdNET, and `scikit-maad` recordings via `scripts/fetch_validation_data.py` and `scripts/validate_physics_and_detectors.py` (full report in `docs/VALIDATION_AND_REFERENCES.md`):

| Verification Benchmark | Independent Reference | Measured Agreement / Result |
| :--- | :--- | :--- |
| **Welch PSD (Triton `hanning(1024)` + raw ADC)** | `scipy.signal.welch` + MATLAB `hanning(N)` | **`7.105e-15 dB`** max error |
| **Welch PSD + Real Scripps HARP `.tf`** | `scipy.signal.welch` + `numpy.interp` | **`1.421e-14 dB`** max error |
| **ISO 18405 `SPL_rms` / `Peak` / `Pk-Pk` / `SEL`** | Exact ISO 18405:2017 equations | **`5.059e-12 dB`** max error |
| **Zero-Phase FIR `filtfilt` & Butterworth `sosfiltfilt`** | `scipy.signal.filtfilt` / `sosfiltfilt` | **`3.439e-16`** / **`1.488e-16`** rel RMS diff |
| **Ecoacoustic Indices (`ADI`, `AEI`, `NDSI`)** | `scikit-maad` on real forest soundscapes | `ADI: 1.858 vs 1.858`, `AEI: 0.504 vs 0.504`, `NDSI: 0.999 vs 0.998` |
| **6-Class AI Studio & Exported `.onnx` Parity** | Python `onnxruntime` (CPUExecutionProvider) | MLP **`87.5%`** (`F1 0.875`, `AUC 0.967`, ONNX **`1.565e-07`**); CNN **`93.1%`** (`F1 0.931`, `AUC 1.000`, ONNX **`5.960e-08`**); Held-Out Sim **`100.0%`** (`cos = 0.9897`) |
| **Native Rust vs. Python/SciPy Speed & RAM** | Isolated subprocess median of 5 runs (`psutil`) | **`5.69×–25.51×` faster** & **`3.72×–4.87×` less Peak RAM** |
| **All 9 Export Format Groups** | `sqlite3`, `ElementTree`, `zipfile`, `PIL`, round-trip | **9/9 PASS** (SQLite, Raven TSV, Tethys XML, XLSX, PDF 1.4, PNG, LTSA v4/64, XWAV, `.aqflow.json`) |

### Datasets, Standards & Open-Source Credits
- **Open-Access Datasets:** DCLDE (2011, 2013, 2015, 2018, 2022, 2027) via NOAA NCEI Passive Acoustic Data Collection (2017, DOI `10.25921/PF0H-SQ72`, `gs://noaa-passive-bioacoustic`), NOAA SanctSound / MANTA, WHOI Watkins Marine Mammal Sound Database, Cornell BirdNET-Analyzer, `scikit-maad`.
- **Standards & Literature:** ISO 18405:2017; ISO 1683:2015; IEC 61260-1:2014; Martin et al. (2021) Hybrid Millidecades; Wiggins & Hildebrand (2007) Triton/HARP; Gillespie et al. (2008) PAMGuard; Helble et al. (2012) GPL; Solsona-Berga et al. (2020) DetEdit; Kahl et al. (2021) BirdNET; Pieretti et al. (2011) ACI; Villanueva-Rivera et al. (2011) ADI/AEI; Boelman et al. (2007) BI; Kasten et al. (2012) NDSI.
- **Open-Source Software & Crates:** `MarineBioAcousticsRC/Triton`, `PAMGuard`, Cornell `Raven` & `BirdNET-Analyzer`, `Sonic Visualiser`, `PyPAM`, `scikit-maad`, `egui`/`eframe`/`wgpu`/`glow`, `Symphonia`, `tract-onnx`, `realfft`, `rayon`, `cpal`, `rusqlite`, `rust_xlsxwriter`, `png`, `sysinfo`, `clap`, `Trunk`.

---

## Chapter 10: In-App Gold-Standard Validation Hub, Live Self-Verification (`aquasonic verify`), Embedded User Guide & Complete Bibliography

AquaSonic v1.0.0 embeds its entire metrology audit trail, live numerical self-verification engine, interactive user guide, and citation bibliography directly inside the application—so every researcher, peer reviewer, or field technician can verify physics parity and read the full documentation offline without ever leaving the workstation.

### 10.1 Gold-Standard Validation Hub (`Gold Standard & Proof`)
1. Open the **`Gold Standard & Proof`** interface directly from the top toolbar (available on both native Desktop and the live WebAssembly app at [https://alphalite07.github.io/AquaSonic/](https://alphalite07.github.io/AquaSonic/)).
2. Review the live **Executive Metrology Scorecard** summarizing AquaSonic's **20 real-data validation benchmarks** and **69 passing workspace tests** across its **10-crate** Rust workspace, independently verified against `SciPy`, Scripps Triton MATLAB equations, `scikit-maad`, and Python `onnxruntime` (e.g., `7.105e-15 dB` Welch PSD Triton parity, `1.421e-14 dB` real Scripps HARP `.tf` calibration parity, `5.059e-12 dB` ISO 18405 SPL/SEL parity, `1.565e-07` / `5.960e-08` ONNX Runtime parity, and `5.69×–25.51×` Rust speedup with `3.72×–4.87×` less Peak RAM).
3. Click **▶ Run Live Gold-Standard Self-Verification** to execute **8/8** deterministic DSP, calibration, zero-phase filter, TDOA bearing, click/DAG, and ONNX parity checks directly on your machine's CPU/WASM runtime in real time, displaying green **PASS** badges and exact measured residuals.
4. Click **Open Verification Dossier PDF** (`docs/AquaSonic_v1.0.0_Verification_Dossier.pdf`), **Open Complete Tutorial PDF** (`docs/AquaSonic_v1.0.0_Complete_Tutorial.pdf`), or **Open Engineering Chronicle PDF** (`docs/AquaSonic_v1.0.0_Engineering_Chronicle.pdf` / `docs/COMPLETE_ENGINEERING_CHRONICLE.md`) to launch the bundled publication-grade PDFs offline in one click.

![Figure 10.1 — AquaSonic In-App Gold-Standard Validation Hub displaying live self-verification residuals, cross-software audit scorecard, and one-click offline PDF access](../assets/screenshots/gold_standard_hub.png)

### 10.2 Headless CLI Self-Verification (`aquasonic verify`)
For laboratory servers, institutional IT validation, and continuous integration pipelines, run the built-in metrology self-test from any terminal:

```bash
# Execute all 8/8 built-in DSP, calibration, filter, TDOA, DAG, and ONNX invariants headlessly
aquasonic verify --pdf cert.pdf --json cert.json --bib refs.bib
```

`aquasonic verify` prints a structured pass/fail metrology report, exports an optional timestamped PDF 1.4 verification certificate, JSON summary, and 56-entry BibTeX file, and exits with code `0` only when every physics and numerical invariant passes within double-precision tolerance.

### 10.3 Embedded In-App User Guide & Complete Categorized Bibliography (`User Guide & Help`)
- Switch to the **`User Guide & Help`** interface inside AquaSonic to browse searchable chapters, keyboard shortcuts, calibration formulas, and troubleshooting tips offline—ideal for shipboard cruises or remote field stations without internet access.
- Copy ready-to-paste **BibTeX** citations for AquaSonic (`DOI: 10.5281/zenodo.25562296`), ISO 18405:2017, ISO 1683:2015, IEC 61260-1:2014, Martin et al. (2021), Wiggins & Hildebrand (2007), Gillespie et al. (2008), Helble et al. (2012), Kahl et al. (2021), and all ecoacoustic index references directly from the app or from the bundled `docs/REFERENCES.bib` file (**56** categorized BibTeX entries).

![Figure 10.2 — AquaSonic Embedded In-App User Guide & Complete Categorized Bibliography with one-click BibTeX copy and offline PDF launcher](../assets/screenshots/in_app_user_guide.png)
