# Soniclet v1.0.0 (2027) — Complete Researcher Tutorial Guide

**Author:** Anbu Saravanan ([ORCID: 0009-0009-1770-7700](https://orcid.org/0009-0009-1770-7700))  
**Version:** `v1.0.0` (2027) • **License:** MIT • **Zenodo DOI:** [10.5281/zenodo.25562296](https://doi.org/10.5281/zenodo.25562296)  
**Repository:** [https://github.com/Alphalite07/Soniclet](https://github.com/Alphalite07/Soniclet) • **Live Web App:** [https://alphalite07.github.io/Soniclet/](https://alphalite07.github.io/Soniclet/)

---

## Chapter 1: Welcome & 2-Minute Quick Start

**Soniclet v1.0.0** is a standalone, cross-platform bioacoustics and marine Passive Acoustic Monitoring (PAM) workstation powered by an **11-crate native Rust** DSP/AI engine and a **Tauri v2 + React 19 + WebGL2 + React Flow** studio interface. It unifies the proven scientific workflows of **Scripps Triton**, **Cornell Raven Pro / BirdNET**, **PAMGuard / ROCCA**, and **Sonic Visualiser** into one fast, transparent workstation—with **zero MATLAB**, **zero MATLAB Runtime (MCR)**, **zero Python setup**, and **zero CUDA driver headaches**.

### Option A — Try Immediately in Your Browser (Zero Download)
1. Open **[https://alphalite07.github.io/Soniclet/](https://alphalite07.github.io/Soniclet/)** in Chrome, Edge, Firefox, or Safari.
2. From the **Welcome Studio**, click any bundled real bioacoustic clip—**Bottlenose Dolphin (DCLDE 2011 WAV)**, **Cape Cod Baleen Whale Stereo Array (DCLDE 2027 FLAC)**, or **Temperate Forest Bird Dawn Chorus (`scikit-maad` OGG)**—or drag & drop any local audio file straight onto the browser window.

![Figure 1.1 — Soniclet v1.0.0 Welcome Studio with 1-click real DCLDE / scikit-maad demo clips and drag-and-drop ingestion](../assets/screenshots/welcome_studio.png)

### Option B — Standalone Desktop App (Windows, macOS Universal, Linux)
1. Download the pre-built release archive for your OS from [GitHub Releases](https://github.com/Alphalite07/Soniclet/releases) (`Soniclet-windows-x86_64.zip`, `Soniclet-macos-universal.tar.gz`, or `Soniclet-linux-x86_64.tar.gz`).
2. Unzip anywhere (even onto a USB drive) and double-click **`Soniclet.exe`** (Windows) or **`Soniclet.app`** (macOS).
3. Drag & drop **any** audio file (`WAV`, `RF64 > 4 GB`, `.x.wav`, `.x.flac`, **SoundTrap `.sud`**, **Scripps HARP `.hrp`**, `FLAC`, `MP3`, `OGG`, `M4A/AAC`, `AIFF`, `CAF`, `.ltsa`, `.ltsa64`, or `.tf` hydrophone calibration) into the window.

> **Zero Silent Errors:** Unlike legacy compiled MATLAB apps that freeze or close silently on Windows, Soniclet displays every warning, byte offset, and lossy-codec calibration alert transparently in the bottom **Diagnostics Drawer**.

![Figure 1.2 — Soniclet v1.0.0 Studio Pro running on real NOAA DCLDE 2027 Cape Cod Bay marine audio with WebGL2 R32F spectrogram, live detections, minimap scrubber, and Inspector](../assets/screenshots/hero_studio_pro.png)

---

## Chapter 2: Guided Tour of the Studio Interface

### 9 Primary Views + 11 Workspace Submodes
Use the left navigation rail to switch views instantaneously without closing your active recording, or click the close (`×`) button on the top file tab to cleanly unload audio and free caches:

| View / Submode | Best Suited For |
| :--- | :--- |
| **Workspace — `Spectrogram` (Studio Pro)** | Everyday all-in-one browsing: WebGL2 `R32F` Spectrogram, Overview Minimap scrub, Zoom/Pan/Fit bar, Waveform, draggable Min/Max dB Colorbar, and collapsible Context Inspector |
| **Workspace — `LTSA` & `Multi-Line`** | Multi-day Long-Term Spectral Average browsing and Raven-style multi-row wraparound spectrograms |
| **Workspace — `Mel`, `Wavelet` & `Cepstrogram`** | Mel-frequency spectrograms, Continuous Morlet Wavelet scalograms, and real Cepstrograms for transient impulse and Sperm Whale IPI inspection |
| **Workspace — `3D Surface`** | Interactive GPU-accelerated 3D Surface / Wireframe / Waterfall spectrogram with Reset Camera and live Min/Max dB + Colormap sync |
| **Workspace — `Waveform`, `Welch PSD`, `Triton 4-Panel` & `Raven Pro`** | Linked Scripps Triton 4-panel (`LTSA ↔ Spec ↔ Waveform ↔ Mean/Median Welch PSD`) and Raven Pro selection-centric layout |
| **Flowchart** | Interactive **React Flow** visual DAG pipeline builder (`.sletflow.json`) with **23 node kinds**, full Add/Edit/Delete Node & Edge, Duplicate, Bypass, Auto-Layout, Fit View, Undo/Redo, and live per-node Rust timing/item badges |
| **Click & DetEdit QA** | Rapid odontocete click QA (`MSN` waveform stack, `MSP` mean spectrum, ICI histogram, bulk Confirm/Reject/Delete/Relabel/Undo, click playback) + **Sperm Whale Cepstral IPI** body-length estimation + GCC-PHAT Bearing-Time |
| **Soundscape & Diel** | ISO 18405 broadband metrics, empirical exceedance percentiles (L₅–L₉₅), MANTA Hybrid Millidecade Spectra (HMS) + CSV export, **Unbiased Median-Welch (+1.59 dB)** toggle, real **ACI / ADI / BI / NDSI**, **Reef Snap-Rate & Diel Ecology** (Lillis et al. 2017 / Everest et al. 1948) + CSV export, and **24h Diel Activity** |
| **AI Studio** | **ROCCA** 50-feature Random Forest whistle classification, BirdNET v2.4 ONNX + Geo-Filter & PAMGuard DL framework selector, native Rust Agile MLP / 2D CNN training, interactive 2D PCA Cluster Plot (click dot → jump to time), Cosine Similarity Search, and PyTorch recipe export |
| **Live Capture** | Real-time scrolling spectrogram, VU meter, Start/Stop Recording, Save WAV, Discard, and 1-click **Open Recording in Workspace** |
| **Batch Queue** | Multi-file / folder-level queue with Add Files/Folder, per-row Remove, Clear Queue, Cancel, and **9 operations** (`BatchLTSA`, `TriHyb HMS`, `Flowchart`, `Decimate`, `Batch Clips`, etc.) |
| **Proof & References** | Live **10/10** numerical self-verification, 20-benchmark metrology scorecard, dataset provenance, **69** CrossRef/DataCite-verified BibTeX references, PDF/JSON Verification Certificate, and 1-click `.zip` Reproducibility Pack |
| **Tutorial** | Embedded offline 10-chapter searchable guide + native embedded PDF viewer & external launcher for `Tutorial.pdf`, `Verification_Dossier.pdf`, and `Engineering_Chronicle.pdf` (Desktop & WebAssembly) |

### Pro Studio Ergonomics, 13 Keyboard Shortcuts (`?`), `Ctrl+K`, `A/B` Bypass & Saved Workspaces
- **13 Focus-Safe Keyboard Shortcuts (`?` Modal):** Press **`?`** anywhere (outside text inputs) to inspect all 13 live shortcuts: `Space` (Play/Pause), `B` (`A/B` Filter/Denoise/Shrimp-Veto Bypass), `Ctrl+K` (Command Palette), `Ctrl+B` (Inspector Drawer), `Ctrl+O` (Open File), `Ctrl+Z` / `Ctrl+Shift+Z` (Undo/Redo Selection Table or Flowchart), `Delete`/`Backspace` (Delete selected Annotation, Flowchart Node, or Wire), `Y` / `N` (Confirm/Reject), `←`/`→` (Pan), `Esc` (Cancel drag / Close modal), and Mouse Wheel / Right-Click Context Menu (`300-DPI PNG/SVG` export).
- **Instant `A/B` Bypass & Mean vs. Unbiased Median-Welch (`+1.59 dB`):** Toggle **`A/B` Bypass** (`B`) to compare raw unfiltered audio vs. your active zero-phase bandpass filter, **Spectral Gating / Wiener Denoise**, and **2–200 kHz Snapping-Shrimp Cavitation Veto** visually and audibly. Switch Welch PSD averaging between standard ISO Mean and **Unbiased Median-Welch (`+1.5917 dB`)** to eliminate impulsive snapping-shrimp floor bias.
- **Selection Table Inline CRUD & Calibration:** Drag on the spectrogram with live `Δt | Δf` HUD, inline-edit Label/Time/Freq/Notes, filter by text or review status, sort columns, click to jump, play single selections, import Raven/Audacity/CSV, and export across **7 formats** (Raven TSV, Audacity, CSV, JSON, Tethys XML, SQLite SQL, WAV Clip) with full Undo/Redo. Load/unload Triton `.tf` transfer functions, switch ISO 18405 water/air references, use the inline unit converter, and save/restore full sessions via **`.soniclet.json`**.
- **4 Studio Themes & RAM Manager:** Switch between **Obsidian Studio**, **Triton Deep Ocean**, **Raven Daylight** (full high-contrast light mode), and **Ship Bridge Night-Watch** — and tune your RAM cache budget (`512 MB → 32 GB` on Desktop).

![Figure 2.1 — Soniclet's 4 Studio Themes (Obsidian Studio, Triton Deep Ocean, Raven Daylight, Ship Bridge Night-Watch) rendered live on real DCLDE & terrestrial recordings](../assets/screenshots/themes_and_multiwindow.png)

![Figure 2.2 — Raven Daylight Light Theme with the 13-shortcut Keyboard Reference modal (?) active on real DCLDE odontocete audio](../assets/screenshots/daylight_and_shortcuts.png)

---

## Chapter 3: Tutorial 1 — Arabian Sea & Indian Ocean Marine PAM Workflow

1. **Select a Regional Species Preset:** Open the **Species Presets** selector in the Context Inspector and choose from the **Arabian Sea & Indian Ocean Pack**:
   - *Indian Ocean Humpback Dolphin (`Sousa plumbea`)* (`1.5–18 kHz`, `NFFT 1024`, auto-enables **Snapping-Shrimp Veto** + **Whistle & Moan** + **ROCCA RF**)
   - *Indo-Pacific Bottlenose Dolphin (`Tursiops aduncus`)* (`3–22 kHz`, `NFFT 1024`, **ROCCA RF**)
   - *Indo-Pacific Finless Porpoise (`Neophocaena phocaenoides`)* (`120–145 kHz` NBHF clicks, `SPICE` + `NBHF Classifier`)
   - *Arabian Sea Humpback Whale (`Megaptera novaeangliae`, Endangered)* (`80–4,000 Hz`, `NFFT 2048`, `GPL` + `BLED`)
   - *Sri Lankan Pygmy Blue Whale*, *Sperm Whale (`Physeter macrocephalus`)*, and *Coastal Fish Chorus*.
2. **Open Marine Data & `.tf` Calibration:** Drag a Scripps HARP `.x.wav`/`.hrp`, Ocean Instruments **SoundTrap `.sud`**, or NOAA DCLDE `.wav`/`.flac` recording plus your `.tf` calibration file into Soniclet.
3. **Enable 2–200 kHz Snapping-Shrimp Cavitation Veto, Coastal Reef Health Advisor & Wiener Denoise:** In shallow tropical coastal waters (<30 m), broadband *Alpheus*/*Synalpheus* cavitation bubble collapses (`2–200 kHz`, Au & Banks 1998; Versluis et al. 2000) elevate broadband PSD floors by `2.29–9.89 dB` and trigger false alarms. Soniclet automatically computes **2–20 kHz Excess Kurtosis (κ)** and **Reef Snap Rate (snaps/min)** in the **Coastal Reef Health Advisor** card. Toggle **Shrimp Veto** to blank broadband impulses using the `2–10 kHz` LF cavitation anchor + precursor-doublet gate, switch Welch PSD to **Unbiased Median-Welch (`+1.5917 dB`)**, and toggle **`A/B` Bypass (`B`)** to verify that narrowband dolphin contours remain intact.
4. **Switch to `Triton 4-Panel` & `3D Surface`:** Click anywhere on the LTSA overview to jump the high-resolution Spectrogram, Waveform, and Welch PSD to that timestamp, or switch to **3D Surface** to inspect harmonic structure in 3D.

![Figure 3.1 — Linked Triton 4-Panel Workspace (LTSA + Spectrogram + Waveform + Welch PSD) on real NOAA DCLDE marine audio](../assets/screenshots/triton_4panel.png)

![Figure 3.2 — Interactive 3D Surface Spectrogram revealing harmonic structure on real marine mammal vocalizations](../assets/screenshots/surface_3d.png)

---

## Chapter 4: Tutorial 2 — 19 Detectors, Odontocete Clicks, Reef Ecology & 23-Node React Flow DAG

1. **19 Integrated Detectors, Unified 2-Tier Pro Config Drawer & `TPWS1.mat` Export:** Choose from **19 detectors** directly in the Workspace toolbar (`BLED Energy`, `SPICE Clicks`, `PAMGuard Click Delphinid`, `Beaked Whale Sweep`, `NBHF Porpoise`, `Whistle & Moan`, `ROCCA 50-Feature`, `PAMGuard GPL`, `Triton Airgun`, `Fin Whale 20Hz`, `Ship Passage`, `Fish Chorus`, `Sperm Whale IPI`, `Right Whale Upcall`, `Spectrogram XCorr`, `Stereo TDOA Bearing`, `2D Beamformer`, `Reef Snap Ecology`, `VAD Segmenter`). Click **Configure** to open the **Unified 2-Tier Triton-Style Pro Config Drawer** with **`Commonly-Modified Parameters`** and collapsible **`Modify with Caution (Advanced)`** cards, **`Save/Load Params (.json)`**, Guided CSV time-window ingestion, and 1-click pure-Rust MATLAB Level-5 **`Export TPWS1.mat`** (`MTT`, `MPP`, `MSN`, `MSP`, `f` — opens directly in MATLAB `load('TPWS1.mat')` & `DetEdit`). Load a high-sample-rate odontocete recording (e.g., DCLDE 2011 `01_bottlenose_dolphin_dclde2011.wav`) and switch to **Click & DetEdit QA** to inspect the concatenated click spectrogram, mean power spectrum (`MSP`), normalized waveform stack (`MSN`), Inter-Click Interval (ICI) histogram, bulk QA actions, and **Sperm Whale Cepstral IPI** (Gordon 1991 / Growcott et al. 2011).
2. **Soundscape, Reef Snap-Rate Ecology & 24h Diel Activity:** Load a multi-channel recording (e.g., DCLDE 2027 `02_cape_cod_whale_stereo_dclde2027.flac`) and open **Soundscape & Diel** to inspect empirical exceedance percentiles (`L05–L95`), MANTA Hybrid Millidecade Spectra (HMS + CSV export), **Unbiased Median-Welch (`+1.59 dB`)**, real **ACI / ADI / BI / NDSI**, **Reef Snap-Rate & Diel Ecology** (Lillis et al. 2017 / Everest et al. 1948 + CSV export), and **24h Diel Activity**.
3. **Build & Execute a 23-Node React Flow Visual Flowchart:** Open **Flowchart**, load a canonical Rust preset (e.g., *Arabian Sea Coastal PAM + Shrimp Veto* or *Marine PAM All-in-One*), add any of the **23 node kinds**, edit typed node parameters in the right Inspector, duplicate or bypass nodes, delete nodes or wires via toolbar/Inspector/`Delete` key, auto-layout or fit view, undo/redo, save/load `.sletflow.json`, and click **Run Pipeline**. Every node reports real Rust execution time (`ms`) and produced item count.

![Figure 4.1 — Click & DetEdit QA displaying concatenated click spectra, mean MSP, waveform stack, ICI distribution, and Sperm Whale IPI](../assets/screenshots/labelvis_click_qa.png)

![Figure 4.2 — Soundscape Ecology, Empirical Percentiles (L05–L95), MANTA HMS, Real ACI/ADI/BI/NDSI & Reef Snap-Rate Card on real DCLDE 2027 Cape Cod Bay marine FLAC](../assets/screenshots/soundscape_diel.png)

![Figure 4.3 — Interactive React Flow Visual Model Flowchart DAG executed live on real audio with per-node timing and hit badges](../assets/screenshots/flowchart_builder.png)

---

## Chapter 5: Tutorial 3 — ROCCA Whistle Classification, BirdNET & Custom AI Training

1. **ROCCA 50-Feature Random Forest:** In **AI Studio**, run the PAMGuard-compatible **ROCCA** extractor on tracked whistle contours to compute all 50 Oswald et al. (2007) contour features and classify sympatric coastal delphinids (e.g., *Sousa plumbea* vs. *Tursiops aduncus*) at both individual whistle and encounter level.
2. **BirdNET v2.4 ONNX + Geo-Temporal Filtering:** Load `BirdNET_GLOBAL_6K_V2.4_Model_FP32.onnx` + `labels.txt`, enter Latitude, Longitude, and Week-of-Year, and scan terrestrial recordings (`03_forest_bird_chorus_maad.ogg`).
3. **Train Custom Native Rust AI Models (Zero Python/CUDA):**
   - **Agile Few-Shot MLP:** Trains a 64-unit ReLU classifier on 128-D embeddings in **`226.8 ms`** on CPU (`87.5%` val accuracy, `F1 0.875`, `ROC-AUC 0.967` across 6 real classes) under strict contiguous temporal-block splits.
   - **Custom 2D Spectrogram CNN:** Trains a Conv2D Mel-spectrogram network across *any* frequency band (`10 Hz` whales to `250 kHz` porpoises/bats) in `1645.1 ms` (`93.1%` val accuracy, `F1 0.931`, `ROC-AUC 1.000`).
   - **ONNX IR v7 Export & PyTorch Cloud Recipe:** Export `.onnx` verified to **`5.960e-08`** parity against Python `onnxruntime`, or export a 1-click PyTorch GPU recipe (`train_soniclet_pytorch.py`) for >10,000-clip deployments.

![Figure 5.1 — Soniclet AI Studio showing ROCCA, BirdNET/ONNX inference, native Agile Few-Shot MLP & 2D CNN training, and 2D PCA call clustering](../assets/screenshots/ai_studio.png)

---

## Chapter 6: Tutorial 4 — Live Monitoring & Headless Multi-Core CLI (`soniclet-cli`)

- **Continuous Multi-Hour Streaming Playback, Time-Expansion, Heterodyne & Live Capture:** Play multi-hour recordings continuously to EOF with zero mid-file cutoffs and flat `1.0 MiB` audio RAM (`cpal` disk-streaming ring buffer on Desktop + rolling `8 s` Web Audio chunk scheduler in the Browser, with locked constant gain and `±0.15 s` overlap-halo filter trimming). Adjust playback speed (`0.05x–20x`) for infrasonic baleen whales or ultrasonic dolphins/bats, toggle the **Heterodyne Mixer**, or open **Live Capture** to monitor a live scrolling spectrogram, record to WAV, save/discard, or click **Open Recording in Workspace**.
- **Headless Multi-Core CLI (`soniclet-cli`):** Run the exact same Rust engine on Linux servers, Windows terminals, and HPC clusters (separated from the `Soniclet` GUI binary to prevent case-insensitive filesystem collisions):

```bash
# 1. Inspect any audio/LTSA/SUD/HRP file (magic-byte sniff, HARP/GUANO headers, health check)
soniclet-cli inspect recording.x.wav

# 2. Build multi-core BatchLTSA (.ltsa v4 Triton-compatible OR lossless .ltsa64)
soniclet-cli ltsa ./deployment_folder/ --output site_a.ltsa64 --tave 5.0 --nfft 1024 --tf hydrophone.tf

# 3. Compute ISO 18405 broadband metrics, decidecade bands & ecoacoustic indices -> JSON/Excel/PDF
soniclet-cli metrics recording.wav --tf hydrophone.tf --medium water --json metrics.json --xlsx report.xlsx --pdf report.pdf

# 4. Run automated detectors (bled | click | ship | vad) -> SQLite, Raven TSV, Audacity, CSV, Excel, PDF
soniclet-cli detect recording.wav --mode bled --low-hz 70 --high-hz 300 --snr-db 6.0 \
  --raven detections_raven.txt --db project.sqlite --xlsx summary.xlsx --pdf summary.pdf

# 5. Run exact Triton-parity SPICE-Detector batch -> native MATLAB Level-5 TPWS1.mat + Raven TSV
soniclet-cli spice-batch recording.wav --tf hydrophone.tf --dbpp 118 --rm-loners --rm-echos \
  --save-tpws TPWS1.mat --raven spice_clicks.txt

# 6. Execute all 10/10 live metrology self-verification checks and emit a PDF 1.4 certificate
soniclet-cli verify --pdf cert.pdf --json cert.json --bib refs.bib
```

---

## Chapter 7: Gold-Standard Proof Hub, Embedded Tutorial & Complete Bibliography

1. Open **Proof & References** from the left rail and click **Run Live 10-Check Self-Test** to execute all **10/10** analytical DSP, calibration, zero-phase filter, TDOA/2D localization, ROCCA, Shrimp Veto, Sperm IPI, Wiener Denoise, and ONNX parity checks live on your hardware.
2. Switch to **Tab 5 (`5. 1-to-1 Cross-Tool Proof & 19 Detectors`)** inside **Proof & References** to inspect the **12/12 Live 1-to-1 Cross-Tool Differential Proof** against LIVE headless MATLAB R2026b Triton (`SPICE-Detector` `F1=1.0000` / `0.9959`, Welch+`.tf` `2.84e-14 dB`, `butter(5)` `1.43e-12 dB`), PAMGuard, Raven/BirdNET (`onnxruntime`), PyPAM, and LIVE `scikit-maad 1.5.2`, plus the complete 19-detector cross-validation table, Figure 7 & Figure 8, and a 1-click **Run Live Detector Smoke Test** button.
3. Export a **Verification Certificate (PDF / JSON)** or a **1-Click Journal Reproducibility Pack (`.zip`)** containing session parameters, detection tables, PDF 1.4 Verification Certificate, and all **69** CrossRef/DataCite-verified BibTeX entries (`docs/REFERENCES.bib`).
4. Open **Tutorial** from the left rail for offline searchable 10-chapter documentation and native embedded PDF viewing + 1-click Open External / Download of `Tutorial.pdf`, `Verification_Dossier.pdf`, and `Engineering_Chronicle.pdf` in both standalone `Soniclet.exe` and WebAssembly.

![Figure 7.1 — Soniclet Proof & References Hub displaying live 10/10 self-verification residuals, cross-software scorecard, and 1-click PDF export](../assets/screenshots/gold_standard_hub.png)

![Figure 7.2 — 1-to-1 Cross-Tool Differential Proof vs Live MATLAB R2026b Triton, PAMGuard, Raven/BirdNET, PyPAM & scikit-maad 1.5.2](../assets/validation_charts/fig8_one_to_one_cross_tool_proof.png)

![Figure 7.3 — All 19 Acoustic Detectors Cross-Validated (19/19 PASS) & Native Rust Runtime](../assets/validation_charts/fig7_all_19_detectors_validation.png)

![Figure 7.4 — Soniclet Embedded In-App Tutorial & Complete Categorized Bibliography with offline PDF launcher](../assets/screenshots/in_app_user_guide.png)
