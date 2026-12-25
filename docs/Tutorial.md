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

### 9 Primary Views + 4 Workspace Submodes
Use the left navigation rail to switch views instantaneously without closing your active recording:

| View / Submode | Best Suited For |
| :--- | :--- |
| **Workspace — `Studio Pro`** | Everyday all-in-one browsing: WebGL2 `R32F` Spectrogram, Overview Minimap, Waveform, Welch PSD, and collapsible Context Inspector |
| **Workspace — `Triton 4-Panel`** | Linked Scripps Triton workflow: LTSA Overview ↔ High-Res Spectrogram ↔ Waveform Mipmap ↔ Calibrated Welch PSD |
| **Workspace — `3D Surface`** | Interactive GPU-accelerated 3D Surface / Waterfall spectrogram with calibrated `Time / Freq / dB` cage |
| **Workspace — `Wavelet / Cepstrogram`** | Continuous Morlet Wavelet scalogram and real Cepstrogram for transient impulse and Sperm Whale IPI inspection |
| **Flowchart** | Interactive **React Flow** visual DAG pipeline builder (`.sflow.json`) with draggable nodes, Bézier edges, and live per-node timing/hit badges |
| **Click & DetEdit QA** | Rapid odontocete click QA (`MSN` waveform stack, `MSP` mean spectrum, ICI histogram) + **Sperm Whale Cepstral IPI** body-length estimation |
| **Soundscape & Diel** | ISO 18405 broadband metrics, exceedance percentiles (L₅–L₉₅), MANTA Hybrid Millidecade Spectra (HMS), **24h Diel Activity** heatmap, **Fish Chorus**, **Stereo Bearing-Time**, and **Multi-Pair 2D TDOA Localization** |
| **AI Studio** | **ROCCA** 50-feature Random Forest whistle classification, BirdNET v2.4 ONNX scanning, Active Learning (`Y`/`N`), Agile Few-Shot MLP & 2D CNN training, Similarity Search & 2D PCA |
| **Live Capture** | Real-time scrolling spectrogram, VU meter, and direct WAV recording from any OS audio device or USB hydrophone ADC |
| **Batch Queue** | Multi-core folder-level BatchLTSA, metrics, and detector scheduling |
| **Proof & References** | Live **10/10** numerical self-verification, 20-benchmark metrology scorecard, dataset provenance, **65** CrossRef-verified BibTeX references, and 1-click PDF / Reproducibility Pack `.zip` export |
| **Tutorial** | Embedded offline searchable documentation, keyboard shortcuts, calibration formulas, and 1-click PDF launcher |

### Pro Studio Ergonomics, `Ctrl+K` Palette, `A/B` Bypass & 4 Studio Themes
- **`Ctrl+K` Command Palette:** Press `Ctrl+K` (or `Cmd+K` on macOS) from anywhere to jump to any view, apply an Arabian Sea species preset, toggle Snapping-Shrimp Veto, switch themes, or run the live self-test without touching a nested menu.
- **Instant `A/B` Bypass:** Toggle **`A/B` Bypass** in the top bar or Inspector to compare raw unfiltered audio vs. your active zero-phase bandpass filter, **Spectral Gating / Wiener Denoise**, and **Snapping-Shrimp Impulse Veto** in real time—both visually on the WebGL2 spectrogram and audibly during playback.
- **Harmonic Cursor (`1x–5x`) & Selection Table (`Ctrl+Z` / `Ctrl+Y`):** Trace fundamental frequencies and harmonic overtone stacks directly on the spectrogram, with full Undo/Redo selection history.
- **4 Studio Themes & RAM Manager:** Switch between **Obsidian Studio**, **Triton Deep Ocean**, **Raven Daylight**, and **Ship Bridge Night-Watch**—and tune your RAM cache budget (`512 MB → 32 GB` on Desktop).

![Figure 2.1 — Soniclet's 4 Studio Themes (Obsidian Studio, Triton Deep Ocean, Raven Daylight, Ship Bridge Night-Watch) rendered live on real DCLDE & terrestrial recordings](../assets/screenshots/themes_and_multiwindow.png)

---

## Chapter 3: Tutorial 1 — Arabian Sea & Indian Ocean Marine PAM Workflow

1. **Select a Regional Species Preset:** Open the **Species Presets** selector in the Context Inspector and choose from the **Arabian Sea & Indian Ocean Pack**:
   - *Indian Ocean Humpback Dolphin (`Sousa plumbea`)* (`1.5–18 kHz`, `NFFT 1024`, auto-enables **Snapping-Shrimp Veto** + **Whistle & Moan** + **ROCCA RF**)
   - *Indo-Pacific Bottlenose Dolphin (`Tursiops aduncus`)* (`3–22 kHz`, `NFFT 1024`, **ROCCA RF**)
   - *Indo-Pacific Finless Porpoise (`Neophocaena phocaenoides`)* (`120–145 kHz` NBHF clicks, `SPICE` + `NBHF Classifier`)
   - *Arabian Sea Humpback Whale (`Megaptera novaeangliae`, Endangered)* (`80–4,000 Hz`, `NFFT 2048`, `GPL` + `BLED`)
   - *Sri Lankan Pygmy Blue Whale*, *Sperm Whale (`Physeter macrocephalus`)*, and *Coastal Fish Chorus*.
2. **Open Marine Data & `.tf` Calibration:** Drag a Scripps HARP `.x.wav`/`.hrp`, Ocean Instruments **SoundTrap `.sud`**, or NOAA DCLDE `.wav`/`.flac` recording plus your `.tf` calibration file into Soniclet.
3. **Enable Snapping-Shrimp Impulse Veto & Wiener Denoise:** In shallow tropical coastal waters (<30 m), broadband *Alpheus*/*Synalpheus* snapping-shrimp clicks saturate spectrograms. Toggle **Shrimp Veto** to suppress broadband impulses before tonal whistle extraction, and toggle **`A/B` Bypass** to verify that narrowband dolphin contours remain intact.
4. **Switch to `Triton 4-Panel` & `3D Surface`:** Click anywhere on the LTSA overview to jump the high-resolution Spectrogram, Waveform, and Welch PSD to that timestamp, or switch to **3D Surface** to inspect harmonic structure in 3D.

![Figure 3.1 — Linked Triton 4-Panel Workspace (LTSA + Spectrogram + Waveform + Welch PSD) on real NOAA DCLDE marine audio](../assets/screenshots/triton_4panel.png)

![Figure 3.2 — Interactive 3D Surface Spectrogram revealing harmonic structure on real marine mammal vocalizations](../assets/screenshots/surface_3d.png)

---

## Chapter 4: Tutorial 2 — Odontocete Clicks, Sperm Whale IPI, 2D Localization & React Flow DAG

1. **Click QA & Sperm Whale Cepstral IPI:** Load a high-sample-rate odontocete recording (e.g., DCLDE 2011 `01_bottlenose_dolphin_dclde2011.wav`). Switch to **Click & DetEdit QA** to inspect the concatenated click spectrogram, mean power spectrum (`MSP`), normalized waveform stack (`MSN`), Inter-Click Interval (ICI) histogram, and **Sperm Whale Cepstral IPI** (estimating body length in meters via Gordon 1991 / Growcott et al. 2011 equations).
2. **Soundscape, 24h Diel Activity & 2D Localization:** Load a multi-channel recording (e.g., DCLDE 2027 `02_cape_cod_whale_stereo_dclde2027.flac`) and open **Soundscape & Diel** to inspect MANTA Hybrid Millidecade Spectra, **24h Diel Activity** patterns, **Fish Chorus** bouts, **Stereo Bearing-Time**, and **Multi-Pair 2D TDOA Localization / Delay-and-Sum Beamforming**.
3. **Build & Execute a React Flow Visual Flowchart:** Open **Flowchart**, load a preset (e.g., *Arabian Sea Coastal Dolphin Chain* or *Marine PAM All-in-One*), drag nodes, connect ports, and click **Run Flowchart**. Every node reports live execution time (`ms`) and detection count, flowing directly into the Selection Table.

![Figure 4.1 — Click & DetEdit QA displaying concatenated click spectra, mean MSP, waveform stack, ICI distribution, and Sperm Whale IPI](../assets/screenshots/labelvis_click_qa.png)

![Figure 4.2 — Soundscape, 24h Diel Activity & Stereo Bearing-Time Display on real DCLDE 2027 Cape Cod Bay marine FLAC](../assets/screenshots/pamguard_bearing_time.png)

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

## Chapter 6: Tutorial 4 — Live Monitoring & Headless Multi-Core CLI (`soniclet`)

- **Time-Expansion & Heterodyne Listening:** Adjust playback speed (`0.1x–10x`) for infrasonic baleen whales (`8x–10x`) or ultrasonic dolphins/bats (`0.1x–0.2x`), or toggle the **Heterodyne Mixer**—supported on both Desktop (`cpal`) and Browser (**Web Audio API**).
- **Headless Multi-Core CLI (`soniclet`):** Run the exact same Rust engine on Linux servers and HPC clusters:

```bash
# 1. Inspect any audio/LTSA/SUD/HRP file (magic-byte sniff, HARP/GUANO headers, health check)
soniclet inspect recording.x.wav

# 2. Build multi-core BatchLTSA (.ltsa v4 Triton-compatible OR lossless .ltsa64)
soniclet ltsa ./deployment_folder/ --output site_a.ltsa64 --tave 5.0 --nfft 1024 --tf hydrophone.tf

# 3. Compute ISO 18405 broadband metrics, decidecade bands & ecoacoustic indices -> JSON/Excel/PDF
soniclet metrics recording.wav --tf hydrophone.tf --medium water --json metrics.json --xlsx report.xlsx --pdf report.pdf

# 4. Run automated detectors (bled | click | ship | vad) -> SQLite, Raven TSV, Audacity, CSV, Excel, PDF
soniclet detect recording.wav --mode bled --low-hz 70 --high-hz 300 --snr-db 6.0 \
  --raven detections_raven.txt --db project.sqlite --xlsx summary.xlsx --pdf summary.pdf

# 5. Execute all 10/10 live metrology self-verification checks and emit a PDF 1.4 certificate
soniclet verify --pdf cert.pdf --json cert.json --bib refs.bib
```

---

## Chapter 7: Gold-Standard Proof Hub, Embedded Tutorial & Complete Bibliography

1. Open **Proof & References** from the left rail and click **Run Live Self-Verification** to execute all **10/10** analytical DSP, calibration, zero-phase filter, TDOA/2D localization, ROCCA, Shrimp Veto, Sperm IPI, Wiener Denoise, and ONNX parity checks live on your hardware.
2. Export a **1-Click Journal Reproducibility Pack (`.zip`)** containing session parameters, detection tables, PDF 1.4 Verification Certificate, and all **65** CrossRef-verified BibTeX entries (`docs/REFERENCES.bib`).
3. Open **Tutorial** from the left rail for offline searchable documentation and 1-click access to `Tutorial.pdf`, `Verification_Dossier.pdf`, and `Engineering_Chronicle.pdf`.

![Figure 7.1 — Soniclet Proof & References Hub displaying live 10/10 self-verification residuals, cross-software scorecard, and 1-click PDF export](../assets/screenshots/gold_standard_hub.png)

![Figure 7.2 — Soniclet Embedded In-App Tutorial & Complete Categorized Bibliography with offline PDF launcher](../assets/screenshots/in_app_user_guide.png)
