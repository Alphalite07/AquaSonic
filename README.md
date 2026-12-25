<p align="center">
  <img src="assets/logo.svg" width="112" alt="Soniclet Logo"/>
</p>

<h1 align="center">Soniclet v1.0.0 (2027)</h1>

<p align="center">
  <strong>Cross-Platform, MATLAB-Independent Bioacoustics &amp; Marine Passive Acoustic Monitoring (PAM) Workstation</strong><br/>
  <em>Native Rust DSP/AI Core • Tauri v2 + React 19 + WebGL2 + React Flow Studio UI • Live WebAssembly App</em>
</p>

<p align="center">
  <a href="https://github.com/Alphalite07/Soniclet/actions/workflows/ci.yml"><img src="https://github.com/Alphalite07/Soniclet/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://alphalite07.github.io/Soniclet/"><img src="https://img.shields.io/badge/Live%20Web%20Demo-GitHub%20Pages-0ea5e9?logo=webassembly&logoColor=white" alt="Live Web Demo"/></a>
  <a href="https://github.com/Alphalite07/Soniclet/releases"><img src="https://img.shields.io/badge/release-v1.0.0%20(2027)-0284c7.svg" alt="Release v1.0.0"/></a>
  <a href="https://doi.org/10.5281/zenodo.25562296"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25562296.svg" alt="Zenodo DOI"/></a>
  <a href="https://orcid.org/0009-0009-1770-7700"><img src="https://img.shields.io/badge/ORCID-0009--0009--1770--7700-A6CE39.svg?logo=orcid&logoColor=white" alt="ORCID"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-22c55e.svg" alt="MIT License"/></a>
</p>

<p align="center">
  <a href="https://alphalite07.github.io/Soniclet/"><strong>🌐 Try Live in Browser (GitHub Pages)</strong></a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="https://github.com/Alphalite07/Soniclet/releases"><strong>⬇️ Download Standalone (Win / macOS / Linux)</strong></a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="docs/Tutorial.pdf"><strong>📘 Complete Tutorial (PDF)</strong></a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="docs/Verification_Dossier.pdf"><strong>🛡️ Verification Dossier (PDF)</strong></a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="docs/Engineering_Chronicle.pdf"><strong>🏛️ Engineering Chronicle (PDF)</strong></a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="docs/REFERENCES.bib"><strong>📚 Full BibTeX (.bib)</strong></a>
</p>

---

**Soniclet** is a standalone desktop (**Tauri v2 + React 19 + WebGL2 + React Flow**), live WebAssembly (**`soniclet-wasm`**), and multi-core CLI (**`soniclet-cli`**) bioacoustics workstation powered by an **11-crate native Rust** engine. It unifies the proven workflows and verified `f64` physics of **Scripps Triton**, **Cornell Raven Pro / BirdNET**, **PAMGuard / ROCCA**, and **Sonic Visualiser** — enriched with **Arabian Sea & Indian Ocean** species presets, **2–200 kHz Snapping-Shrimp Cavitation Veto & Reef Snap-Rate Ecology**, **Unbiased Median-Welch PSD (+1.5917 dB)**, **2–20 kHz Excess Kurtosis**, **Sperm Whale Cepstral IPI**, **Fish Chorus** detection, **Multi-Pair 2D TDOA Localization**, **Wiener Denoise**, and **24h Diel Activity** — with **zero MATLAB**, **zero MCR**, **zero Python setup**, and **zero CUDA headaches**.

---

## Visual Tour (Real NOAA DCLDE & Bioacoustics Recordings)

<p align="center">
  <img src="assets/screenshots/hero_studio_pro.png" width="96%" alt="Soniclet v1.0.0 Studio Pro on real NOAA DCLDE 2027 Cape Cod Bay marine audio"/>
  <br/><em><strong>Studio Pro</strong> running on real NOAA DCLDE 2027 Cape Cod Bay marine audio with WebGL2 R32F spectrogram, live detections, minimap scrubber, and Inspector.</em>
</p>

| Triton 4-Panel (`LTSA ↔ Spec ↔ Waveform ↔ PSD`) | Interactive 3D Surface Spectrogram |
| :---: | :---: |
| ![Triton 4-Panel](assets/screenshots/triton_4panel.png) | ![3D Surface Spectrogram](assets/screenshots/surface_3d.png) |
| **React Flow Visual Model Flowchart DAG** | **Click & DetEdit QA (`MSN`/`MSP` + ICI + Sperm IPI)** |
| ![Visual Model Flowchart](assets/screenshots/flowchart_builder.png) | ![Click & DetEdit QA](assets/screenshots/labelvis_click_qa.png) |
| **Soundscape, 24h Diel Activity & Reef Snap-Rate** | **AI Studio (ROCCA, ONNX, Agile MLP, 2D CNN & PCA)** |
| ![Soundscape & Diel Ecology](assets/screenshots/soundscape_diel.png) | ![AI Studio](assets/screenshots/ai_studio.png) |
| **Gold-Standard Proof Hub & Live Self-Test (10/10 PASS)** | **Embedded Searchable Tutorial & 1-Click PDFs** |
| ![Gold-Standard Hub](assets/screenshots/gold_standard_hub.png) | ![In-App Tutorial](assets/screenshots/in_app_user_guide.png) |

<p align="center">
  <img src="assets/screenshots/daylight_and_shortcuts.png" width="90%" alt="Daylight Light Theme & 13 Keyboard Shortcuts Modal"/>
  <br/><em><strong>Daylight Light Theme &amp; Keyboard Shortcuts Reference (<code>?</code>)</strong> — full high-contrast light mode, 13 focus-safe keyboard shortcuts, and <code>Ctrl+K</code> Command Palette.</em>
</p>

<p align="center">
  <img src="assets/screenshots/themes_and_multiwindow.png" width="90%" alt="4 Studio Themes Showcase"/>
  <br/><em><strong>4 Studio Themes</strong> (Obsidian Studio, Triton Deep Ocean, Raven Daylight, Ship Bridge Night-Watch) + native multi-monitor OS pop-out windows on Desktop.</em>
</p>

---

## Why Soniclet?

1. **Zero Silent Errors:** Built-in **Diagnostics Drawer**, byte-offset typed errors, **Audio File Health Inspector**, persistent crash logs (`soniclet_logs/crash-*.log`), and automatic **Lossy Calibration Integrity Warnings** for `.mp3`/`.ogg`/`.m4a`.
2. **Universal Audio Ingestion (Any Format, Any Filename):** Magic-byte container sniffing across `WAV`, `RF64` (>4 GB), `.x.wav`, `.x.flac`, **SoundTrap `.sud`**, **Scripps HARP `.hrp`**, `FLAC`, `MP3`, `OGG`, `M4A/AAC`, `AIFF`, `.ltsa`, `.ltsa64`, and `.tf` calibration files.
3. **Regional Marine Bioacoustics & 5 Snapping-Shrimp Cavitation Physics Upgrades:** Built-in **Arabian Sea & Indian Ocean** species presets (*Sousa plumbea*, *Tursiops aduncus*, *Neophocaena phocaenoides*, Arabian Sea Humpback, Sri Lankan Blue Whale), **ROCCA** 50-feature Random Forest whistle classification, **2–200 kHz Snapping-Shrimp Cavitation Veto** (Au & Banks 1998 LF-anchor + precursor-doublet blanking), **2–20 kHz Excess Kurtosis (κ)** (Versluis et al. 2000), **Unbiased Median-Welch PSD (+1.5917 dB** exact Rayleigh/χ²₂ median-bias correction), **Dual-Mode Reef Snap-Rate & Diel Ecology** (Everest et al. 1948; Lillis et al. 2017) + Coastal Reef Health Advisor, **Sperm Whale Cepstral IPI**, **Fish Chorus**, **Multi-Pair 2D TDOA Localization & Beamforming**, **Spectral Gating / Wiener Denoise**, and **Morlet Wavelet / Cepstrogram** views. Verified on anonymized 96 kHz SoundTrap coastal reef deployments (opening 345 MB files in `< 200 ms` and removing `2.29–9.89 dB` of impulsive snapping-shrimp PSD bias).
4. **Pro Studio Ergonomics, Continuous Multi-Hour Streaming & Unified 2-Tier Detector Config:** **11 Workspace view modes**, **19 detectors** with a **Unified 2-Tier Triton-Style Pro Config Drawer** (`Commonly-Modified` + collapsible `Modify with Caution (Advanced)` + `Save/Load Params (.json)` + Guided CSV + pure-Rust MATLAB Level-5 **`TPWS1.mat`** export), **continuous click-free multi-hour streaming playback** (`1.0 MiB` ring buffer on Desktop + rolling `8 s` Web Audio scheduler on WASM with locked constant gain & `±0.15 s` overlap-halo filter trimming), **23 React Flow Flowchart node kinds** with full symmetric CRUD (Add/Edit/Delete Node & Edge, Duplicate, Bypass, Auto-Layout, Fit View, Undo/Redo, `.sletflow.json`), **13 focus-safe keyboard shortcuts (`?` modal + `Ctrl+K` Command Palette)**, instant **`A/B` Filter/Denoise/Shrimp-Veto Bypass**, **Harmonic Cursor (`1x–5x`)**, **Selection Table inline CRUD + 7 exports + Undo/Redo**, **4 Studio Themes** (including contrast-audited `Daylight` Light Mode), Saved Workspaces (`.soniclet.json`), user-configurable RAM caching (`512 MB → 32 GB`), and native multi-monitor pop-outs on Desktop — with **zero mocked curves or silent catches** across 1-to-1 synchronized Desktop & WASM engines.
5. **1-Click Journal Reproducibility Pack (`.zip`) & Live 10-Check Self-Verification:** Click **Run Live Self-Verification** inside **Proof & References** (Desktop or Browser!) or run `soniclet-cli verify --pdf cert.pdf --json cert.json --bib refs.bib` to verify 10/10 physics, calibration, ROCCA, Shrimp Veto, Sperm IPI, 2D TDOA, and ONNX checks live on your machine.

### Headless Multi-Core CLI (`soniclet-cli`)
```bash
soniclet-cli inspect recording.x.wav
soniclet-cli verify --pdf cert.pdf --json cert.json --bib refs.bib
soniclet-cli ltsa ./deployment_folder/ --output site_a.ltsa64 --tave 5.0 --nfft 1024 --tf hydrophone.tf
soniclet-cli metrics recording.wav --tf hydrophone.tf --medium water --json metrics.json --xlsx report.xlsx --pdf report.pdf
soniclet-cli detect recording.wav --mode bled --low-hz 70 --high-hz 300 --snr-db 6.0 --raven detections.txt --db project.sqlite
soniclet-cli spice-batch recording.wav --tf hydrophone.tf --dbpp 118 --rm-loners --rm-echos --save-tpws TPWS1.mat --raven spice_clicks.txt
```

---

## Real-World Quantitative Validation Summary

All metrics below were produced by running Soniclet v1.0.0 on **12 real open-access audio recordings** (plus real Scripps HARP `.tf` calibration files and NOAA SanctSound references, across **20 quantitative benchmarks**, **12/12 live 1-to-1 cross-tool parity checks**, **19/19 cross-validated acoustic detectors**, **98 passing Rust workspace tests**, and **69 CrossRef-verified BibTeX references**) via [`scripts/fetch_validation_data.py`](scripts/fetch_validation_data.py), [`scripts/validate_physics_and_detectors.py`](scripts/validate_physics_and_detectors.py), [`scripts/validate_all_19_detectors.py`](scripts/validate_all_19_detectors.py), and [`scripts/prove_1to1_cross_tool_parity.py`](scripts/prove_1to1_cross_tool_parity.py). See full tables in **[docs/One_to_One_Cross_Tool_Proof.md](docs/One_to_One_Cross_Tool_Proof.md)** and **[docs/Validation_and_References.md](docs/Validation_and_References.md)**.

| Benchmark Domain | Independent Reference | Measured Agreement / Result |
| :--- | :--- | :--- |
| **Welch PSD (Triton `hanning(1024)` + raw ADC)** | `scipy.signal.welch` + MATLAB `hanning(N)` | **`7.105e-15 dB`** max error (`1.614e-15 dB` RMS) |
| **Welch PSD + Real Scripps HARP `.tf` (`646_110729_A_HARP.tf`)** | `scipy.signal.welch` + `numpy.interp` | **`1.421e-14 dB`** max error |
| **Spectrogram Tile (`f32` WebGL2 storage)** | `scipy.signal.spectrogram` (`f64`) | **`9.388e-07 dB`** max error |
| **ISO 18405 `SPL_rms` / `SPL_peak` / `SPL_pk-pk` / `SEL`** | Exact ISO 18405:2017 definitions | **`5.059e-12 dB`** max error |
| **Zero-Phase FIR `filtfilt` & Butterworth `sosfiltfilt`** | `scipy.signal.filtfilt` / `sosfiltfilt` | **`3.439e-16`** / **`1.488e-16`** rel RMS diff |
| **Ecoacoustic Indices (`ADI`, `AEI`, `NDSI`)** | `scikit-maad` on real forest soundscapes | `ADI: 1.858 vs 1.858`, `AEI: 0.504 vs 0.504`, `NDSI: 0.999 vs 0.998` |
| **6-Class AI Studio & `.onnx` Parity (Agile MLP & 2D CNN)** | Python `onnxruntime` (CPUExecutionProvider) | MLP **`87.5%`** (`F1 0.875`, `AUC 0.967`, ONNX **`1.565e-07`**); CNN **`93.1%`** (`F1 0.931`, `AUC 1.000`, ONNX **`5.960e-08`**); Held-Out Sim **`100.0%`** (`cos = 0.9897`) |
| **Native Rust vs. Python/SciPy Speed & Peak RAM** | Isolated subprocess median of 5 runs (`psutil`) | **`5.7×–25.5×` faster** (`5.69×–25.51×`) & **`3.7×–4.9×` less Peak RAM** (`3.72×–4.87×`) |
| **Real-Data Detectors & Flowchart** | DCLDE 2011 (192 kHz), 2013 (900 s), 2027 (5 ch FLAC) | BLED: `28` events (`124.73 ms`), SPICE: `330` clicks (`10` trains, `13.80 ms`), Flowchart: `8` nodes (`137` clicks, `26.60 ms`) |
| **All 9 Export Format Groups** | `sqlite3`, `ElementTree`, `zipfile`, `PIL`, round-trip | **9/9 PASS** (SQLite, Raven TSV, Tethys XML, XLSX, PDF 1.4, PNG, LTSA v4/64, XWAV, Flowchart JSON) |

---

## Visual Scientific Verification Gallery

| Fig 1. Welch PSD & Real Scripps HARP `.tf` Parity (`≤ 1.42e-14 dB`) | Fig 2. Zero-Phase FIR `filtfilt` & Butterworth `sosfiltfilt` (`~1e-16`) |
| :---: | :---: |
| ![Welch PSD & HARP .tf Overlay](assets/validation_charts/fig1_psd_tf_overlay.png) | ![Zero-Phase Filter Comparison](assets/validation_charts/fig2_zerophase_filter_comparison.png) |
| **Fig 3. ISO 18405 Decidecades (20) & MANTA HMS (796 bins)** | **Fig 4. Ecoacoustic Biodiversity Indices (`Soniclet` vs. `scikit-maad`)** |
| ![Soundscape HMS & Decidecades](assets/validation_charts/fig3_soundscape_hms_decidecade.png) | ![Ecoacoustic Indices Comparison](assets/validation_charts/fig4_ecoacoustic_indices_comparison.png) |
| **Fig 5. 6-Class AI Studio (`87.5%` / `93.1%`), Held-Out Sim & ONNX Parity** | **Fig 6. Native Rust vs. Python Speed (`5.7×–25.5×`) & Peak RAM (`3.7×–4.9×`)** |
| ![AI Benchmark & ONNX Parity](assets/validation_charts/fig5_ai_benchmark_and_onnx_parity.png) | ![Rust vs Python Speed & RAM](assets/validation_charts/fig6_rust_speed_and_ram_benchmark.png) |

---

## 1-to-1 Cross-Tool Differential Proof (`12 / 12 PASS`) — Live MATLAB R2026b Triton, PAMGuard, Raven/BirdNET, PyPAM & `scikit-maad`

Soniclet v1.0.0 is cross-verified directly against **LIVE headless MATLAB R2026b running Scripps Triton `SPICE-Detector`**, **LIVE `scikit-maad 1.5.2`**, **LIVE Python `onnxruntime 1.32.0`**, **PAMGuard Java source + DCLDE data**, and **ISO 18405 / PyPAM / Raven Pro** via [`scripts/prove_1to1_cross_tool_parity.py`](scripts/prove_1to1_cross_tool_parity.py) and [`scripts/compare_soniclet_vs_triton_tpws.py`](scripts/compare_soniclet_vs_triton_tpws.py). Full ledger: **[docs/One_to_One_Cross_Tool_Proof.md](docs/One_to_One_Cross_Tool_Proof.md)**.

![Figure 8 — 1-to-1 Cross-Tool Differential Proof vs Live MATLAB R2026b Triton, PAMGuard, Raven/BirdNET, PyPAM & scikit-maad](assets/validation_charts/fig8_one_to_one_cross_tool_proof.png)

| Reference Tool | Tier | Direct 1-to-1 Measured Parity | Status |
| :--- | :---: | :--- | :---: |
| **Scripps Triton `SPICE-Detector` (`TPWS1.mat`)** *(LIVE MATLAB R2026b)* | **Tier A** | DCLDE 2011 (192 kHz): **`428 vs 428` (`P=1.0000, R=1.0000, F1=1.0000`, `5.2 µs` Timing MAE, `0.021 dB` MPP MAE)**; Coastal Reef (96 kHz): **`121 vs 122` (`F1=0.9959`, `10.5 µs` Timing MAE)** | **PASS** |
| **Scripps Triton Welch PSD + HARP `.tf` + `butter(5)`** *(LIVE MATLAB R2026b)* | **Tier A** | Welch uncal **`1.354e-14 dB`**, real HARP `.tf` **`2.842e-14 dB`**, `butter(5)` BP **`1.426e-12 dB`**, LP **`2.154e-13 dB`** | **PASS** |
| **PAMGuard** *(Java Source + DCLDE 2011/2013)* | **Tier A/B** | ROCCA 50/50 RF **`100%`** encounter acc; CTI ICI err **`7.1e-15 ms`**; Sperm IPI err **`0.001 ms`**; 2D TDOA err **`2.8e-14 m`** | **PASS** |
| **Cornell Raven Pro & BirdNET** *(LIVE `onnxruntime 1.32`)* | **Tier A/B** | BLED + VAD real detections; Raven TSV `20/20` round-trip; 2D ZNCC **`0.903`**; ONNX max diff **`5.960e-08`** | **PASS** |
| **PyPAM (ISO 18405 / MANTA) & `scikit-maad 1.5.2`** *(LIVE)* | **Tier A** | ISO 18405 SPL/SEL **`5.059e-12 dB`**; 796 MANTA HMS bins; LIVE `maad` Forest WAV **`ADI 2.223 vs 2.219`**, **`AEI 0.221 vs 0.226`**, **`ACI 306.9 vs 306.4`** | **PASS** |

---

## All 19 Detectors Cross-Validated — Results & Proof (`19 / 19 PASS`)

Every bioacoustic and marine PAM detector in Soniclet v1.0.0 is independently verified via [`scripts/validate_all_19_detectors.py`](scripts/validate_all_19_detectors.py) against real open-access recordings (`DCLDE 2011/2013`, `BirdNET`, `96 kHz Coastal Reef`) and exact physical ground-truth benchmarks, and is inspectable live inside the app under **Proof & References → Tab 5 (`5. All 19 Detectors Validated`)** with a 1-click **Run Live Detector Smoke Test**:

![Figure 7 — All 19 Acoustic Detectors Cross-Validated (19/19 PASS) & Native Rust Runtime](assets/validation_charts/fig7_all_19_detectors_validation.png)

| # | Detector | Dataset / Ground Truth | Measured Validation Result | Runtime | Status |
| :---: | :--- | :--- | :--- | ---: | :---: |
| 01 | **BLED + Energy VAD** | Real DCLDE 2013 NARW (2 kHz) + BirdNET (48 kHz) | `15` BLED whale events (`10.4 s`); `24` avian VAD segments | `25.1 ms` | **PASS** |
| 02 | **SPICE Click Detector** | Real DCLDE 2011 Bottlenose (192 kHz, SC03) | `137` clicks detected; mean peak `83.6 kHz` | `10.9 ms` | **PASS** |
| 03 | **PAMGuard Basic NBHF Classifier** | Calibrated 130 kHz Porpoise/Kogia (288 kHz SR) | `8/8` NBHF classified; mean T/C `+36.5 dB` | `4.4 ms` | **PASS** |
| 04 | **PAMGuard Beaked Whale Sweep** | Calibrated 30→52 kHz Cuvier's FM Clicks (192 kHz) | `4/6` FM sweeps classified; mean slope `+14.0 kHz/ms` | `3.0 ms` | **PASS** |
| 05 | **PAMGuard Matched-Template Click** | Calibrated 45 kHz target (+noise) vs 15 kHz off-target | Target NCC `0.979` vs Off-Target NCC `0.0007` | `0.01 ms` | **PASS** |
| 06 | **PAMGuard Click Train ID (CTI)** | Calibrated 12-click train (`40.00 ms` ICI) | `1` train (`12/12`); ICI `40.000 ms` (`err 7.1e-15 ms`) | `4.1 ms` | **PASS** |
| 07 | **Calibrated Chinese Whispers** | Calibrated 2-species mix (`35 kHz` + `125 kHz`) | `3` clusters across `17` clicks; `100%` species separation | `7.4 ms` | **PASS** |
| 08 | **PAMGuard Whistle & Moan** | Real DCLDE 2011 Spinner Dolphin (192 kHz) | `12` contours tracked (longest `114` TF points) | `10.2 ms` | **PASS** |
| 09 | **PAMGuard ROCCA 50-Feature + RF** | Bottlenose vs Pilot Whale contours | `50/50` finite features; `100%` held-out encounter acc | `0.24 ms` | **PASS** |
| 10 | **PAMGuard GPL Whale Detector** | Real DCLDE 2013 Stellwagen NARW (2 kHz, 300 s) | `17` tonal whale calls detected (`50–350 Hz`) | `16.4 ms` | **PASS** |
| 11 | **Triton Airgun Seismic Detector** | Calibrated 5-shot airgun train (`8.00 s` IPI) | `5/5` shots; mean IPI `8.000 s` (`err 0.000 s`) | `1.7 ms` | **PASS** |
| 12 | **Triton FinWhaleIndex 20 Hz** | Calibrated 20.5 Hz pulse bout (1 kHz SR, 120 s) | `1` bout detected; peak 20 Hz index `+34.0 dB` | `0.55 ms` | **PASS** |
| 13 | **Triton Ship-Detector** | Calibrated 60 s vessel transit (`40–250 Hz`) | `1` passage; duration `64.5 s` (target `60.0 s`) | `0.89 ms` | **PASS** |
| 14 | **Triton Fish Chorus & Pulse-Train** | Calibrated 5.0 Hz drum chorus (`650 Hz`, 10 s) | `1` bout; pulse rate `5.0 Hz`; chorus index `+29.0 dB` | `2.8 ms` | **PASS** |
| 15 | **2D ZNCC Cross-Correlation** | Calibrated Blue Whale B-Call (`48→44 Hz` @ `12.0 s`) | `1` match @ `12.16 s`; `ZNCC = 0.903` | `0.58 ms` | **PASS** |
| 16 | **Sperm Whale Cepstral IPI** | Calibrated `4.500 ms` multi-pulse clicks | IPI `4.499 ms` (`err 0.0010 ms`); Gordon length `11.40 m` | `0.29 ms` | **PASS** |
| 17 | **PAMGuard Right Whale Upsweep** | Real DCLDE 2013 Stellwagen NARW (2 kHz, 300 s) | `1` verified NARW arched contact upcall detected | `21.6 ms` | **PASS** |
| 18 | **Snapping-Shrimp Veto & Reef Ecology** | Real 96 kHz Coastal Reef (10 s SoundTrap window) | `61` snaps vetoed; `372 snaps/min`; kurtosis `κ = 758.8` | `42.0 ms` | **PASS** |
| 19 | **Stereo TDOA + 2D Localizer + Beamformer** | Calibrated `60.0°` + `(120m, 85m)` + 4-sensor ULA | Bearing `60.0000°` (`err 2.4e-5°`); 2D err `2.8e-14 m`; ULA `60°` | `0.86 ms` | **PASS** |

---

## Architecture & DSP Pipeline

```mermaid
flowchart LR
    A["Universal Ingestion<br/>(WAV/RF64/XWAV/XFLAC/SUD/HRP/FLAC/MP3/OGG/LTSA)"] --> B["Bounded RAM Pager<br/>+ Halo Zero-Phase Filter + Shrimp Veto"]
    B --> C["f64 Rust DSP Engine<br/>(STFT, Welch, LTSA, Wavelet, Wiener, ISO 18405, HMS, ACI..NDSI)"]
    C --> D["Detectors & Localizers<br/>(BLED, ZNCC, SPICE, ROCCA, Sperm IPI, Fish, 2D TDOA, Flowchart)"]
    C --> E["AI Studio<br/>(tract-onnx, BirdNET, Agile MLP, 2D CNN, PCA)"]
    D --> F["Tauri v2 + React 19 + WebGL2 UI / soniclet-wasm<br/>& Archival Exports (SQLite, Raven TSV, Tethys XML, XLSX, PDF, ZIP)"]
    E --> F
```

### 11-Crate Modular Rust Workspace
- `soniclet-core` — Typed byte-offset errors, `DiagnosticLog`, ISO 18405/1683 & Triton `.tf` physics, `VirtualTimeline`, provenance registry
- `soniclet-io` — Magic-byte sniffer, 64-bit paged WAV/RF64/XWAV/XFLAC/LTSA v3/v4/LTSA64, SoundTrap `.sud` & HARP `.hrp`, `Symphonia` universal reader
- `soniclet-dsp` — `f64` STFT/Welch/LTSA/Mel, zero-phase FIR & SOS `filtfilt`, Wiener Denoise, Morlet Wavelet/Cepstrogram, Soundscape L₅–L₉₅, HMS, ACI..NDSI
- `soniclet-cache` — Dynamic RAM manager (`512 MB–32 GB`), `ByteBoundedLru`, `WaveformMipmap`, Halo Pager
- `soniclet-detect` — BLED, ZNCC, SPICE, Ship, Airgun, FinWhale 20 Hz, PAMGuard suite, **ROCCA 50-Feature RF**, **Snapping-Shrimp Veto**, **Sperm Whale IPI**, **Fish Chorus**, **2D TDOA Localization & Beamforming**, VAD
- `soniclet-store` — Bundled SQLite WAL, Raven TSV, Tethys XML (ITIS), ImageSet PNG, Audacity, CSV, JSON, Excel `.xlsx`, Zero-Font PDF 1.4, Reproducibility Pack `.zip`
- `soniclet-audio` — Cross-platform `cpal` (Desktop) & Web Audio API (`wasm32`) playback with Speed Scaling, Heterodyne, `A/B` Bypass & live capture
- `soniclet-ai` — Pure-Rust `tract-onnx`, BirdNET Geo-Filter, Agile MLP & 2D CNN trainers, ONNX writer, PAMGuard DL & Visual Flowchart DAG
- `soniclet-cli` — Multi-core headless CLI (`soniclet-cli`) + 10-check `soniclet-cli verify` self-test
- `soniclet-desktop` — Tauri v2 native desktop shell (`Soniclet`) with binary WebGL2 tile IPC & multi-monitor pop-outs
- `soniclet-wasm` — `wasm-pack` WebAssembly engine powering the live GitHub Pages app

---

## Documentation & Quick Links
- **[Complete Tutorial (PDF)](docs/Tutorial.pdf)** • **[Editable Word (.docx)](docs/Tutorial.docx)** • **[Markdown Source](docs/Tutorial.md)**
- **[1-to-1 Cross-Tool Differential Proof Ledger](docs/One_to_One_Cross_Tool_Proof.md)** • **[Verification Dossier (PDF)](docs/Verification_Dossier.pdf)** • **[Markdown Dossier](docs/Verification_Dossier.md)** • **[Real-Data Validation Report](docs/Validation_and_References.md)**
- **[Engineering Chronicle & Viva Defense (PDF)](docs/Engineering_Chronicle.pdf)** • **[Markdown Chronicle](docs/Engineering_Chronicle.md)**
- **[Complete Bibliography (`REFERENCES.bib` — 69 Entries)](docs/REFERENCES.bib)**
- **[Architecture & Design Decisions](docs/Architecture_and_Decisions.md)**
- **[1-Page Quick Start](docs/Quick_Start.md)**

---

## References & Acknowledgments

- **Real-World Open-Access Datasets:** DCLDE Challenges & Datasets (2011, 2013, 2015, 2018, 2022, 2027), NOAA NCEI Passive Acoustic Data Collection (2017, DOI [`10.25921/PF0H-SQ72`](https://doi.org/10.25921/PF0H-SQ72), `gs://noaa-passive-bioacoustic`), SanctSound / MANTA, WHOI Watkins Marine Mammal Sound Database, DOSITS, Orcasound, Cornell BirdNET-Analyzer, `scikit-maad`, Xeno-canto.
- **Scientific Standards & Key Literature:** ISO 18405:2017; ISO 1683:2015; IEC 61260-1:2014; Martin et al. (2021) Hybrid Millidecades; Oswald et al. (2007) ROCCA; Gordon (1991) & Growcott et al. (2011) Sperm Whale IPI; Helble et al. (2012) GPL; Pieretti et al. (2011) ACI; Villanueva-Rivera et al. (2011) ADI/AEI; Boelman et al. (2007) BI; Kasten et al. (2012) NDSI; Solsona-Berga et al. (2020) DetEdit; Gillespie et al. (2008) PAMGuard; Wiggins & Hildebrand (2007) Triton/HARP; Kahl et al. (2021) BirdNET.
- **Open-Source Ecosystem & Crates Credited:** `MarineBioAcousticsRC/Triton`, `PAMGuard`, Cornell `Raven` & `BirdNET-Analyzer`, `Sonic Visualiser`, `PyPAM`, `scikit-maad`, `Tauri v2`, `React 19`, `React Flow`, `Symphonia`, `tract-onnx`, `realfft`, `rayon`, `cpal`, `rusqlite`, `rust_xlsxwriter`, `png`, `sysinfo`, `clap`, `wasm-pack`.

---

## Citation

If you use **Soniclet** in your research, publications, or acoustic monitoring workflows, please cite:

> Saravanan, A. (2027). *Soniclet: A Cross-Platform, MATLAB-Independent Bioacoustics and Marine Passive Acoustic Monitoring (PAM) Workstation* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25562296

```bibtex
@software{saravanan2027soniclet,
  author       = {Saravanan, Anbu},
  title        = {{Soniclet: A Cross-Platform, MATLAB-Independent Bioacoustics and Marine Passive Acoustic Monitoring (PAM) Workstation}},
  version      = {1.0.0},
  year         = {2027},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25562296},
  url          = {https://doi.org/10.5281/zenodo.25562296}
}
```

**Author:** Anbu Saravanan — [ORCID: 0009-0009-1770-7700](https://orcid.org/0009-0009-1770-7700)
