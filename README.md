<p align="center">
  <img src="assets/logo.svg" width="110" alt="AquaSonic Logo"/>
</p># AquaSonic v1.0.0 

**Cross-Platform, MATLAB-Independent Native Rust Bioacoustics & Marine Passive Acoustic Monitoring (PAM) Workstation**  
*Windows (`x86_64`) • macOS (Universal Apple Silicon + Intel) • Linux (`x86_64`)*

[![CI](https://github.com/Alphalite07/AquaSonic/actions/workflows/ci.yml/badge.svg)](https://github.com/Alphalite07/AquaSonic/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v1.0.0%20(2027)-0ea5e9.svg)](https://github.com/Alphalite07/AquaSonic/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25562296.svg)](https://doi.org/10.5281/zenodo.25562296)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0009--1770--7700-A6CE39.svg?logo=orcid&logoColor=white)](https://orcid.org/0009-0009-1770-7700)

**AquaSonic** is a dedicated, standalone desktop & CLI acoustics software suite written natively in **Rust**. It unifies the proven workflows and verified physics of **Scripps Triton**, **Cornell Raven Pro / Raven Expedition / Raven Intelligence / BirdNET**, **PAMGuard**, and **Sonic Visualiser** into one fast, crash-transparent application that colleagues can run with **zero MATLAB, zero MATLAB Runtime (MCR), zero Python setup, and zero CUDA headaches**.

---

## Why AquaSonic?

Traditional bioacoustics labs juggle 4–5 disconnected tools:
* **Triton Compiled** freezes on legacy MATLAB R2018b Runtime (~2 GB) and fails **silently** on Windows because no console exists to show errors.
* **Raven Pro** imposes a 2 GB single-WAV ceiling and disables filtering inside paged views.
* **PAMGuard** requires a JVM and complex manual configuration for simple viewing.
* **Python scripts** suffer from GIL UI lag, high baseline RAM, and fragile PyInstaller/CUDA distribution.

**AquaSonic v1.0.0 solves all of these at the architectural core:**
1. **Zero Silent Errors:** Built-in **Docked Diagnostics & Error Console**, byte-offset typed errors, **Audio File Health Inspector**, persistent crash logs (`aquasonic_logs/crash-*.log`), global panic modal dialogs, and PAMGuard-style startup crash-recovery checks.
2. **Universal Audio Ingestion (Any Format, Any Filename):** Magic-byte container sniffing—never trusts extensions, never crashes on spaces/Unicode/symbols or arbitrary filenames.
3. **User-Configurable High-RAM Caching:** Auto-detects physical system RAM and lets *you* choose your cache budget live (**512 MB → 2 GB → 4 GB → 8 GB → 16 GB → Custom up to 32 GB**) so multi-hour recordings stay hot in RAM while 50+ GB archives still stream cleanly.
4. **True Multi-Window / Multi-Monitor OS Pop-Outs:** Detach the **Spectrogram, LTSA, 3D Surface, Model Flowchart, LabelVis Click QA, PAMGuard Bearing-Time, AI Studio, or Diagnostics Console** into independent OS windows and drag them onto secondary monitors!
5. **User-Selectable Interfaces & Themes:** Switch between **11 workspace interfaces** (`Studio Pro`, `Triton 4-Panel`, `Raven Pro`, `PAMGuard`, `LabelVis Click QA`, `Soundscape / FinWhale`, `Model Flowchart`, `AI Studio`, `3D Surface`, `Live Mic / Hydrophone`, `File Inspector`) and **4 studio themes** (including dark-adapted **Ship Bridge Night-Watch**).

---

## Complete Feature Matrix (Unified Ecosystem Parity)

| Domain | Included Capabilities in AquaSonic v1.0.0 |
| :--- | :--- |
| **Audio & Scientific Formats** | **Native 64-bit Paged:** `WAV` (8/16/24/32-bit PCM, 32/64-bit IEEE Float), `RF64` (>4 GB WAV), Scripps **`XWAV` (`.x.wav` + `harp`)**, **`XFLAC` (`.x.flac`)**, Triton **`.ltsa` v3/v4**, AquaSonic lossless 64-bit **`.ltsa64`**, `GUANO` metadata.<br>**Universal Pure-Rust (`Symphonia`):** `FLAC`, `MP3`, `OGG/Vorbis`, `Opus`, `AAC / M4A / MP4`, `ALAC`, `AIFF / AIFC`, `CAF`, `MKV / WebM`, `ADPCM`. |
| **Visualizations & 3D** | Linked **LTSA ↔ Spectrogram ↔ Waveform Mipmap ↔ Welch PSD Spectrum**, **Overview Minimap Scrubber**, **Interactive Draggable dB Colorbar**, **Mel Spectrogram**, **Log-Frequency Axis**, **Glitch-Free Quadrant-Ordered 3D Surface Spectrogram** (Solid / Wireframe / Waterfall + Blinn-Phong lighting + 3D `Time/Freq/dB` cage + zoom/pan), **LabelVis Click QA**, **PAMGuard Bearing-Time (BT)**, **Soundscape Percentile ($L_5..L_{95}$) & Fin Whale Index Plots**, **Live Real-Time Scrolling Spectrogram & VU Meter**, 7 Scientific Colormaps (`Viridis`, `Inferno`, `Magma`, `Cividis`, `Grayscale`, `InvGray`, `Triton Jet`). |
| **Physics & DSP (`f64` Core)** | Exact **Triton Parity Mode** (raw ADC counts + MATLAB `hanning(N)` + `.tf` linear/extrapolated calibration) **AND** **ISO 18405:2017 (Water, 1 µPa) / ISO 1683 (Air, 20 µPa)** calibration chain. **Halo-Padded Zero-Phase Filtering** (`filtfilt` FIR & `sosfiltfilt` Butterworth stable at 10 Hz / 200 kHz) that works seamlessly in paged mode. Anti-aliased zero-phase **Audio Decimator** (`decimatewav` parity). |
| **Acoustic & Ecoacoustic Metrics** | `SPL_rms`, `SPL_peak`, `SPL_pk-pk`, `SEL` (1 s ref), Crest Factor, Peak/Center/Q1/Q3 Freq, 90% Energy Bandwidth, Spectral Centroid & Entropy, Zero-Crossing Rate, **IEC 61260 Decidecade (1/3-Octave)** bands, **Triton Soundscape-Metrics** ($L_5/L_{10}/L_{50}/L_{90}/L_{95}$), **Hybrid Millidecade Spectra (HMS — MANTA/NCEI CSV)**, and Biodiversity Indices (**ACI, ADI, AEI, BI, NDSI**). |
| **Triton Remoras** | `Logger` (Interactive Boxes + SQLite), `BatchLTSA`, `SPICE-Detector` (TKEO + MAD + ICI + `MSN`/`MSP`), `Ship-Detector`, `Airgun-Detector` (10–500 Hz + regular IPI cadence), `FinWhaleIndex` (20 Hz call vs. flanking bands), `Bm-Bcall` & `Fish` XCorr Kernels, `Soundscape-Metrics`, `LabelVis / DetEdit`, `ClusterTool` (Chinese Whispers + 2D PCA / K-Means++), `ImageSet` (Pure-Rust PNG), `Tethys` XML (ITIS TSN codes), `Decimate`. |
| **PAMGuard Modules & Flowchart** | **Basic (RainbowClick) NBHF Click Classifier**, **Frequency-Sweep Beaked Whale Click Classifier**, **Click Train Identification (CTI)**, **Whistle & Moan Detector** (dual-time-constant adaptive background + ridge contour tracker), **Generalized Power Law (GPL)** Detector (Helble et al., 2012), **Stereo TDOA Bearing Localizer** ($\theta = \arccos(c\Delta t/d)$) + **Bearing-Time Display**, **PAMGuard DL Transform Presets** (`AnimalSpot`, `Ketos`, `Koogu`, `DelphinID`, `PAMGuardZip`), and **Interactive Visual Drag-and-Drop Model Flowchart DAG Builder** (`.aqflow.json`). |
| **Raven, BirdNET & AI Studio** | **BLED** (Band-Limited Energy Detector), **2D Spectrogram Cross-Correlation (`ZNCC`)** + *"Use Selected Box as Template"*, **Raven TSV Import & Export**. Pure-Rust **ONNX Runtime (`tract-onnx`)** for **BirdNET v2.4+** (+ Geo-Temporal Species Range Filtering) & any custom `.onnx`. **In-App Native Rust AI Trainers:** Raven-Intelligence **Agile Few-Shot MLP** (trains in `< 1 s`) + **Custom 2D Spectrogram CNN** (10 Hz whales to 250 kHz dolphins/bats, SpecAugment, AdamW) + **Standards-Compliant ONNX Binary Exporter** + **Similarity Search** + **Active Learning (`Y`/`N`)** + **1-Click PyTorch Cloud Recipe Export**. |
| **Audio Playback & Live Capture** | Cross-platform `cpal` playback with **Speed/Time-Expansion (`0.05x–20x`)** for infrasonic whales & ultrasonic dolphins/bats + **Ultrasonic Heterodyne Mixer** + **Live Mic/Hydrophone Real-Time Monitoring & WAV Recording**. |
| **Exports & Reports** | **SQLite (WAL)**, **Raven Pro TSV**, **Tethys Detection XML (ITIS)**, **Audacity Labels**, **CSV**, **JSON**, **Hybrid Millidecade CSV**, **Multi-Sheet Excel (`.xlsx`)**, **Zero-Font PDF 1.4 Analysis Reports**, **ImageSet PNG**, **Triton `.ltsa` v4 & `.ltsa64`**, **Trained `.onnx` + `model.json`**. |

---

## Workspace Architecture (10-Crate Modular Rust DAG)

```text
AquaSonic/
├── Cargo.toml                           # Workspace v1.0.0 (2027)
├── docs/
│   ├── ARCHITECTURE_AND_DECISIONS.md    # Complete ADR: Why X vs Y, Legacy Rationale & All 14 Limitations/Fixes
│   ├── USER_MANUAL.md                   # Complete Researcher & Power-User Manual
│   └── COLLEAGUE_QUICK_START.md         # Zero-MATLAB Quick Start for Lab Colleagues
├── scripts/
│   ├── package_windows_standalone.ps1   # 1-Click Offline Windows ZIP Packager (supports bundling ONNX + FFmpeg)
│   ├── convert_pamguard_to_onnx.py      # Converts legacy Ketos (.ktpb) / Koogu / TF PAMGuard models to .onnx
│   └── export_triton_golden_fixtures.m  # MATLAB Triton differential parity fixture exporter (< 1e-5 dB)
└── crates/
    ├── aquasonic-core/      # Typed byte-offset errors, DiagnosticsLog, ISO 18405/1683 & .tf physics, VirtualTimeline
    ├── aquasonic-io/        # Magic-byte sniffer, WAV/RF64/XWAV/XFLAC/LTSA v3/v4/LTSA64 + Symphonia universal reader
    ├── aquasonic-dsp/       # f64 STFT/Welch/LTSA/Mel, zero-phase FIR & SOS filtfilt, Soundscape L5..L95, HMS, Decimator, ACI..NDSI
    ├── aquasonic-cache/     # Dynamic user-configurable RAM manager (sysinfo), ByteBoundedLru, WaveformMipmap, Halo Pager
    ├── aquasonic-detect/    # BLED, ZNCC XCorr, SPICE, Ship, Airgun, FinWhale20Hz, PAMGuard Click/Whistle/GPL/TDOA, VAD
    ├── aquasonic-store/     # Bundled SQLite WAL, Raven TSV, Tethys XML (ITIS), ImageSet PNG, Audacity, CSV, JSON, Excel, PDF
    ├── aquasonic-audio/     # Cross-platform cpal playback (speed/heterodyne) + live mic/hydrophone capture & WAV recording
    ├── aquasonic-ai/        # Pure-Rust tract-onnx, BirdNET Geo-Filter, Agile MLP & 2D CNN trainers, ONNX writer, PAMGuard DL & Flowchart DAG
    ├── aquasonic-cli/       # Multi-core headless CLI (`aquasonic`) + full 10-crate torture & parity test suite
    └── aquasonic-app/       # Standalone Pro Studio GUI (`aquasonic-gui`) — Multi-Window, 4 Themes, 11 Interfaces, Flowchart UI, 3D Surface

---

## Citation

If you use **AquaSonic** in your research, publications, or acoustic monitoring workflows, please cite:

> Saravanan, A. (2026). *AquaSonic: A Cross-Platform, MATLAB-Independent Native Rust Bioacoustics and Marine Passive Acoustic Monitoring (PAM) Workstation* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25562296

```bibtex
@software{saravanan_2026_aquasonic,
  author       = {Saravanan, Anbu},
  title        = {{AquaSonic: A Cross-Platform, MATLAB-Independent Native Rust Bioacoustics and Marine Passive Acoustic Monitoring (PAM) Workstation}},
  version      = {1.0.0},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25562296},
  url          = {https://doi.org/10.5281/zenodo.25562296}
}
```

**Author:** Anbu Saravanan — [ORCID: 0009-0009-1770-7700](https://orcid.org/0009-0009-1770-7700)
