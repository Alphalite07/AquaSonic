# Soniclet — Architecture Decision Record (ADR), Design Rationale & Limitations Registry

**Author:** Anbu Saravanan ([ORCID: 0009-0009-1770-7700](https://orcid.org/0009-0009-1770-7700)) | **DOI:** [10.5281/zenodo.25562296](https://doi.org/10.5281/zenodo.25562296)

**Project:** Soniclet (`https://github.com/Alphalite07/Soniclet`)  
**Live Web App:** `https://alphalite07.github.io/Soniclet/`  
**Platforms:** Windows (`x86_64`), macOS (Universal `arm64` + `x86_64`), Linux (`x86_64`), WebAssembly (`wasm32-unknown-unknown`)  
**Goal:** A standalone, MATLAB-independent, cross-platform desktop, WebAssembly, and CLI bioacoustics workstation unifying **Scripps Triton**, **Cornell Raven Pro / BirdNET**, **PAMGuard / ROCCA**, and **Sonic Visualiser**, built on an 11-crate native **Rust** DSP/AI core and a **Tauri v2 + React 19 + WebGL2 + React Flow** studio UI.

---

## 1. Unified Architecture: Tauri v2 + React 19 + WebGL2 + React Flow + `soniclet-wasm`

Soniclet v1.0.0 separates **heavy acoustic computation** (100% native Rust in `f64` precision) from **studio presentation** (React 19 + Tailwind CSS + WebGL2 `R32F` GPU shaders + React Flow DAG canvas), sharing one identical frontend across Desktop (Tauri v2) and Browser (`soniclet-wasm` via `wasm-pack`):

| Subsystem | Chosen Implementation | Rejected Alternatives | Why This Choice Won |
| :--- | :--- | :--- | :--- |
| **Core DSP & AI Engine** | **Rust** (11-crate workspace) | MATLAB, Python, Java, C++ | **MATLAB** locks researchers into a ~2 GB MCR and silent Windows GUI failures. **Python** suffers from GIL UI stalls, `3.72×–4.87×` higher peak RAM, `5.69×–25.51×` slower DSP, and brittle PyInstaller/CUDA packaging. **Java** (PAMGuard/Raven) requires a JVM and suffers GC pauses. **C++** slows cross-platform delivery with memory-safety hazards across corrupt binary headers. **Rust** delivers C++-speed `rayon` parallelism, memory safety, and identical `wasm32` compilation. |
| **Desktop Shell & Studio UI** | **Tauri v2 + React 19 + Tailwind CSS + WebGL2 (`R32F`) + React Flow** | Electron, Qt/C++, staying on `egui` | **Electron** ships a >150 MB Chromium runtime and 300+ MB idle RAM. **Qt/C++** has heavy C++ SDK dependencies, LGPL/commercial licensing complexity, and no native web build. **Immediate-mode `egui`** excelled for early prototyping, but lacked crisp native OS WebView typography, accessible DOM keyboard navigation (`Ctrl+K` Command Palette, WCAG focus states), rich HTML/CSS responsive tables, and production-grade node-graph UX (React Flow). **Tauri v2** uses the lightweight OS WebView (~15–35 MB installer), streams binary 48-byte-header `Float32Array` spectrogram tiles directly into **WebGL2 `R32F` fragment shaders** for 120 FPS colormap/dB/contrast updates with **zero FFT recomputation**, and lets the exact same `ui/` bundle run live on GitHub Pages backed by `soniclet-wasm`! |
| **Audio Ingestion** | **Custom Native 64-bit RIFF/RF64/XWAV/XFLAC/LTSA/SoundTrap `.sud`/HARP `.hrp`** + **`Symphonia`** (`all` codecs) | `hound`-only, `libsndfile`, FFmpeg-only | Native 64-bit seeking on >4 GB RF64 and `.x.wav` archives, lossless raw ADC integer counts (essential for Triton `.tf` parity), SoundTrap `.sud` & HARP `.hrp` support, magic-byte sniffing, and `Symphonia` pure-Rust decoding for FLAC/MP3/OGG/AAC/M4A/AIFF with explicit lossy-codec calibration guards. |
| **DSP Precision & Transforms** | **`f64` Computation → `f32` WebGL2 Display Tiles** + **Morlet Wavelet / Cepstrogram** + **Spectral Gating / Wiener Denoise** | All `f32`, All `int8` | Double precision (`f64`) eliminates numerical instability in steep low-frequency IIR filters (e.g., 10 Hz high-pass at 200 kHz HARP data) and long `SEL` integrations, while `f32` WebGL2 `R32F` textures halve VRAM (`9.388e-07 dB` residual). |
| **AI Inference & Whistle Classification** | **Pure-Rust `tract-onnx`** + **ROCCA 50-Feature Random Forest** + **Native Rayon Agile MLP & 2D Spec CNN** | Bundled C++ `libtorch`, dynamic `onnxruntime.dll` | 100% static compilation across Windows, macOS Universal, Linux, and WebAssembly—zero missing `onnxruntime.dll` or CUDA ABI crashes. Adds PAMGuard-compatible **ROCCA** 50-feature Random Forest whistle classification for sympatric coastal dolphins alongside BirdNET v2.4 ONNX and in-app CPU training with ONNX IR v7 export. |
| **Project Storage & Reports** | **Bundled SQLite (`rusqlite` WAL)** + **Raven TSV** + **Tethys XML (ITIS)** + **`rust_xlsxwriter`** + **Zero-Font PDF 1.4** + **Reproducibility Pack `.zip`** | Flat CSV-only, external DBs, LaTeX | Crash-safe ACID SQLite with deployment-grouped AI splits, 100% round-trip Raven Pro TSV, NOAA/SDSU Tethys XML, multi-sheet `.xlsx`, pure-Rust PDF 1.4, and 1-click archival `.zip` bundles containing session metadata, tables, verification certificate, and **65** CrossRef-verified BibTeX references. |

---

## 2. 11-Crate Modular Rust Workspace

| Crate | Primary Responsibility |
| :--- | :--- |
| `soniclet-core` | Typed byte-offset errors (`SonicletError`), `DiagnosticLog`, ISO 18405/1683 & Triton `.tf` physics, `VirtualTimeline`, embedded `gold_standard_provenance.json` |
| `soniclet-io` | Magic-byte container sniffer, 64-bit paged WAV/RF64/XWAV/XFLAC/LTSA v3/v4/LTSA64, SoundTrap `.sud` & HARP `.hrp` readers, `Symphonia` universal & in-memory reader |
| `soniclet-dsp` | `f64` STFT/Welch/LTSA/Mel, zero-phase FIR & SOS `filtfilt`, Spectral Gating / Wiener Denoise, Morlet CWT Wavelet & Cepstrogram, Soundscape L₅–L₉₅, MANTA Hybrid Millidecades, Decimator, ACI..NDSI |
| `soniclet-cache` | Dynamic user-configurable RAM manager (`sysinfo` on Desktop, safe 512 MB on WASM), `ByteBoundedLru`, `WaveformMipmap`, Halo-Padded Overlap-Save Pager |
| `soniclet-detect` | BLED, 2D ZNCC XCorr, SPICE, Ship, Airgun, FinWhale 20 Hz, PAMGuard Click/CTI/CW/Whistle/GPL/TDOA, **ROCCA 50-Feature RF**, **Snapping-Shrimp Impulse Veto**, **Sperm Whale Cepstral IPI**, **Fish Chorus**, **Multi-Pair 2D TDOA Localization & Delay-and-Sum Beamforming**, VAD |
| `soniclet-store` | Bundled SQLite WAL, Raven TSV, Tethys XML (ITIS), ImageSet PNG, Audacity, CSV, JSON, Excel `.xlsx`, Zero-Font PDF 1.4, 1-Click Journal Reproducibility Pack `.zip` |
| `soniclet-audio` | Cross-platform `cpal` (Desktop) & Web Audio API (`wasm32`) playback with Speed Scaling (`0.05x–20x`), Heterodyne Mixer, `A/B` Bypass, and live mic/hydrophone capture |
| `soniclet-ai` | Pure-Rust `tract-onnx`, BirdNET Geo-Filter, Agile MLP & 2D CNN trainers, zero-dep ONNX IR v7 serializer, PAMGuard DL & Visual Flowchart DAG engine |
| `soniclet-cli` | Multi-core headless CLI (`soniclet`) + `soniclet verify` 10-check metrology self-test + full validation suite |
| `soniclet-desktop` | Tauri v2 native desktop shell (`Soniclet`), IPC binary tile streaming, native OS file dialogs, multi-monitor pop-out windows, crash logging (`soniclet_logs/`) |
| `soniclet-wasm` | `wasm-bindgen` / `wasm-pack` WebAssembly engine compiled to `ui/public/wasm/` powering the live GitHub Pages app with zero install |

---

## 3. Desktop (Tauri v2) vs. Browser (`soniclet-wasm`) Trade-Offs

| Subsystem | Native Desktop (`Soniclet` / Tauri v2) | Live Web App (`soniclet-wasm` / GitHub Pages) |
| :--- | :--- | :--- |
| **UI & GPU Shader** | Identical React 19 + WebGL2 `R32F` shader + React Flow (`ui/dist` embedded at compile time) | Identical React 19 + WebGL2 `R32F` shader + React Flow served statically |
| **Audio Ingestion** | 64-bit paged disk streaming (`> 4 GB` RF64 / XWAV / XFLAC / `.sud` / `.hrp` / LTSA) | In-memory `UniversalAudioSource::from_bytes` + Drag & Drop + lazy-fetched real demo clips |
| **Parallelism** | Multi-core `rayon` work-stealing thread pool | Seamless single-threaded iterator fallback (`#[cfg(target_arch = "wasm32")]`) |
| **Audio Playback** | Low-latency native `cpal` DAC + live mic/hydrophone capture | **Web Audio API** (`0.1x–10x` speed scaling, heterodyne, `A/B` bypass) |
| **Windowing** | Multi-monitor detached OS pop-out windows via Tauri v2 `WebviewWindow` | Single-tab responsive layout with full Command Palette (`Ctrl+K`) |
| **Memory & Persistence** | `sysinfo` auto-RAM (`512 MB–32 GB`) + bundled SQLite WAL + Excel/PDF/PNG/Tethys/Decimate WAV | Safe 512 MB browser budget (~2 GB tab cap) + instant browser Blob downloads |

---

## 4. Complete Registry of Known Limitations & Engineering Mitigations

| # | Limitation | Root Cause | Concrete Engineering Mitigation in Soniclet v1.0.0 |
| :- | :--- | :--- | :--- |
| **1** | **BirdNET cannot detect ultrasonic calls (>24 kHz)** (dolphins, porpoises, beaked whales, bats) or infrasound (<50 Hz). | BirdNET resamples input to 48 kHz (0–15 kHz band) in 3 s windows. | Native **Custom 2D Spectrogram CNN**, **ROCCA 50-Feature RF**, and **SPICE Click Detector** support arbitrary sample rates from 10 Hz blue whales up to 500+ kHz odontocetes/bats. |
| **2** | **Arabian Sea / Indian Ocean species lack large public pre-trained ML benchmarks compared to North Atlantic / Pacific corpora.** | Global bioacoustic ML weights (BirdNET, NOAA DCLDE) are heavily skewed toward temperate Northern Hemisphere species. | Soniclet ships curated **Arabian Sea & Indian Ocean** species presets (`Sousa plumbea`, `Tursiops aduncus`, `Neophocaena phocaenoides`, Arabian Sea Humpback, Sri Lankan Blue Whale) paired with **Snapping-Shrimp Veto**, **ROCCA** interpretable 50-feature RF, and in-app **Agile Few-Shot MLP / 2D CNN** training so regional teams can build site-specific classifiers from small local label sets. |
| **3** | **In-app CPU/Rayon CNN training is slower than NVIDIA A100/RTX GPUs for >10,000-clip deep ResNets.** | Pure-Rust `tract-onnx` + Rayon prioritizes 100% zero-DLL cross-platform reliability over proprietary CUDA kernels. | **Agile Few-Shot MLP** trains in `< 250 ms` on CPU, and **1-Click PyTorch Cloud/HPC Recipe Export** scales large datasets onto Colab/HPC GPUs with seamless `.onnx` re-import. |
| **4** | **Lossy audio formats (MP3, AAC, OGG, Opus) cannot produce publication-valid absolute ISO 18405 SPL.** | Perceptual compression strips masked energy and discards raw ADC bit-depth scaling. | Magic-byte container sniffer sets `calibration_reliable = false` and emits an explicit **Lossy Calibration Integrity Warning** across UI, Diagnostics Drawer, Excel, and PDF exports. |
| **5** | **WebAssembly browser memory cap (~2 GB linear heap).** | Browser sandbox prohibits arbitrary 64-bit disk streaming beyond tab limits. | Native Desktop (`Soniclet`) and CLI (`soniclet`) stream 50+ GB `RF64`/`.x.wav` archives with user-configurable RAM caches up to `32 GB`. |
| **6** | **GPU spectrogram display tiles store `f32` (`9.388e-07 dB` residual vs. `f64`).** | WebGL2 `R32F` textures optimize GPU bandwidth using 32-bit floats. | All numerical exports, Welch PSD, ISO 18405 SPL/SEL, and filter chains compute strictly in IEEE 754 `f64`. |
| **7** | **Ecoacoustic `BI` magnitude differs from `scikit-maad`.** | Soniclet integrates Parseval-calibrated `f64` PSD spectra (`dB`-scaled), whereas `scikit-maad` integrates unnormalized amplitude spectrograms with fixed `-50 dB` thresholds. | Documented transparently in all validation reports and tooltips; directional ecological ranking agrees across all 3 real forest soundscapes. |
| **8** | **Exotic legacy/video containers (`.wma`, `.amr`, `.mov`, `.avi`) are outside pure-Rust `Symphonia`.** | Proprietary/patent-encumbered legacy codecs. | Standalone Windows packaging (`scripts/package_windows_standalone.ps1`) supports an optional sidecar `ffmpeg` binary (`bin/ffmpeg.exe`). |
| **9** | **Legacy Triton `.ltsa` v4 overflows past 4 GB or 65,535 raw files.** | Scripps v4 binary header uses `uint32` offsets and `uint16` raw-file counters. | `LtsaFile::write_v4` performs pre-flight overflow checks and guides users to Soniclet's 64-bit lossless **`.ltsa64`** format. |
| **10** | **Unsigned Windows `.exe` / macOS `.app` lab builds trigger SmartScreen / Gatekeeper prompts.** | Institutional EV Code Signing & Apple Notarization require paid certificates. | CI release workflows include signing hooks, and `docs/Quick_Start.md` documents 2-click first-run verification. |
