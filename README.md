<p align="center">
  <img src="assets/logo.svg" width="112" alt="AquaSonic Logo"/>
</p>

<h1 align="center">AquaSonic v1.0.0 (2027)</h1>

<p align="center">
  <strong>Cross-Platform, MATLAB-Independent Native Rust Bioacoustics &amp; Marine Passive Acoustic Monitoring (PAM) Workstation</strong><br/>
  <em>Windows (<code>x86_64</code>) • macOS (Universal Apple Silicon + Intel) • Linux (<code>x86_64</code>) • Live WebAssembly App</em>
</p>

<p align="center">
  <a href="https://github.com/Alphalite07/AquaSonic/actions/workflows/ci.yml"><img src="https://github.com/Alphalite07/AquaSonic/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://alphalite07.github.io/AquaSonic/"><img src="https://img.shields.io/badge/Live%20Web%20Demo-GitHub%20Pages-0ea5e9?logo=webassembly&logoColor=white" alt="Live Web Demo"/></a>
  <a href="https://github.com/Alphalite07/AquaSonic/releases"><img src="https://img.shields.io/badge/release-v1.0.0%20(2027)-0284c7.svg" alt="Release v1.0.0"/></a>
  <a href="https://doi.org/10.5281/zenodo.25562296"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25562296.svg" alt="Zenodo DOI"/></a>
  <a href="https://orcid.org/0009-0009-1770-7700"><img src="https://img.shields.io/badge/ORCID-0009--0009--1770--7700-A6CE39.svg?logo=orcid&logoColor=white" alt="ORCID"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-22c55e.svg" alt="MIT License"/></a>
</p>

<p align="center">
  <a href="https://alphalite07.github.io/AquaSonic/"><strong>🌐 Try Live in Browser (GitHub Pages)</strong></a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="https://github.com/Alphalite07/AquaSonic/releases"><strong>⬇️ Download Standalone (Win / macOS / Linux)</strong></a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="docs/AquaSonic_v1.0.0_Complete_Tutorial.pdf"><strong>📘 Complete Colleague Tutorial (PDF)</strong></a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="docs/AquaSonic_v1.0.0_Verification_Dossier.pdf"><strong>🛡️ Verification Dossier (PDF)</strong></a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="docs/AquaSonic_v1.0.0_Engineering_Chronicle.pdf"><strong>🏛️ Engineering Chronicle (PDF)</strong></a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="docs/REFERENCES.bib"><strong>📚 Full BibTeX (.bib)</strong></a>
</p>

---

**AquaSonic** is a standalone desktop, WebAssembly, and multi-core CLI bioacoustics workstation written natively in **Rust**. It unifies the proven workflows and verified `f64` physics of **Scripps Triton**, **Cornell Raven Pro / BirdNET**, **PAMGuard**, and **Sonic Visualiser** into one fast, crash-transparent application with **zero MATLAB**, **zero MATLAB Runtime (MCR)**, **zero Python setup**, and **zero CUDA headaches**.

---

## Visual Tour (Real NOAA DCLDE & Bioacoustics Recordings)

<p align="center">
  <img src="assets/screenshots/hero_studio_pro.png" width="96%" alt="AquaSonic v1.0.0 Studio Pro on real NOAA DCLDE 2027 Cape Cod Bay marine audio"/>
  <br/><em><strong>Studio Pro</strong> running on real NOAA DCLDE 2027 Cape Cod Bay marine audio with live BLED detections, minimap scrubber, and Selection Table.</em>
</p>

| Triton 4-Panel (`LTSA ↔ Spec ↔ Waveform ↔ PSD`) | Gouraud-Shaded 3D Surface Spectrogram |
| :---: | :---: |
| ![Triton 4-Panel](assets/screenshots/triton_4panel.png) | ![3D Surface Spectrogram](assets/screenshots/surface_3d.png) |
| **PAMGuard-Style Visual Model Flowchart DAG** | **LabelVis Click QA (`MSN`/`MSP` + ICI)** |
| ![Visual Model Flowchart](assets/screenshots/flowchart_builder.png) | ![LabelVis Click QA](assets/screenshots/labelvis_click_qa.png) |
| **PAMGuard Stereo Bearing-Time (DCLDE 2027 FLAC)** | **AI Studio (ONNX, Agile MLP, 2D CNN & PCA)** |
| ![PAMGuard Bearing-Time](assets/screenshots/pamguard_bearing_time.png) | ![AI Studio](assets/screenshots/ai_studio.png) |
| **Gold-Standard Validation Hub & Live Self-Test (8/8 PASS)** | **Embedded Searchable User Guide & 1-Click PDFs** |
| ![Gold-Standard Hub](assets/screenshots/gold_standard_hub.png) | ![In-App User Guide](assets/screenshots/in_app_user_guide.png) |

<p align="center">
  <img src="assets/screenshots/themes_and_multiwindow.png" width="90%" alt="4 Studio Themes Showcase"/>
  <br/><em><strong>4 Studio Themes</strong> (Obsidian Studio, Triton Deep Ocean, Raven Daylight, Ship Bridge Night-Watch) + native multi-monitor OS pop-out windows on Desktop.</em>
</p>

---

## Why AquaSonic?

1. **Zero Silent Errors:** Built-in **Diagnostics & Error Console**, byte-offset typed errors, **Audio File Health Inspector**, persistent crash logs (`aquasonic_logs/crash-*.log`), global panic modal dialogs, and startup crash-recovery checks.
2. **Universal Audio Ingestion (Any Format, Any Filename):** Magic-byte container sniffing—never trusts extensions, never crashes on spaces/Unicode/symbols, and emits explicit **Lossy Calibration Integrity Warnings** for `.mp3`/`.ogg`/`.m4a`.
3. **User-Configurable High-RAM Caching:** Auto-detects physical RAM (`512 MB → 32 GB` on Desktop; safe `512 MB` budget on WebAssembly) so multi-hour recordings stay hot in RAM while 50+ GB archives stream cleanly.
4. **True Multi-Window OS Pop-Outs, Pro Studio Ergonomics & Native Icons:** Switch between 13 interfaces (`Studio Pro`, `Triton 4-Panel`, `Raven Pro`, `PAMGuard`, `LabelVis Click QA`, `Soundscape / FinWhale`, `Model Flowchart`, `AI Studio`, `3D Surface`, `Live Mic / Hydrophone`, `File Inspector`, **`Gold Standard & Proof`**, and **`User Guide & Help`**), detach panels onto secondary monitors on Desktop, use the **Harmonic Cursor (`1x–5x`)**, **Right-Click Context Menus**, **`?`/`F1` Keyboard Shortcuts**, **Live Rust Speedometer**, and native Windows `.ico` / macOS `.icns` application icons with crisp OFL `Inter` + `JetBrains Mono` typography.
5. **1-Click Journal Reproducibility Pack (`.zip`) & Live Self-Verification:** Click **`▶ Run Live Gold-Standard Self-Verification`** inside the GUI (Desktop or Browser!) or run **`aquasonic verify --pdf cert.pdf --json cert.json --bib refs.bib`** in any terminal to prove 8/8 physics, calibration, zero-phase filter, TDOA bearing, click/DAG, and ONNX parity checks live on your machine—and export a **1-Click Journal Reproducibility Pack (`.zip`)** bundling session parameters, detection tables, PDF 1.4 Verification Certificate, and `REFERENCES.bib`.

---

## Real-World Quantitative Validation Summary

All metrics below were produced by running AquaSonic v1.0.0 on **12 real open-access audio recordings** (plus real Scripps HARP `.tf` calibration files and NOAA SanctSound references, across **20 quantitative benchmarks**, **69 passing workspace tests**, and **56 categorized BibTeX references**) via [`scripts/fetch_validation_data.py`](scripts/fetch_validation_data.py) and cross-validated independently via [`scripts/validate_physics_and_detectors.py`](scripts/validate_physics_and_detectors.py). See full tables in **[docs/VALIDATION_AND_REFERENCES.md](docs/VALIDATION_AND_REFERENCES.md)**.

| Benchmark Domain | Independent Reference | Measured Agreement / Result |
| :--- | :--- | :--- |
| **Welch PSD (Triton `hanning(1024)` + raw ADC)** | `scipy.signal.welch` + MATLAB `hanning(N)` | **`7.105e-15 dB`** max error (`1.614e-15 dB` RMS) |
| **Welch PSD + Real Scripps HARP `.tf` (`646_110729_A_HARP.tf`)** | `scipy.signal.welch` + `numpy.interp` | **`1.421e-14 dB`** max error |
| **Spectrogram Tile (`f32` GPU storage)** | `scipy.signal.spectrogram` (`f64`) | **`9.388e-07 dB`** max error |
| **ISO 18405 `SPL_rms` / `SPL_peak` / `SPL_pk-pk` / `SEL`** | Exact ISO 18405:2017 definitions | **`5.059e-12 dB`** max error |
| **Zero-Phase FIR `filtfilt` & Butterworth `sosfiltfilt`** | `scipy.signal.filtfilt` / `sosfiltfilt` | **`3.439e-16`** / **`1.488e-16`** rel RMS diff |
| **Ecoacoustic Indices (`ADI`, `AEI`, `NDSI`)** | `scikit-maad` on real forest soundscapes | `ADI: 1.858 vs 1.858`, `AEI: 0.504 vs 0.504`, `NDSI: 0.999 vs 0.998` |
| **6-Class AI Studio & `.onnx` Parity (Agile MLP & 2D CNN)** | Python `onnxruntime` (CPUExecutionProvider) | MLP **`87.5%`** (`F1 0.875`, `AUC 0.967`, ONNX **`1.565e-07`**); CNN **`93.1%`** (`F1 0.931`, `AUC 1.000`, ONNX **`5.960e-08`**); Held-Out Sim **`100.0%`** (`cos = 0.9897`) |
| **Native Rust vs. Python/SciPy Speed & Peak RAM** | Isolated subprocess median of 5 runs (`psutil`) | **`5.7×–25.5×` faster** (`5.69×–25.51×`) & **`3.7×–4.9×` less Peak RAM** (`3.72×–4.87×`) |
| **Real-Data Detectors & Flowchart** | DCLDE 2011 (192 kHz), 2013 (900 s), 2027 (5 ch FLAC) | BLED: `28` events (`124.73 ms`), SPICE: `330` clicks (`10` trains, `1` CW cluster, `13.80 ms`), Flowchart: `8` nodes (`137` clicks, `0` whistles [click-bout excerpt], `26.60 ms`) |
| **All 9 Export Format Groups** | `sqlite3`, `ElementTree`, `zipfile`, `PIL`, round-trip | **9/9 PASS** (SQLite, Raven TSV, Tethys XML, XLSX, PDF 1.4, PNG, LTSA v4/64, XWAV, `.aqflow.json`) |

---

## Visual Scientific Verification Gallery

| Fig 1. Welch PSD & Real Scripps HARP `.tf` Parity (`≤ 1.42e-14 dB`) | Fig 2. Zero-Phase FIR `filtfilt` & Butterworth `sosfiltfilt` (`~1e-16`) |
| :---: | :---: |
| ![Welch PSD & HARP .tf Overlay](assets/validation_charts/fig1_psd_tf_overlay.png) | ![Zero-Phase Filter Comparison](assets/validation_charts/fig2_zerophase_filter_comparison.png) |
| **Fig 3. ISO 18405 Decidecades (20) & MANTA HMS (796 bins)** | **Fig 4. Ecoacoustic Biodiversity Indices (`AquaSonic` vs. `scikit-maad`)** |
| ![Soundscape HMS & Decidecades](assets/validation_charts/fig3_soundscape_hms_decidecade.png) | ![Ecoacoustic Indices Comparison](assets/validation_charts/fig4_ecoacoustic_indices_comparison.png) |
| **Fig 5. 6-Class AI Studio (`87.5%` / `93.1%`), Held-Out Sim & ONNX Parity** | **Fig 6. Native Rust vs. Python Speed (`5.7×–25.5×`) & Peak RAM (`3.7×–4.9×`)** |
| ![AI Benchmark & ONNX Parity](assets/validation_charts/fig5_ai_benchmark_and_onnx_parity.png) | ![Rust vs Python Speed & RAM](assets/validation_charts/fig6_rust_speed_and_ram_benchmark.png) |

---

## Architecture & DSP Pipeline

```mermaid
flowchart LR
    A["Universal Ingestion<br/>(WAV/RF64/XWAV/XFLAC/FLAC/MP3/OGG/LTSA)"] --> B["Bounded RAM Pager<br/>+ Halo Zero-Phase Filter"]
    B --> C["f64 DSP Engine<br/>(STFT, Welch, LTSA, ISO 18405, HMS, ACI..NDSI)"]
    C --> D["Detectors & Remoras<br/>(BLED, ZNCC, SPICE, PAMGuard, GPL, TDOA, Flowchart)"]
    C --> E["AI Studio<br/>(tract-onnx, BirdNET, Agile MLP, 2D CNN, PCA)"]
    D --> F["Unified Selection Table & Exports<br/>(SQLite, Raven TSV, Tethys XML, XLSX, PDF, PNG)"]
    E --> F
```

### 10-Crate Modular Rust Workspace
- `aquasonic-core` — Typed byte-offset errors, `DiagnosticLog`, ISO 18405/1683 & Triton `.tf` physics, `VirtualTimeline`
- `aquasonic-io` — Magic-byte sniffer, 64-bit paged WAV/RF64/XWAV/XFLAC/LTSA v3/v4/LTSA64 + `Symphonia` universal & in-memory reader
- `aquasonic-dsp` — `f64` STFT/Welch/LTSA/Mel, zero-phase FIR & SOS `filtfilt`, Soundscape L₅–L₉₅, Hybrid Millidecades, Decimator, ACI..NDSI
- `aquasonic-cache` — Dynamic user-configurable RAM manager (`sysinfo` on Desktop, safe `512 MB` on WASM), `ByteBoundedLru`, `WaveformMipmap`, Halo Pager
- `aquasonic-detect` — BLED, 2D ZNCC XCorr, SPICE, Ship, Airgun, FinWhale 20 Hz, PAMGuard Click/CTI/CW/Whistle/GPL/TDOA, VAD
- `aquasonic-store` — Bundled SQLite WAL, Raven TSV, Tethys XML (ITIS), ImageSet PNG, Audacity, CSV, JSON, Excel `.xlsx`, Zero-Font PDF 1.4
- `aquasonic-audio` — Cross-platform `cpal` (Desktop) & **Web Audio API** (`wasm32`) playback with Speed Scaling & Heterodyne + live capture
- `aquasonic-ai` — Pure-Rust `tract-onnx`, BirdNET Geo-Filter, Agile MLP & 2D CNN trainers, ONNX writer, PAMGuard DL & Visual Flowchart DAG
- `aquasonic-cli` — Multi-core headless CLI (`aquasonic`) + full torture, parity & real-data validation suite
- `aquasonic-app` — Standalone Studio GUI (`aquasonic-gui`) for Desktop (`wgpu`/`glow`) & Live WebAssembly (`WebGL2`/Trunk)

---

## Documentation & Quick Links
- **[Complete Colleague Tutorial (PDF)](docs/AquaSonic_v1.0.0_Complete_Tutorial.pdf)** • **[Editable Word (.docx)](docs/AquaSonic_v1.0.0_Complete_Tutorial.docx)** • **[Markdown Source](docs/TUTORIAL_AND_COMPLETE_GUIDE.md)**
- **[Gold-Standard Verification Dossier (PDF)](docs/AquaSonic_v1.0.0_Verification_Dossier.pdf)** • **[Markdown Dossier](docs/GOLD_STANDARD_VERIFICATION_DOSSIER.md)** • **[Real-Data Validation Report](docs/VALIDATION_AND_REFERENCES.md)**
- **[Complete Engineering Chronicle & Viva Defense (PDF)](docs/AquaSonic_v1.0.0_Engineering_Chronicle.pdf)** • **[Markdown Chronicle](docs/COMPLETE_ENGINEERING_CHRONICLE.md)**
- **[Complete Bibliography (`REFERENCES.bib` — 56 Entries)](docs/REFERENCES.bib)**
- **[Architecture & Design Decisions (ADR + WASM Trade-Offs)](docs/ARCHITECTURE_AND_DECISIONS.md)**
- **[1-Page Colleague Quick Start](docs/COLLEAGUE_QUICK_START.md)**

---

## References & Acknowledgments

- **Real-World Open-Access Datasets:** DCLDE Challenges & Datasets (2011, 2013, 2015, 2018, 2022, 2027), NOAA NCEI Passive Acoustic Data Collection (2017, DOI [`10.25921/PF0H-SQ72`](https://doi.org/10.25921/PF0H-SQ72), `gs://noaa-passive-bioacoustic`), SanctSound / MANTA, WHOI Watkins Marine Mammal Sound Database, DOSITS, Orcasound, Cornell BirdNET-Analyzer, `scikit-maad`, Xeno-canto.
- **Scientific Standards & Key Literature:** ISO 18405:2017; ISO 1683:2015; IEC 61260-1:2014; Martin et al. (2021) Hybrid Millidecades; Helble et al. (2012) GPL; Pieretti et al. (2011) ACI; Villanueva-Rivera et al. (2011) ADI/AEI; Boelman et al. (2007) BI; Kasten et al. (2012) NDSI; Solsona-Berga et al. (2020) DetEdit; Gillespie et al. (2008) PAMGuard; Wiggins & Hildebrand (2007) Triton/HARP; Kahl et al. (2021) BirdNET.
- **Open-Source Ecosystem & Crates Credited:** `MarineBioAcousticsRC/Triton`, `PAMGuard`, Cornell `Raven` & `BirdNET-Analyzer`, `Sonic Visualiser`, `PyPAM`, `scikit-maad`, `egui`/`eframe`/`wgpu`/`glow`, `Symphonia`, `tract-onnx`, `realfft`, `rayon`, `cpal`, `rusqlite`, `rust_xlsxwriter`, `png`, `sysinfo`, `clap`, `Trunk`.

---

## Citation

If you use **AquaSonic** in your research, publications, or acoustic monitoring workflows, please cite:

> Saravanan, A. (2027). *AquaSonic: A Cross-Platform, MATLAB-Independent Native Rust Bioacoustics and Marine Passive Acoustic Monitoring (PAM) Workstation* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25562296

```bibtex
@software{saravanan2027aquasonic,
  author       = {Saravanan, Anbu},
  title        = {{AquaSonic: A Cross-Platform, MATLAB-Independent Native Rust Bioacoustics and Marine Passive Acoustic Monitoring (PAM) Workstation}},
  version      = {1.0.0},
  year         = {2027},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25562296},
  url          = {https://doi.org/10.5281/zenodo.25562296}
}
```

**Author:** Anbu Saravanan — [ORCID: 0009-0009-1770-7700](https://orcid.org/0009-0009-1770-7700)
