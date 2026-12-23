# AquaSonic

**Cross-Platform, MATLAB-Independent Native Rust Bioacoustics & Marine Passive Acoustic Monitoring (PAM) Workbench**  
*Windows • macOS (Universal Apple Silicon + Intel) • Linux*

AquaSonic unifies the scientific capabilities of **Scripps Triton**, **Cornell Raven Pro / Raven Expedition / Raven Intelligence / BirdNET**, **PAMGuard**, and **Sonic Visualiser** into a single fast, low-RAM, standalone desktop & CLI suite—with **zero MATLAB Runtime**, **zero Python setup**, **built-in AI inference & training**, and **zero silent errors**.

---

## Key Capabilities

* **Universal Audio Ingestion (Any Format, Any Filename):** Magic-byte container sniffing (never trusts file extensions or crashes on arbitrary filenames). Native 64-bit random-access **WAV, RF64 (>4 GB), Scripps XWAV (`harp`), XFLAC, Triton `.ltsa` v3/v4, `.ltsa64`** + pure-Rust **FLAC, MP3, OGG, AAC/M4A, ALAC, AIFF, CAF, MKV/WebM**.
* **Low-RAM Paged Engine:** Streams multi-gigabyte recordings within a bounded ~60–120 MB RAM envelope via multi-resolution waveform mipmaps, byte-bounded LRU caches, and **Halo-Padded Overlap-Save Paged Filtering**.
* **Triton + Raven + 3D Visualizations:** Linked **LTSA ↔ Spectrogram ↔ Waveform ↔ Welch PSD Spectrum**, plus **Mel Spectrogram**, **Log-Frequency Axis**, **Interactive 3D Surface Waterfall**, and 7 instant scientific colormaps (`Viridis`, `Inferno`, `Magma`, `Cividis`, `Grayscale`, `InvGray`, `Triton Jet`).
* **Verified Physics (`f64` Core):** Exact MATLAB Triton `hanning(N)` + raw ADC count + `.tf` transfer function parity **and** modern **ISO 18405 (Water, 1 µPa) / ISO 1683 (Air, 20 µPa)** calibration, zero-phase FIR `filtfilt` & SOS Butterworth `sosfiltfilt`, Decidecade (1/3-octave) bands, and Ecoacoustic Biodiversity Indices (**ACI, ADI, AEI, BI, NDSI**).
* **Classic & Marine Detectors:** Raven **BLED**, **2D Spectrogram Cross-Correlation (`ZNCC`)**, Triton **`SPICE` Impulsive Click Detector** (TKEO + MAD + ICI), Triton **`Ship-Detector`**, and **VAD / Syllable Segmenter**.
* **Built-In AI Studio (`aquasonic-ai`):** Pure-Rust **ONNX Runtime (`tract-onnx`)** for **BirdNET v2.4+** (+ Geo-Temporal Species Range Filter) & custom models, **Raven-Intelligence Agile Few-Shot MLP Trainer**, **Full Custom 2D Spectrogram CNN Trainer** (10 Hz whales to 250 kHz dolphins/bats) with SpecAugment & **ONNX Binary Export**, **Similarity Search**, **2D PCA / K-Means++ Call Clustering**, Active Learning (`Y`/`N`), and 1-click **PyTorch Cloud Recipe Export**.
* **Real-Time Listening (`aquasonic-audio`):** Cross-platform `cpal` playback with **Speed/Time-Expansion (`0.05x–20x`)** for infrasonic whales & ultrasonic dolphins/bats + **Ultrasonic Heterodyne Mixer**.
* **Zero Silent Errors:** Always-visible **Docked Diagnostics & Error Console**, byte-offset typed errors, **Audio File Health Inspector**, persistent crash logs, global panic dialog, and startup crash recovery.
* **Research Exports:** Bundled **SQLite** project DB, **Raven Pro TSV** (export & import), **Audacity Labels**, **CSV**, **JSON**, multi-sheet **Excel (`.xlsx`)**, and zero-font **PDF 1.4 Analysis Reports**.

---

## Quick Start (Build from Source)

```bash
# Run all unit, physics, detector, store, AI ONNX, and torture tests (10 crates)
cargo test --workspace

# Launch the standalone Desktop GUI
cargo run --release -p aquasonic-app

# Run the multi-core headless CLI
cargo run --release -p aquasonic-cli -- inspect path/to/recording.x.wav
cargo run --release -p aquasonic-cli -- metrics path/to/recording.wav --pdf report.pdf --xlsx report.xlsx
cargo run --release -p aquasonic-cli -- ltsa path/to/folder/ -o archive.ltsa64 --tave 5.0