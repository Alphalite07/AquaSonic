# Soniclet v1.0.0 (2027) — Complete Engineering Chronicle & Architectural Defense

**Document Type:** Definitive Engineering Chronicle, Architecture Defense & Showcase Viva Dossier  
**Software:** Soniclet `v1.0.0` (2027) — Cross-Platform Bioacoustics & Marine PAM Workstation  
**Author:** Anbu Saravanan ([ORCID: 0009-0009-1770-7700](https://orcid.org/0009-0009-1770-7700))  
**Zenodo DOI:** [10.5281/zenodo.25562296](https://doi.org/10.5281/zenodo.25562296) • **License:** MIT  
**Repository:** [https://github.com/Alphalite07/Soniclet](https://github.com/Alphalite07/Soniclet) • **Live Web App:** [https://alphalite07.github.io/Soniclet/](https://alphalite07.github.io/Soniclet/)

---

## Chapter 1: Genesis — From AquaSonic Prototype to Soniclet v1.0.0

### 1.1 The Real-World Failure That Started It All
Modern marine and terrestrial bioacoustics laboratories routinely collect **terabytes** of continuous underwater and forest acoustic recordings (from 2 kHz baleen whale moorings to 192–500 kHz odontocete and bat recorders). Yet day-to-day analysis across the discipline remained fragmented across four incompatible legacy ecosystems:

1. **Scripps Triton (`MATLAB` / `Triton-Compiled`):** The gold standard for HARP `.x.wav` / `.ltsa` Long-Term Spectral Averages and `.tf` hydrophone transfer functions—but tied to MATLAB licenses or a ~2 GB MCR where standalone `-e` builds frequently fail silently without stack traces.
2. **PAMGuard (`Java / Swing / JNI`):** Unmatched modular marine PAM detector architecture (click classifiers, CTI, Whistle & Moan, ROCCA, GPL, Stereo Bearing-Time)—but tied to a JVM runtime, GC pauses, and brittle JNI configuration.
3. **Cornell Raven Pro & BirdNET (`Java` / `Python + TensorFlow/PyTorch`):** Intuitive paged spectrogram selection tables and BLED—but Raven disables real-time filtering in paged mode, and BirdNET's fixed 48 kHz / 3 s architecture creates an ultrasonic blind spot above 24 kHz while dragging in Python/CUDA dependencies.
4. **Sonic Visualiser (`C++ / Qt`):** Fast multi-resolution waveform mipmaps—but built primarily for musicology rather than ISO 18405 underwater metrology, HARP `.tf` tables, or Tethys XML.

### 1.2 Evolution: AquaSonic → Soniclet
The project began as an internal Rust prototype originally codenamed **AquaSonic** (an `egui`/`eframe` immediate-mode desktop prototype proving that double-precision `f64` Scripps Triton physics, halo-padded zero-phase filtering, and pure-Rust `tract-onnx` inference could outperform Python/SciPy by `5.7×–25.5×`).

As the platform matured into a full marine and terrestrial bioacoustics workstation—adding **Tauri v2 + React 19 + WebGL2 + React Flow**, **Arabian Sea & Indian Ocean** species presets, **ROCCA** 50-feature Random Forest whistle classification, **Snapping-Shrimp Impulse Veto**, **Sperm Whale Cepstral IPI**, **Fish Chorus**, **Multi-Pair 2D TDOA Localization**, **Wiener Denoise**, **Morlet Wavelet / Cepstrogram**, **24h Diel Activity**, and **SoundTrap `.sud` / HARP `.hrp`** ingestion—the project was formally rebranded and unified as **Soniclet v1.0.0 (2027)** (`https://github.com/Alphalite07/Soniclet`, `https://alphalite07.github.io/Soniclet/`).

---

## Chapter 2: Architectural Defense — Why Tauri v2 + React 19 + WebGL2 + React Flow & 11 Rust Crates?

### 2.1 Why Tauri v2 + React 19 + Tailwind + WebGL2 + React Flow Instead of Electron, Qt, or Staying on `egui`?
This was the single highest-impact architectural upgrade between the early prototype and **Soniclet v1.0.0**:

| Candidate UI Stack | Strengths | Why Rejected / Outgrown | Why **Tauri v2 + React 19 + WebGL2 + React Flow** Won |
| :--- | :--- | :--- | :--- |
| **Electron** | Mature web ecosystem | Ships a `>150 MB` Chromium runtime, `300+ MB` idle RAM, and heavy JSON IPC serialization. | Tauri v2 uses the lightweight native OS WebView (`~15–35 MB` package) while streaming raw binary `Float32Array` spectrogram tiles (48-byte header) directly from Rust into WebGL2 `R32F` textures. |
| **Qt6 / C++** | Native widgets | Heavy C++ SDK, LGPL/commercial licensing hurdles, fragmented CMake cross-builds, no unified web target. | Zero C++ UI build chain; one single `ui/` TypeScript codebase compiles cleanly for Windows, macOS Universal, Linux, **and** GitHub Pages WebAssembly (`soniclet-wasm`). |
| **Staying on `egui`** | Pure Rust, fast prototyping | Immediate-mode layout struggles with crisp accessible DOM tables, native text selection, `Ctrl+K` Command Palette ergonomics, complex multi-port node-graph UX, and responsive publication-grade visual polish. | **React 19 + Tailwind CSS** delivers studio-grade typography (`Inter` + `JetBrains Mono`), WCAG keyboard navigation, `Ctrl+K` Command Palette, and **React Flow** node-graph editing—while **WebGL2 `R32F` fragment shaders** render colormaps, dB contrast, brightness, and log-frequency warping at 120 FPS with **zero FFT recomputation**! |

### 2.2 Why Each New v1.0.0 Scientific Capability Was Engineered
1. **ROCCA 50-Feature Random Forest (`soniclet-detect/src/rocca.rs`):** Sympatric coastal delphinids (e.g., *Sousa plumbea* vs. *Tursiops aduncus*) overlap heavily in gross frequency band. Implementing all 50 Oswald et al. (2007) contour features with deterministic Random Forest encounter-level voting brings PAMGuard's gold-standard whistle classifier natively into Rust.
2. **Snapping-Shrimp Impulse Veto (`soniclet-detect/src/veto.rs`):** Shallow tropical waters (<30 m) in the Arabian Sea and Indian Ocean are dominated by broadband *Alpheus*/*Synalpheus* snapping-shrimp clicks that blind standard energy detectors. Kurtosis + Teager-Kaiser impulse masking suppresses broadband transients cleanly before tonal tracking.
3. **Arabian Sea & Indian Ocean Species Presets:** Global bioacoustic software defaults almost exclusively to North Atlantic/Pacific species. Curated regional presets auto-configure sample rate, NFFT, frequency bounds, Shrimp Veto, and detector chains in one click for *Sousa plumbea*, *Tursiops aduncus*, *Neophocaena phocaenoides*, Endangered Arabian Sea Humpback Whales, Sri Lankan Blue Whales, Sperm Whales, and Coastal Fish Choruses.
4. **Sperm Whale Cepstral IPI (`soniclet-detect/src/sperm_ipi.rs`):** Ensemble power-cepstrum Inter-Pulse Interval estimation converts `2–9 ms` multi-pulse click reflections into acoustic body-length estimates (Gordon 1991; Growcott et al. 2011) directly inside Click QA.
5. **Fish Chorus Detector (`soniclet-detect/src/fish.rs`) & 24h Diel Activity:** Quantifies nocturnal/crepuscular fish spawning choruses (`100–2,000 Hz`) and visualizes diel vocalization cycles across multi-day moorings.
6. **Multi-Pair 2D TDOA Localization & Delay-and-Sum Beamforming (`soniclet-detect/src/localize.rs`):** Extends single-pair stereo bearings to full 2D hyperbolic Gauss-Newton localization and steerable spatial beamforming on multi-hydrophone arrays.
7. **Spectral Gating / Wiener Denoise & Morlet Wavelet / Cepstrogram (`soniclet-dsp`):** Stationary noise-floor Wiener smoothing suppresses vessel/generator hum while Morlet CWT scalograms and real cepstrograms resolve short-duration transients and click echoes.
8. **`A/B` Bypass & `Ctrl+K` Command Palette:** Studio-grade DAW ergonomics let bioacousticians verify every filter/denoise/veto stage instantaneously against raw audio and navigate all 9 views and presets at keyboard speed.
9. **SoundTrap `.sud` & HARP `.hrp` Native Ingestion (`soniclet-io`):** Eliminates mandatory third-party conversion utilities before opening raw field deployments from Ocean Instruments SoundTrap and Scripps HARP loggers.

### 2.3 Honest Discussion: Arabian Sea / Indian Ocean Species vs. Global ML Generalization
Global pre-trained bioacoustic neural networks (BirdNET v2.4, Google Perch, NOAA DCLDE models) are trained overwhelmingly on North American, European, and temperate Pacific corpora. Applying them blindly to **Arabian Sea & Indian Ocean** marine soundscapes causes two severe failure modes: (1) **domain shift** from intense tropical snapping-shrimp background noise and dense shipping lanes, and (2) **taxonomic blind spots** for regional endemic vocalizations (e.g., *Sousa plumbea* whistles, Endangered Arabian Sea *Megaptera novaeangliae* song units, and *Neophocaena phocaenoides* 130 kHz NBHF clicks).

Soniclet addresses this honestly rather than pretending a single global checkpoint solves regional ecology: it combines **interpretable physics-based detectors** (Snapping-Shrimp Veto, SPICE NBHF, GPL, ROCCA 50-feature RF) with **zero-leakage in-app Agile Few-Shot MLP & 2D CNN training** so regional researchers can train, validate, and export site-calibrated `.onnx` classifiers directly from their own local deployments.

---

## Chapter 3: Chronological Engineering Log & Real Bugs Solved

| Milestone | Scope | Real Defects Caught & Permanently Fixed |
| :--- | :--- | :--- |
| **Core DSP & Calibration** | `f64` STFT/Welch/LTSA, RIFF/RF64/XWAV/LTSA I/O, ISO 18405 & `.tf` | Caught MATLAB `hanning(N)` endpoint mismatch (`N + 1` vs `N - 1`) and raw ADC scaling offset → implemented explicit **Triton Parity Mode** (`7.105e-15 dB` agreement). |
| **Paged Filtering & Clicks** | Halo-padded `filtfilt`/`sosfiltfilt`, BLED, SPICE, SQLite WAL | Caught edge-ringing transients in naive paged filtering → engineered **Halo-Padded Overlap-Save Paging** (`1.488e-16` SOS parity). Caught SPICE false triggers on digital-zero silence → added dead-silence RMS guard. |
| **AI Studio & ONNX** | `tract-onnx`, BirdNET, Agile MLP, 2D Spec CNN, ONNX IR v7 writer | Fixed random-split temporal leakage ("Clever Hans" effect) → enforced **strict contiguous 70/30 temporal-block splits**. Upgraded full-batch GD to **shuffled mini-batch AdamW**, lifting MLP `65.0% → 87.5%` and CNN `40.0% → 93.1%`. Fixed similarity search to index strictly training embeddings (`100.0%` held-out Top-1, `cos = 0.9897`). |
| **PAMGuard & Visual DAG** | Click/CTI/CW, Whistle & Moan, GPL, Stereo TDOA, Flowchart | Caught Whistle & Moan startup noise-floor overshoot → switched to **median-initialized dual-alpha tracker**. |
| **Tauri v2 + React 19 + WebGL2 Unification** | 11-crate workspace (`soniclet-desktop`, `soniclet-wasm`), React 19 UI, WebGL2 `R32F` shader, React Flow, `Ctrl+K`, `A/B` Bypass | Enforced **Guardrail 4** (building `ui/dist` before `cargo build`/`test` so `tauri::generate_context!()` always embeds fresh assets); fixed WebGL2 `R32F` texture fallback and WASM MIME serving for zero-error browser verification. |
| **Regional Marine Suite & Cavitation Physics** | ROCCA 50-feature RF, `2–200 kHz` Shrimp Cavitation Veto, Excess Kurtosis (κ), Unbiased Median-Welch (`+1.5917 dB`), Dual-Mode Reef Snap-Rate Ecology, Sperm IPI, Fish Chorus, 2D Localization, Wiener Denoise, Wavelet/Cepstrogram, `.sud`/`.hrp` | Verified across **98/98** Rust workspace tests, **10/10** live self-verification checks, **12/12** live 1-to-1 cross-tool proofs, **69** CrossRef/DataCite-verified BibTeX entries, and anonymized 96 kHz SoundTrap coastal reef recordings (`< 200 ms` open of 345 MB files; `2.29–9.89 dB` impulsive PSD bias removed). |
| **76-Defect Line-by-Line Completeness Audit** | Every `.ts`/`.tsx` in `ui/src/**`, `soniclet-desktop/src/**`, `soniclet-wasm/src/**` | Replaced every mocked TS view with 1-to-1 Rust Desktop/WASM IPC (byte-identical `engine.rs`), added symmetric CRUD across Flowchart (23 nodes, Delete Node/Wire, Duplicate, Bypass, Undo/Redo), Selection Table (inline edit, filter, sort, import, 7 exports, Undo/Redo), Live Capture & Batch Queue, sanitized `NaN`/`Infinity` JSON outputs, eliminated all silent `catch` swallows, fixed WebGL2 3D Surface GPU buffer disposal, enabled `default = ["custom-protocol"]`, renamed CLI to `soniclet-cli`, and verified all **12/12** high-DPI screenshots including `Daylight` Light Mode & `?` Shortcuts Modal with zero console/HTTP errors. |

---

## Chapter 4: Visual Scientific Verification Benchmarks (All 6 300-DPI Charts)

![Figure 4.1 — Welch PSD & Real Scripps HARP .tf Calibration Overlay (<= 1.421e-14 dB)](../assets/validation_charts/fig1_psd_tf_overlay.png)

![Figure 4.2 — Zero-Phase FIR filtfilt & Butterworth sosfiltfilt Waveform Comparison (~1e-16)](../assets/validation_charts/fig2_zerophase_filter_comparison.png)

![Figure 4.3 — ISO 18405 Soundscape Analysis: IEC 61260-1 Decidecades (20) & MANTA HMS (796 bins)](../assets/validation_charts/fig3_soundscape_hms_decidecade.png)

![Figure 4.4 — Ecoacoustic Biodiversity Indices (ACI, ADI, AEI, NDSI): Soniclet vs. scikit-maad](../assets/validation_charts/fig4_ecoacoustic_indices_comparison.png)

![Figure 4.5 — 6-Class Real Bioacoustic AI Studio Benchmark & ONNX Runtime Parity (< 1.6e-7)](../assets/validation_charts/fig5_ai_benchmark_and_onnx_parity.png)

![Figure 4.6 — Native Rust vs. Python/SciPy Speedup (5.69x–25.51x) & Peak RAM Reduction (3.72x–4.87x)](../assets/validation_charts/fig6_rust_speed_and_ram_benchmark.png)

---

## Chapter 5: Honest Limitations & Engineering Mitigations

| # | Known Limitation / Boundary Condition | Engineering Mitigation in Soniclet v1.0.0 |
| :- | :--- | :--- |
| **1** | **BirdNET cannot detect ultrasonic calls (>24 kHz) or infrasound (<50 Hz).** | Native **2D Spectrogram CNN**, **ROCCA 50-Feature RF**, and **SPICE Click Detector** cover `10 Hz–500+ kHz`. |
| **2** | **Global pre-trained ML checkpoints underperform on Arabian Sea / Indian Ocean species.** | Curated regional presets + **Snapping-Shrimp Veto** + **ROCCA** + in-app **Agile MLP / 2D CNN** training from local labels. |
| **3** | **CPU/Rayon CNN training is slower than datacenter GPUs for >10,000-clip deep ResNets.** | Sub-250 ms Agile Few-Shot MLP on CPU + **1-Click PyTorch Cloud/HPC Recipe Export** with `.onnx` re-import. |
| **4** | **Lossy codecs (MP3/OGG/AAC) cannot yield publication-valid absolute ISO 18405 SPL.** | Magic-byte container sniffer sets `calibration_reliable = false` and emits explicit warnings across UI and exports. |
| **5** | **WebAssembly browser memory cap (~2 GB linear heap).** | Native Tauri v2 Desktop (`Soniclet`) and CLI (`soniclet-cli`) stream 50+ GB archives with configurable RAM caches up to `32 GB`. |
| **6** | **WebGL2 display tiles use `f32` (`9.388e-07 dB` residual vs. `f64`).** | All exported metrics, Welch PSD, ISO 18405 SPL/SEL, and filters compute strictly in IEEE 754 `f64`. |
| **7** | **Ecoacoustic `BI` magnitude differs from `scikit-maad` due to PSD vs. amplitude convention.** | Documented transparently in all reports; directional ecological ranking agrees across all 3 real forest soundscapes. |
| **8** | **Unsigned Windows `.exe` / macOS `.app` lab builds trigger SmartScreen / Gatekeeper prompts.** | Release workflows include signing hooks; `docs/Quick_Start.md` documents 2-click first-run verification. |

---

## Chapter 6: Showcase & Viva Q&A Defense Sheet (18 Tough Questions)

1. **Q: Why did you migrate the UI from `egui` to Tauri v2 + React 19 + WebGL2 + React Flow instead of using Electron or Qt?**  
   *A:* Electron bundles a >150 MB Chromium runtime with 300+ MB idle RAM, Qt6 brings heavy C++ SDK/licensing friction with no unified web target, and immediate-mode `egui` lacked accessible DOM tables, `Ctrl+K` Command Palette ergonomics, and mature node-graph editing. Tauri v2 uses the lightweight native OS WebView, streams binary `Float32Array` tiles directly into WebGL2 `R32F` shaders at 120 FPS with zero FFT recomputation, and runs the **exact same React UI** on GitHub Pages backed by `soniclet-wasm`.

2. **Q: Why build an 11-crate Rust core instead of wrapping Python/SciPy?**  
   *A:* Isolated subprocess benchmarks on real NOAA DCLDE recordings prove Soniclet's Rust core runs **`5.69×–25.51×` faster** while using **`3.72×–4.87×` less Peak RAM** than Python/SciPy—with zero GIL stalls, zero Conda/CUDA breakage, and identical `wasm32` compilation.

3. **Q: How do you prove your spectral math matches Scripps Triton and ISO 18405 rather than just passing your own unit tests?**  
   *A:* An independent Python verification script (`scripts/validate_physics_and_detectors.py`) compares Soniclet directly against `scipy.signal`, exact MATLAB `hanning(N)` equations, and `numpy.interp` on real NOAA Stellwagen Bank audio and an authentic 448-point Scripps HARP `.tf` file (`646_110729_A_HARP.tf`): max residuals are **`7.105e-15 dB`** (Welch PSD), **`1.421e-14 dB`** (HARP `.tf`), and **`5.059e-12 dB`** (ISO 18405 SPL/SEL).

4. **Q: Why does Soniclet include a Snapping-Shrimp Impulse Veto?**  
   *A:* In shallow tropical waters (<30 m) across the Arabian Sea and Indian Ocean, broadband *Alpheus*/*Synalpheus* snapping-shrimp clicks saturate energy detectors and corrupt whistle contours. Soniclet's kurtosis + Teager-Kaiser impulse mask suppresses broadband clicks before tonal tracking while preserving narrowband dolphin whistles—verifiable live via `A/B` Bypass.

5. **Q: Why implement ROCCA 50-feature Random Forest when deep learning CNNs exist?**  
   *A:* For sympatric coastal dolphins (*Sousa plumbea* vs. *Tursiops aduncus*) where labeled regional audio is scarce, ROCCA's 50 interpretable Oswald et al. (2007) contour features generalize far more reliably on small sample sizes than data-hungry CNNs, and provide encounter-level voting directly comparable to PAMGuard literature.

6. **Q: How does Sperm Whale Cepstral IPI estimate whale body length?**  
   *A:* Sperm whale clicks bounce inside the spermaceti organ, creating secondary pulses separated by an Inter-Pulse Interval (`2–9 ms`). Soniclet computes an ensemble power cepstrum across detected clicks to measure IPI accurately and converts it to total body length via the published Gordon (1991) and Growcott et al. (2011) regression equations.

7. **Q: How does Soniclet avoid edge-ringing transients when filtering 50 GB paged files?**  
   *A:* `soniclet-cache` implements **Halo-Padded Overlap-Save Paging**: every visible audio page fetches symmetric guard halos before and after the window, applies double-precision zero-phase `filtfilt` or Butterworth `sosfiltfilt` (`1.488e-16` parity with SciPy), and trims the halo—yielding `0.0`-sample group delay with zero boundary artifacts.

8. **Q: How do you guard against data leakage in the in-app AI Studio?**  
   *A:* Training enforces **strict contiguous 70/30 temporal-block splits** (zero overlapping frames between train and validation) and deployment-grouped SQLite splits. Across 6 real bioacoustic classes (`168` train / `72` val), shuffled mini-batch AdamW reaches **`87.5%`** (Agile MLP, `226.8 ms`) and **`93.1%`** (2D CNN, `1645.1 ms`), while strictly held-out similarity retrieval achieves **`100.0%` Top-1** (`cos = 0.9897`, zero self-matching).

9. **Q: How do we know your custom zero-dependency ONNX IR v7 writer produces valid `.onnx` files?**  
   *A:* Every exported `.onnx` model is executed in two independent runtimes—pure-Rust `tract-onnx` and Microsoft Python `onnxruntime`—matching within **`1.565e-07`** (MLP) and **`5.960e-08`** (2D CNN).

10. **Q: What prevents a user from accidentally publishing absolute dB re 1 µPa from a lossy `.mp3` or `.ogg` recording?**  
    *A:* Soniclet sniffs container magic bytes (never trusting file extensions), automatically sets `calibration_reliable = false`, and displays a prominent **Lossy Calibration Integrity Warning** in the UI, Diagnostics Drawer, Excel workbook, and PDF report.

11. **Q: Why support SoundTrap `.sud` and Scripps HARP `.hrp` natively?**  
    *A:* Field acousticians using Ocean Instruments SoundTrap and Scripps HARP loggers traditionally rely on Windows-only or MATLAB utilities just to unpack raw deployments. Native parsers in `soniclet-io` let researchers inspect and analyze field deployments directly on Windows, macOS, or Linux.

12. **Q: How does Multi-Pair 2D TDOA Localization improve over single-pair Stereo Bearing-Time?**  
    *A:* A single hydrophone pair has left-right bearing ambiguity (`θ = arccos(c · Δt / d)`). With three or more hydrophones, Soniclet's hyperbolic Gauss-Newton solver and delay-and-sum beamformer resolve unambiguous 2D `(x, y)` source positions.

13. **Q: How can a peer reviewer verify Soniclet's physics on their own laptop without installing Python?**  
    *A:* Open **Proof & References** inside Soniclet (Desktop or GitHub Pages) and click **Run Live 10-Check Self-Test**, or run `soniclet-cli verify --pdf cert.pdf --json cert.json --bib refs.bib`. All **10/10** metrology and detector checks execute live on the host hardware and emit a timestamped PDF 1.4 certificate.

14. **Q: Why does CI/Release build `ui/dist` before `cargo test` / `cargo build`?**  
    *A:* Tauri v2's `tauri::generate_context!()` macro validates and embeds `ui/dist` at Rust compile time. Building `ui/dist` first guarantees reproducible single-binary desktop builds with zero stale frontend assets.

15. **Q: What is the 1-Click Journal Reproducibility Pack (`.zip`)?**  
    *A:* It packages the active session DSP/calibration parameters, detection tables (CSV/JSON/Raven TSV), live 10/10 verification certificate, and all **69** CrossRef/DataCite-verified BibTeX references (`REFERENCES.bib`) into one archival `.zip` ready for Zenodo or Dryad deposition.

16. **Q: Why upgrade the Snapping-Shrimp Veto to `2–200 kHz` and add Unbiased Median-Welch (`+1.5917 dB`) instead of using standard Mean-Welch?**  
    *A:* Au & Banks (1998) and Versluis et al. (2000) proved that alpheid cavitation bubbles radiate broadband energy all the way to `200 kHz`, contaminating both `25–80 kHz` dolphin bands and `130 kHz` NBHF porpoise bands while biasing standard Mean-Welch PSD floors upward by `2.29–9.89 dB`. Combining a `2–10 kHz` LF cavitation anchor + precursor-doublet gate with Unbiased Median-Welch (`median / ln(2)`, exact `+1.591747 dB` χ²₂ correction) rejects `≥ 85%` of snapping-shrimp pops, preserves `≥ 90%` of genuine `130 kHz` NBHF porpoise clicks, and stays mathematically unbiased on stationary Gaussian sea noise.

17. **Q: How was Soniclet validated on real tropical coastal reef deployments, and why track Reef Snap-Rate as an ecological metric?**  
    *A:* On anonymized 96 kHz, 345 MB coastal reef SoundTrap recordings spanning dusk crepuscular transitions, Soniclet opens 345 MB files in `< 200 ms` via fast-stride mipmap streaming, flags extreme impulsive cavitation via `2–20 kHz` Excess Kurtosis (κ), removes `2.29–9.89 dB` of impulsive PSD bias, and turns snapping-shrimp activity into a quantitative reef-health biomarker (`snaps/min`, `2–20 kHz` reef SPL, Day/Night dB shift, Dawn/Dusk crepuscular index; Everest et al. 1948; Lillis et al. 2017).

18. **Q: Why did you separate `Soniclet` GUI from `soniclet-cli`, enable `default = ["custom-protocol"]`, and execute a 76-defect line-by-line UI/IPC audit?**  
    *A:* On case-insensitive Windows NTFS and macOS APFS filesystems, a `soniclet` CLI binary overwrote the `Soniclet` GUI binary inside `target/release/`; renaming the CLI to `soniclet-cli` permanently eliminates that collision. Enabling `default = ["custom-protocol"]` in `crates/soniclet-desktop/Cargo.toml` ensures standalone `cargo build --release` binaries always serve embedded `ui/dist` assets rather than failing against a missing `localhost` dev server. Finally, the 76-defect audit eliminated every mocked UI curve and silent `catch` block, synchronized `soniclet-desktop/src/engine.rs` and `soniclet-wasm/src/engine.rs` byte-for-byte, sanitized `NaN`/`Infinity` JSON outputs, fixed WebGL2 3D Surface GPU buffer disposal, and verified symmetric CRUD and `Daylight` Light Mode contrast across all views.

---

## Addendum — Recent Architectural Decisions, Snapping-Shrimp Cavitation Physics & 76-Defect Completeness Audit

### Why Each Key Engineering Decision Was Made (and Why Not the Alternative)
1. **Separating GUI `Soniclet` from CLI `soniclet-cli`:** Keeping both binaries named `Soniclet` and `soniclet` caused silent binary overwrites in `target/release/` on case-insensitive Windows NTFS and macOS APFS filesystems. Renaming the CLI crate binary to `soniclet-cli` (`soniclet-cli.exe` on Windows) guarantees both GUI and CLI coexist cleanly in release archives and CI builds.
2. **Enabling `default = ["custom-protocol"]` in `crates/soniclet-desktop/Cargo.toml`:** Relying solely on `tauri build` to pass `--features custom-protocol` meant plain `cargo build --release -p soniclet-desktop` binaries tried to connect to `http://localhost:1420` and showed a blank connection-refused screen when launched standalone. Making `custom-protocol` a default feature ensures every standalone `Soniclet.exe` embeds and serves `ui/dist` + bundled PDFs out of the box.
3. **Full `2–200 kHz` Cavitation Veto with LF Energy Anchor & Precursor-Doublet Check (Au & Banks 1998, `10.1121/1.423234`; Versluis et al. 2000, `10.1126/science.289.5487.2114`):** Earlier `2–40 kHz` veto bands missed ultrasonic cavitation energy radiating up to `200 kHz`, leaking directly into dolphin (`25–80 kHz`) and Indo-Pacific Finless Porpoise NBHF (`120–145 kHz`) bands. Requiring a simultaneous `2–10 kHz` low-frequency cavitation anchor plus optional `150–400 µs` precursor-doublet detection rejects `≥ 85%` of reef snaps while preserving `≥ 90%` of genuine `130 kHz` NBHF porpoise clicks.
4. **Time-Domain `2–20 kHz` Excess Kurtosis (κ) Advisor & Unbiased Median-Welch (`+1.5917 dB`):** Classical RMS averages hide impulsive cavitation; computing `2–20 kHz` excess kurtosis (`κ = µ₄ / µ₂² − 3`) distinguishes Gaussian ambient sea noise (`κ ≈ 0`) from cavitation-dominated reefs (`κ > 5`) and recommends **Unbiased Median-Welch (`WelchAveraging::RobustMedian`)** in 1 click. Dividing the per-bin sample median of Welch segment periodograms by `ln(2)` (`+1.591747 dB` exact analytical correction for χ²₂ exponential periodograms) stays mathematically unbiased on stationary Gaussian noise while eliminating `2.29–9.89 dB` of impulsive upward bias on anonymized 96 kHz SoundTrap reef recordings (`< 200 ms` open of 345 MB files via fast-stride streaming mipmaps).
5. **Dual-Mode Reef Snap-Rate & Diel Ecology Tracker (Everest, Young & Johnson 1948, `10.1121/1.1906355`; Lillis et al. 2017, `10.1121/1.5012751`):** Turns snapping-shrimp "noise" into a quantitative reef-health biomarker (`snaps/min` time series, `2–20 kHz` reef SPL, Day vs. Night dB shift, Dawn/Dusk crepuscular index) integrated into the 24-Hour Diel Activity view and `soniclet-cli detect --mode reef-snap`.
6. **76-Defect Line-by-Line Zero-Mock Completeness Audit:** Rather than shipping placeholder charts or stubbed controls, every `.ts`/`.tsx` file in `ui/src/**` and every `.rs` file in `crates/soniclet-desktop/src/**` and `crates/soniclet-wasm/src/**` was audited line by line: keeping Desktop and WASM `engine.rs` byte-identical, adding full symmetric CRUD (Flowchart Delete Node/Wire/Duplicate/Bypass/Undo, Selection Table inline edit/filter/sort/play/import/7 exports/Undo, Live Capture Record/Save/Open, Batch Queue 9 ops, Close File, `.tf` unload, `.soniclet.json` workspaces), sanitizing `NaN`/`Infinity` JSON outputs, eliminating silent `catch` swallows, fixing WebGL2 3D Surface GPU buffer leaks, and verifying `Daylight` Light Mode across all views.
7. **Forensic Crash/Reload Elimination, Multi-GB Constant-RAM Streaming & All-19-Detectors Cross-Validation:** Fixed all 6 forensic stability root causes (C1 idempotent `SonicBackend.init()` preventing WASM audio wipe on Flowchart mount; C2 dedicated 2D `<canvas>` spectrogram overlay handling 50,000+ detection boxes with zero DOM lag + 100-row Selection Drawer pagination + bounded undo stack; C3 async `tauri::async_runtime::spawn_blocking` + `AtomicBool` Cancel + crash panic hook; C4 panel-level `PanelErrorBoundary` isolation; C5 `localStorage` session & flowchart reload persistence; C6 visible Soundscape error recovery & live Diel binding). Enforced strict `O(1)` constant-RAM chunked streaming (`1.5M`-frame bounded chunks with 2 s overlap & deduplication) across Desktop, WASM, and `soniclet-cli`, verified 64-bit RF64 `> 4.5 GB` offset arithmetic, and independently cross-validated all **19/19** acoustic detectors (`scripts/validate_all_19_detectors.py`, Figure 7, and Proof Hub Tab 5 with 1-click Live Detector Smoke Test).
8. **Zero-Guesswork 1-to-1 Cross-Tool Differential Parity (LIVE MATLAB R2026b Triton, PAMGuard, Raven/BirdNET, PyPAM & LIVE `scikit-maad 1.5.2`) + Continuous Multi-Hour Streaming Playback:** Replaced static slice playback with a disk-streaming `1.0 MiB` `cpal` ring buffer (`±0.15 s` overlap-halo filter trimming + locked constant gain, verified `65+ s` uninterrupted on 345 MB / 96 kHz SoundTrap audio with zero dropouts) and rolling `8 s` Web Audio scheduler. Ported exact odd/even MATLAB `butter(5, ...)` SOS design (`BP5 1.426e-12 dB`, `LP5 2.154e-13 dB` vs LIVE MATLAB R2026b), exact Frasier (2020) 2-stage Scripps Triton `SPICE-Detector` v1.0 (`F1=1.0000` `428/428` on DCLDE 2011; `F1=0.9959` `121/122` on 96 kHz Coastal Reef vs LIVE MATLAB R2026b Triton `TPWS1.mat`!), pure-Rust MATLAB Level-5 `TPWS1.mat` writer (`scipy.io.loadmat` verified), Unified 2-Tier Pro Config Drawer for every detector, and `soniclet-cli spice-batch` (**98/98** passing Rust workspace tests, **12/12** live 1-to-1 cross-tool parity checks; full ledger in `docs/One_to_One_Cross_Tool_Proof.md`).

![Figure 7 — All 19 Acoustic Detectors Cross-Validated (19/19 PASS) & Native Rust Runtime](../assets/validation_charts/fig7_all_19_detectors_validation.png)

![Figure 8 — 1-to-1 Cross-Tool Differential Proof vs Live MATLAB R2026b Triton, PAMGuard, Raven/BirdNET, PyPAM & scikit-maad 1.5.2](../assets/validation_charts/fig8_one_to_one_cross_tool_proof.png)
