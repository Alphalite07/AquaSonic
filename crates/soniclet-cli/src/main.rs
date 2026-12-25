use soniclet_ai::run_live_gold_standard_self_test;
use soniclet_cache::PagedAudioEngine;
use soniclet_core::{
    find_preset_by_id, list_regional_presets, load_gold_standard_provenance, AcousticMedium,
    CalibrationMode, DiagnosticLog, TransferFunction,
};
use soniclet_detect::{
    compute_reef_snap_ecology, reef_ecology_to_csv, run_bled, run_ship_detector,
    run_spice_batch_detector, run_spice_click_detector, run_vad_segmenter, BledConfig,
    ShipDetectorConfig, SpiceBatchConfig, SpiceClickConfig, SpiceThresholdMode, VadConfig,
    VetoConfig,
};
use soniclet_dsp::{
    compute_decidecade_bands, compute_ecoacoustic_indices, compute_ltsa_columns,
    compute_selection_metrics, compute_spectrogram, compute_trihyb_hms_batch,
    compute_welch_psd_with_mode, export_trihyb_csv, LtsaConfig, SpectrogramConfig, WelchAveraging,
    WindowKind,
};
use soniclet_io::ltsa::Ltsa64Header;
use soniclet_io::{
    sniff_file, ContainerKind, Ltsa64File, LtsaDirectoryEntry, LtsaFile, LtsaHeader,
    UniversalAudioSource,
};
use soniclet_store::{
    export_audacity_labels, export_csv, export_detection_clips, export_excel_xlsx, export_json,
    export_pdf_report, export_raven_tsv, export_references_file, export_tpws_mat,
    export_verification_certificate_json, export_verification_certificate_pdf,
    format_references_bibtex, AnalysisReportBundle, ProjectDatabase, SelectionRecord, TpwsPayload,
};
use chrono::{Datelike, Timelike};
use clap::{Parser, Subcommand, ValueEnum};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

#[derive(Parser)]
#[command(
    name = "soniclet",
    version,
    about = "Soniclet — MATLAB-Independent Multi-Core Bioacoustics & Marine PAM CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum MediumArg {
    Water,
    Air,
}

#[derive(Clone, Copy, ValueEnum)]
enum WelchModeArg {
    Mean,
    Median,
}

#[derive(Clone, Copy, ValueEnum)]
enum DetectMode {
    Bled,
    Click,
    Ship,
    Vad,
    ReefSnap,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect any audio or LTSA file (magic-byte sniffing, HARP/GUANO headers, health report).
    Inspect { file: PathBuf },

    /// Compute multi-core LTSA from a single file or entire folder (BatchLTSA) -> `.ltsa` v4 or `.ltsa64`.
    Ltsa {
        /// Audio file OR directory of audio files.
        input: PathBuf,
        /// Output path ending in `.ltsa` (Triton v4) or `.ltsa64` (lossless 64-bit).
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value_t = 5.0)]
        tave: f64,
        #[arg(long, default_value_t = 1024)]
        nfft: usize,
        #[arg(long, default_value_t = 0)]
        channel: usize,
        #[arg(long)]
        tf: Option<PathBuf>,
    },

    /// Compute ISO 18405 broadband metrics, decidecade bands, and ecoacoustic indices (ACI/ADI/AEI/BI/NDSI).
    Metrics {
        file: PathBuf,
        #[arg(long, default_value_t = 0)]
        channel: usize,
        #[arg(long, default_value_t = 1024)]
        nfft: usize,
        #[arg(long)]
        tf: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = MediumArg::Water)]
        medium: MediumArg,
        /// Welch PSD averaging mode: classical `mean` or unbiased `median` (immune to snapping-shrimp spikes).
        #[arg(long, value_enum, default_value_t = WelchModeArg::Mean)]
        welch_mode: WelchModeArg,
        /// Optional maximum duration in seconds to read from start of file (useful for rapid sweeps on huge files).
        #[arg(long)]
        max_sec: Option<f64>,
        #[arg(long)]
        json: Option<PathBuf>,
        #[arg(long)]
        xlsx: Option<PathBuf>,
        #[arg(long)]
        pdf: Option<PathBuf>,
    },

    /// Run physics detectors (BLED, SPICE Click, Ship, VAD, ReefSnap) and export Raven/Audacity/CSV/SQLite/Excel/PDF.
    Detect {
        file: PathBuf,
        #[arg(long, value_enum)]
        mode: DetectMode,
        #[arg(long, default_value_t = 0)]
        channel: usize,
        /// Optional maximum duration in seconds to read from start of file (useful for rapid sweeps on huge files).
        #[arg(long)]
        max_sec: Option<f64>,
        /// Band low edge; default depends on mode (BLED 500, Click 10000, Ship 20 Hz).
        #[arg(long)]
        low_hz: Option<f64>,
        /// Band high edge; default depends on mode (BLED 4000, Click 90000, Ship 500 Hz).
        #[arg(long)]
        high_hz: Option<f64>,
        /// Threshold: SNR dB for BLED/Ship/VAD; TKEO MAD multiplier for Click.
        /// Defaults: BLED 6, Ship 5, VAD 8 dB; Click multiplier 12.
        #[arg(long)]
        snr_db: Option<f64>,
        /// Rolling background window (s) for BLED/Ship.
        #[arg(long)]
        background_window_sec: Option<f64>,
        /// Minimum event duration (s) for BLED/Ship/VAD.
        #[arg(long)]
        min_duration_sec: Option<f64>,
        #[arg(long, default_value = "DEFAULT_DEPLOY")]
        deployment: String,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        raven: Option<PathBuf>,
        #[arg(long)]
        audacity: Option<PathBuf>,
        #[arg(long)]
        csv: Option<PathBuf>,
        #[arg(long)]
        json: Option<PathBuf>,
        #[arg(long)]
        xlsx: Option<PathBuf>,
        #[arg(long)]
        pdf: Option<PathBuf>,
    },

    /// Run the 10-check live Gold-Standard scientific self-test and optionally export PDF/JSON/BibTeX.
    Verify {
        /// Export a pure-Rust PDF 1.4 Gold-Standard Verification Certificate.
        #[arg(long)]
        pdf: Option<PathBuf>,
        /// Export the structured Verification Certificate as JSON.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Export the complete Soniclet scientific reference library as BibTeX (`.bib`).
        #[arg(long)]
        bib: Option<PathBuf>,
    },

    /// Compute MANTA / TriHyb batch Hybrid Millidecade Spectra (HMS) across a file or folder -> CSV.
    Trihyb {
        /// Audio file OR directory of audio files.
        input: PathBuf,
        /// Output CSV path for TriHyb HMS matrix.
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value_t = 1024)]
        nfft: usize,
        #[arg(long, default_value_t = 0)]
        channel: usize,
        #[arg(long)]
        tf: Option<PathBuf>,
    },

    /// Detect acoustic events and export centered 16-bit PCM WAV clips to a directory.
    Clips {
        file: PathBuf,
        #[arg(short, long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 0)]
        channel: usize,
        #[arg(long, default_value_t = 500.0)]
        low_hz: f64,
        #[arg(long, default_value_t = 4000.0)]
        high_hz: f64,
        #[arg(long, default_value_t = 6.0)]
        snr_db: f64,
        #[arg(long, default_value_t = 0.25)]
        pad_sec: f64,
    },

    /// Run Frasier (2020) 2-Stage Scripps Triton SPICE-Detector Batch v1.0 with optional TPWS1.mat export.
    SpiceBatch {
        /// Audio file to scan (WAV / RF64 / XWAV / FLAC / etc.).
        file: PathBuf,
        #[arg(long, default_value_t = 0)]
        channel: usize,
        /// Optional Scripps HARP `.tf` calibration file for exact dBpp thresholding.
        #[arg(long)]
        tf: Option<PathBuf>,
        /// Optional JSON parameter file (`SpiceBatchConfig`) matching the GUI Save/Load Params schema.
        #[arg(long)]
        params: Option<PathBuf>,
        /// Optional guided detection CSV (`start_sec,end_sec` rows).
        #[arg(long)]
        guided_csv: Option<PathBuf>,
        /// Export pure-Rust MATLAB Level-5 `TPWS1.mat` (`MTT`, `MPP`, `MSN`, `MSP`, `f`).
        #[arg(long)]
        save_tpws: Option<PathBuf>,
        /// Export Raven Pro TSV selection table.
        #[arg(long)]
        raven: Option<PathBuf>,
        /// Export structured JSON summary & click list.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Optional calibrated peak-to-peak threshold in dBpp (enables DbPp mode).
        #[arg(long)]
        dbpp: Option<f64>,
        /// Optional SNR RL threshold in dB (enables SnrDb mode).
        #[arg(long)]
        snr: Option<f64>,
        #[arg(long)]
        low_hz: Option<f64>,
        #[arg(long)]
        high_hz: Option<f64>,
        #[arg(long, default_value_t = false)]
        rm_loners: bool,
        #[arg(long, default_value_t = false)]
        rm_echos: bool,
        #[arg(long)]
        max_sec: Option<f64>,
    },

    /// List literature-backed regional species preset packs (Arabian Sea, NE Pacific, NW Atlantic, Terrestrial).
    Presets {
        /// Optional preset ID to inspect in full detail (e.g. `sousa_plumbea`, `narw_upcall`).
        #[arg(long)]
        id: Option<String>,
        /// Emit machine-readable JSON instead of human-readable table.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let log = DiagnosticLog::new();

    let result = match cli.command {
        Commands::Inspect { file } => cmd_inspect(&file, &log),
        Commands::Ltsa {
            input,
            output,
            tave,
            nfft,
            channel,
            tf,
        } => cmd_ltsa(&input, &output, tave, nfft, channel, tf.as_deref(), &log),
        Commands::Metrics {
            file,
            channel,
            nfft,
            tf,
            medium,
            welch_mode,
            max_sec,
            json,
            xlsx,
            pdf,
        } => cmd_metrics(
            &file,
            channel,
            nfft,
            tf.as_deref(),
            medium,
            welch_mode,
            max_sec,
            json.as_deref(),
            xlsx.as_deref(),
            pdf.as_deref(),
            &log,
        ),
        Commands::Detect {
            file,
            mode,
            channel,
            max_sec,
            low_hz,
            high_hz,
            snr_db,
            background_window_sec,
            min_duration_sec,
            deployment,
            db,
            raven,
            audacity,
            csv,
            json,
            xlsx,
            pdf,
        } => cmd_detect(
            &file,
            mode,
            channel,
            max_sec,
            low_hz,
            high_hz,
            snr_db,
            background_window_sec,
            min_duration_sec,
            &deployment,
            db.as_deref(),
            raven.as_deref(),
            audacity.as_deref(),
            csv.as_deref(),
            json.as_deref(),
            xlsx.as_deref(),
            pdf.as_deref(),
            &log,
        ),
        Commands::Verify { pdf, json, bib } => {
            cmd_verify(pdf.as_deref(), json.as_deref(), bib.as_deref())
        }
        Commands::Trihyb {
            input,
            output,
            nfft,
            channel,
            tf,
        } => cmd_trihyb(&input, &output, nfft, channel, tf.as_deref(), &log),
        Commands::Clips {
            file,
            out_dir,
            channel,
            low_hz,
            high_hz,
            snr_db,
            pad_sec,
        } => cmd_clips(&file, &out_dir, channel, low_hz, high_hz, snr_db, pad_sec, &log),
        Commands::SpiceBatch {
            file,
            channel,
            tf,
            params,
            guided_csv,
            save_tpws,
            raven,
            json,
            dbpp,
            snr,
            low_hz,
            high_hz,
            rm_loners,
            rm_echos,
            max_sec,
        } => cmd_spice_batch(
            &file,
            channel,
            tf.as_deref(),
            params.as_deref(),
            guided_csv.as_deref(),
            save_tpws.as_deref(),
            raven.as_deref(),
            json.as_deref(),
            dbpp,
            snr,
            low_hz,
            high_hz,
            rm_loners,
            rm_echos,
            max_sec,
            &log,
        ),
        Commands::Presets { id, json } => cmd_presets(id.as_deref(), json),
    };

    // Always print Diagnostics Console warnings/errors transparently (zero silent failures!)
    for entry in log.snapshot() {
        if entry.severity != soniclet_core::DiagnosticSeverity::Info {
            eprintln!("{}", entry.format_line());
        }
    }

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("[FATAL] {}", msg);
            ExitCode::FAILURE
        }
    }
}

const CLI_CHUNK_FRAMES: u64 = 1_500_000;

/// Compute total frames to process honoring optional `--max-sec`.
fn bounded_total_frames(src: &UniversalAudioSource, max_sec: Option<f64>) -> u64 {
    match max_sec {
        Some(sec) if sec.is_finite() && sec > 0.0 => {
            let cap = (sec * src.meta.sample_rate as f64).round() as u64;
            cap.min(src.meta.total_frames)
        }
        _ => src.meta.total_frames,
    }
}

/// Stream a channel in O(1) constant RAM (`CLI_CHUNK_FRAMES` ~12 MB) and compute frame-weighted Welch PSD.
fn compute_chunked_welch_psd(
    src: &Arc<UniversalAudioSource>,
    channel: usize,
    total_frames: u64,
    cfg: &SpectrogramConfig,
    cal: &CalibrationMode,
    welch_mode: WelchAveraging,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let fs = src.meta.sample_rate as f64;
    let pager = PagedAudioEngine::with_default_budgets(Arc::clone(src));
    if total_frames <= CLI_CHUNK_FRAMES {
        let samples = pager
            .read_cached_window(channel, 0, total_frames as usize)
            .map_err(|e| e.to_string())?;
        let w = compute_welch_psd_with_mode(&samples, fs, cfg, cal, src.meta.sample_repr, welch_mode)
            .map_err(|e| e.to_string())?;
        return Ok((w.freqs_hz, w.psd_db));
    }
    let mut freqs_hz: Vec<f64> = Vec::new();
    let mut accum_lin: Vec<f64> = Vec::new();
    let mut weight_sum = 0.0_f64;
    let mut cursor = 0u64;
    while cursor < total_frames {
        let take = (total_frames - cursor).min(CLI_CHUNK_FRAMES) as usize;
        if take < cfg.nfft.max(64) {
            break;
        }
        let samples = pager
            .read_cached_window(channel, cursor, take)
            .map_err(|e| e.to_string())?;
        let w = compute_welch_psd_with_mode(&samples, fs, cfg, cal, src.meta.sample_repr, welch_mode)
            .map_err(|e| e.to_string())?;
        if freqs_hz.is_empty() {
            freqs_hz = w.freqs_hz;
            accum_lin = vec![0.0; w.psd_db.len()];
        }
        let wt = take as f64;
        for (acc, &db) in accum_lin.iter_mut().zip(w.psd_db.iter()) {
            *acc += 10.0_f64.powf(db / 10.0) * wt;
        }
        weight_sum += wt;
        cursor += take as u64;
    }
    if weight_sum <= 0.0 {
        return Err("Audio file too short for Welch PSD".into());
    }
    let psd_db = accum_lin
        .into_iter()
        .map(|v| 10.0 * (v / weight_sum).max(1e-300).log10())
        .collect();
    Ok((freqs_hz, psd_db))
}

/// Refuse to overwrite the input file with an output/report.
fn ensure_output_not_input(input: &Path, output: &Path) -> Result<(), String> {
    let same = match (input.canonicalize(), output.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => input == output,
    };
    if same {
        return Err(format!(
            "output '{}' would overwrite input '{}'; choose a different path",
            output.display(),
            input.display()
        ));
    }
    Ok(())
}

fn load_calibration(tf: Option<&Path>, medium: AcousticMedium) -> Result<CalibrationMode, String> {
    match tf {
        Some(p) => {
            let table = TransferFunction::from_file(p).map_err(|e| e.to_string())?;
            Ok(CalibrationMode::TritonTf { tf: table, medium })
        }
        None => Ok(CalibrationMode::Uncalibrated),
    }
}

fn cmd_inspect(file: &Path, log: &DiagnosticLog) -> Result<(), String> {
    let kind = sniff_file(file).map_err(|e| e.to_string())?;
    println!("File:          {}", file.display());
    println!("True Format:   {}", kind.display_name());

    if kind == ContainerKind::Ltsa {
        let ltsa = LtsaFile::read(file).map_err(|e| e.to_string())?;
        println!("LTSA Version:  v{}", ltsa.header.version);
        println!("Sample Rate:   {} Hz", ltsa.header.sample_rate);
        println!(
            "NFFT / dfreq:  {} ({} Hz)",
            ltsa.header.nfft, ltsa.header.dfreq_hz
        );
        println!("tave:          {} s", ltsa.header.tave_sec);
        println!("Raw Files:     {}", ltsa.directory.len());
        return Ok(());
    }
    if kind == ContainerKind::Ltsa64 {
        let ltsa = Ltsa64File::read(file).map_err(|e| e.to_string())?;
        println!("Sample Rate:   {} Hz", ltsa.header.sample_rate);
        println!(
            "NFFT / dfreq:  {} ({:.2} Hz)",
            ltsa.header.nfft, ltsa.header.dfreq_hz
        );
        println!("tave:          {} s", ltsa.header.tave_sec);
        println!("Total Columns: {}", ltsa.header.total_cols);
        return Ok(());
    }

    let src = UniversalAudioSource::open(file, log).map_err(|e| e.to_string())?;
    let health = src.inspect_health().map_err(|e| e.to_string())?;

    println!("Sample Rate:   {} Hz", src.meta.sample_rate);
    println!("Channels:      {}", src.meta.num_channels);
    println!("Bit Depth:     {:?}", src.meta.bits_per_sample);
    println!("Total Frames:  {}", src.meta.total_frames);
    println!("Duration:      {:.3} s", src.meta.duration_sec);
    println!("Sample Repr:   {:?}", src.meta.sample_repr);
    println!("Time Origin:   {:?}", src.meta.time_origin);
    println!("Start UTC:     {:?}", src.meta.start_utc);
    println!("File Size:     {} bytes", health.file_size_bytes);
    println!("Gaps Detected: {}", health.gap_count);
    println!(
        "Reef Impulses: {:.1} Hz (Shrimp Veto recommended: {})",
        health.coastal_reef_impulse_rate_hz, health.recommended_shrimp_veto
    );
    println!(
        "Reef Snap Rate:             {:.1} snaps/min",
        health.snaps_per_min
    );
    println!(
        "Excess Kurtosis (2-20 kHz): {:.2}",
        health.excess_kurtosis_2_20khz
    );
    println!("Vessel Floor:  {:.1} dB", health.vessel_floor_db);
    println!(
        "Calibration:   {}",
        if health.calibration_reliable {
            "Reliable (Lossless)"
        } else {
            "WARNING: Lossy codec (relative dB FS only)"
        }
    );

    if let Some(h) = &src.meta.harp {
        println!(
            "HARP Metadata: Site={}, Exp={}, Inst={}, Depth={} m, Lat={:.4}, Lon={:.4}, RawFiles={}",
            h.site_name,
            h.experiment_name,
            h.instrument_id,
            h.depth_m,
            h.latitude_deg,
            h.longitude_deg,
            h.raw_files.len()
        );
    }
    for n in health.notes {
        println!("  * {}", n);
    }
    Ok(())
}

fn cmd_ltsa(
    input: &Path,
    output: &Path,
    tave: f64,
    nfft: usize,
    channel: usize,
    tf: Option<&Path>,
    log: &DiagnosticLog,
) -> Result<(), String> {
    let ext = output
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext != "ltsa" && ext != "ltsa64" {
        return Err(format!(
            "LTSA output '{}' must end in .ltsa (Triton v4) or .ltsa64 (lossless)",
            output.display()
        ));
    }
    if !tave.is_finite() || tave <= 0.0 {
        return Err(format!("--tave must be finite and > 0, got {}", tave));
    }
    let cal = load_calibration(tf, AcousticMedium::Water)?;
    let files = collect_audio_files(input)?;
    for f in &files {
        ensure_output_not_input(f, output)?;
    }
    if files.is_empty() {
        return Err(format!("No audio files found at '{}'", input.display()));
    }

    let mut all_dir: Vec<LtsaDirectoryEntry> = Vec::new();
    let mut all_i8: Vec<i8> = Vec::new();
    let mut all_f32: Vec<f32> = Vec::new();
    let mut ref_sr: Option<u32> = None;

    for (idx, path) in files.iter().enumerate() {
        let src = Arc::new(UniversalAudioSource::open(path, log).map_err(|e| e.to_string())?);
        let sr = src.meta.sample_rate;
        if let Some(expected) = ref_sr {
            if sr != expected {
                return Err(format!(
                    "Sample rate mismatch in BatchLTSA: '{}' is {} Hz (expected {} Hz)",
                    path.display(),
                    sr,
                    expected
                ));
            }
        } else {
            ref_sr = Some(sr);
        }

        // Stream LTSA in tave-aligned bounded chunks (~1.5M frames = 12 MB f64) so 4-50 GB files run in O(1) RAM!
        let frames_per_col = ((tave * sr as f64).round() as u64).max(nfft as u64);
        let cols_per_chunk = (1_500_000u64 / frames_per_col).max(1);
        let chunk_frames = (cols_per_chunk * frames_per_col) as usize;
        let pager = PagedAudioEngine::with_default_budgets(Arc::clone(&src));
        let mut cursor = 0u64;
        let mut file_cols = 0usize;
        let mut file_nfreq = nfft / 2 + 1;

        while cursor < src.meta.total_frames {
            let to_read = (chunk_frames as u64)
                .min(src.meta.total_frames - cursor) as usize;
            if to_read < nfft || (file_cols > 0 && (to_read as u64) < frames_per_col) {
                break;
            }
            let chunk = pager
                .read_cached_window(channel, cursor, to_read)
                .map_err(|e| e.to_string())?;
            if chunk.len() < nfft {
                break;
            }
            let res = compute_ltsa_columns(
                &chunk,
                sr as f64,
                &LtsaConfig {
                    tave_sec: tave,
                    nfft,
                    window: WindowKind::TritonHanning,
                    detrend_mean: true,
                },
                &cal,
                src.meta.sample_repr,
            )
            .map_err(|e| e.to_string())?;
            file_nfreq = res.nfreq;
            file_cols += res.ntime;
            for &db in &res.data_db_f32 {
                all_i8.push(db.round().clamp(-127.0, 127.0) as i8);
                all_f32.push(db);
            }
            cursor = cursor.saturating_add(chunk.len() as u64);
        }
        let res_ntime = file_cols;
        let _ = file_nfreq;

        let dt = match src.meta.start_utc {
            Some(dt) => dt,
            None => {
                eprintln!(
                    "[WARN] '{}' has no embedded start time; LTSA directory entry uses current UTC (not recording time)",
                    path.display()
                );
                chrono::Utc::now()
            }
        };
        let fname = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "audio".into());

        all_dir.push(LtsaDirectoryEntry {
            year: (dt.year() - 2000).clamp(0, 255) as u8,
            month: dt.month() as u8,
            day: dt.day() as u8,
            hour: dt.hour() as u8,
            minute: dt.minute() as u8,
            second: dt.second() as u8,
            ticks_ms: (dt.timestamp_subsec_millis()).min(999) as u16,
            byte_loc: 0,
            nave: u32::try_from(res_ntime)
                .map_err(|_| "LTSA column count exceeds u32".to_string())?,
            rfile_id: (idx + 1) as u32,
            filename: fname,
        });
    }

    let sr = ref_sr.ok_or("no audio files were processed")?;
    let nfreq = nfft / 2 + 1;
    let total_cols: u64 = all_dir.iter().map(|d| d.nave as u64).sum();
    let nfft_u32 = u32::try_from(nfft).map_err(|_| format!("--nfft {} is too large", nfft))?;
    let channel_u16 =
        u16::try_from(channel + 1).map_err(|_| format!("channel {} is too large", channel))?;

    if ext == "ltsa64" {
        let ltsa64 = Ltsa64File {
            header: Ltsa64Header {
                tave_sec: tave,
                dfreq_hz: sr as f64 / nfft as f64,
                sample_rate: sr,
                nfft: nfft_u32,
                nfreq: nfreq as u32,
                channel: channel_u16,
                total_cols,
            },
            directory: all_dir,
            data_db_f32: all_f32,
        };
        ltsa64.write(output).map_err(|e| e.to_string())?;
        println!(
            "Wrote lossless LTSA64 ({} cols x {} bins) -> {}",
            total_cols,
            nfreq,
            output.display()
        );
    } else {
        let ltsa_v4 = LtsaFile {
            header: LtsaHeader {
                version: 4,
                dir_start_pos: 65, // 1-based, as Triton writes it
                data_start_pos: 0,
                tave_sec: tave as f32,
                dfreq_hz: (sr as f64 / nfft as f64) as f32,
                sample_rate: sr,
                nfft: nfft_u32,
                nrftot: all_dir.len() as u32,
                nxwav: u16::try_from(files.len()).map_err(|_| {
                    "too many files for Triton .ltsa v4 (nxwav is u16); use .ltsa64".to_string()
                })?,
                channel: u8::try_from(channel_u16).map_err(|_| {
                    "channel too large for Triton .ltsa v4 (u8); use .ltsa64".to_string()
                })?,
            },
            directory: all_dir,
            data_db_i8: all_i8,
        };
        ltsa_v4.write_v4(output).map_err(|e| e.to_string())?;
        println!(
            "Wrote Triton-compatible .ltsa v4 ({} cols x {} bins) -> {}",
            total_cols,
            nfreq,
            output.display()
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_metrics(
    file: &Path,
    channel: usize,
    nfft: usize,
    tf: Option<&Path>,
    medium_arg: MediumArg,
    welch_mode_arg: WelchModeArg,
    max_sec: Option<f64>,
    json_out: Option<&Path>,
    xlsx_out: Option<&Path>,
    pdf_out: Option<&Path>,
    log: &DiagnosticLog,
) -> Result<(), String> {
    let medium = match medium_arg {
        MediumArg::Water => AcousticMedium::Water,
        MediumArg::Air => AcousticMedium::Air,
    };
    let welch_mode = match welch_mode_arg {
        WelchModeArg::Mean => WelchAveraging::Mean,
        WelchModeArg::Median => WelchAveraging::RobustMedian,
    };
    for out in [json_out, xlsx_out, pdf_out].into_iter().flatten() {
        ensure_output_not_input(file, out)?;
    }
    let cal = load_calibration(tf, medium)?;
    let src = Arc::new(UniversalAudioSource::open(file, log).map_err(|e| e.to_string())?);
    let total_frames = bounded_total_frames(&src, max_sec);
    let fs = src.meta.sample_rate as f64;
    let pager = PagedAudioEngine::with_default_budgets(Arc::clone(&src));

    let cfg = SpectrogramConfig {
        nfft,
        overlap_pct: 50.0,
        window: WindowKind::TritonHanning,
        detrend_mean: true,
        window_len: None,
    };
    let (welch_freqs_hz, welch_psd_db) =
        compute_chunked_welch_psd(&src, channel, total_frames, &cfg, &cal, welch_mode)?;
    let df = if welch_freqs_hz.len() > 1 {
        welch_freqs_hz[1] - welch_freqs_hz[0]
    } else {
        1.0
    };
    let welch_integrated_spl_db = 10.0
        * (welch_psd_db
            .iter()
            .map(|&db| 10.0_f64.powf(db / 10.0))
            .sum::<f64>()
            * df)
            .max(1e-300)
            .log10();
    let decidecades = compute_decidecade_bands(&welch_freqs_hz, &welch_psd_db);

    // Bounded O(1) RAM chunked metrics & ecoacoustic summary (exact single-pass for <=1.5M frames)
    let (metrics, eco) = if total_frames <= CLI_CHUNK_FRAMES {
        let samples = pager
            .read_cached_window(channel, 0, total_frames as usize)
            .map_err(|e| e.to_string())?;
        let m = compute_selection_metrics(&samples, fs, &cfg, &cal, src.meta.sample_repr)
            .map_err(|e| e.to_string())?;
        let spec = compute_spectrogram(&samples, fs, &cfg, &cal, src.meta.sample_repr)
            .map_err(|e| e.to_string())?;
        let e = compute_ecoacoustic_indices(&spec, (1000.0, 2000.0), (2000.0, 8000.0), -50.0, 10);
        (m, e)
    } else {
        let mut cursor = 0u64;
        let mut first_metrics = None;
        let mut rms_lin_sum = 0.0_f64;
        let mut peak_db = f64::NEG_INFINITY;
        let mut pk_pk_db = f64::NEG_INFINITY;
        let mut kurt_sum = 0.0_f64;
        let mut aci_sum = 0.0_f64;
        let mut adi_sum = 0.0_f64;
        let mut aei_sum = 0.0_f64;
        let mut bi_sum = 0.0_f64;
        let mut ndsi_sum = 0.0_f64;
        let mut n_chunks = 0.0_f64;
        let mut total_dur = 0.0_f64;
        while cursor < total_frames {
            let take = (total_frames - cursor).min(CLI_CHUNK_FRAMES) as usize;
            if take < cfg.nfft.max(64) {
                break;
            }
            let samples = pager
                .read_cached_window(channel, cursor, take)
                .map_err(|e| e.to_string())?;
            let m = compute_selection_metrics(&samples, fs, &cfg, &cal, src.meta.sample_repr)
                .map_err(|e| e.to_string())?;
            let spec = compute_spectrogram(&samples, fs, &cfg, &cal, src.meta.sample_repr)
                .map_err(|e| e.to_string())?;
            let e = compute_ecoacoustic_indices(&spec, (1000.0, 2000.0), (2000.0, 8000.0), -50.0, 10);
            rms_lin_sum += 10.0_f64.powf(m.spl_rms_db / 10.0) * m.duration_sec;
            peak_db = peak_db.max(m.spl_peak_db);
            pk_pk_db = pk_pk_db.max(m.spl_pk_pk_db);
            kurt_sum += m.excess_kurtosis_2_20khz;
            aci_sum += e.aci;
            adi_sum += e.adi;
            aei_sum += e.aei;
            bi_sum += e.bi;
            ndsi_sum += e.ndsi;
            total_dur += m.duration_sec;
            n_chunks += 1.0;
            if first_metrics.is_none() {
                first_metrics = Some(m);
            }
            cursor += take as u64;
        }
        let mut agg = first_metrics.ok_or_else(|| "Audio too short for metrics".to_string())?;
        agg.duration_sec = total_dur;
        agg.spl_rms_db = 10.0 * (rms_lin_sum / total_dur.max(1e-9)).max(1e-300).log10();
        agg.spl_peak_db = peak_db;
        agg.spl_pk_pk_db = pk_pk_db;
        agg.sel_db = agg.spl_rms_db + 10.0 * total_dur.max(1e-9).log10();
        agg.excess_kurtosis_2_20khz = kurt_sum / n_chunks.max(1.0);
        let eco_avg = soniclet_dsp::EcoacousticIndices {
            aci: aci_sum / n_chunks.max(1.0),
            adi: adi_sum / n_chunks.max(1.0),
            aei: aei_sum / n_chunks.max(1.0),
            bi: bi_sum / n_chunks.max(1.0),
            ndsi: ndsi_sum / n_chunks.max(1.0),
        };
        (agg, eco_avg)
    };

    let unit_label = cal.psd_unit_label(src.meta.sample_repr);
    let welch_mode_label = match welch_mode {
        WelchAveraging::Mean => "Mean (Classical Welch)",
        WelchAveraging::RobustMedian => "RobustMedian (Unbiased median / ln(2))",
    };
    println!("=== Soniclet Acoustic Metrics ({}) ===", unit_label);
    println!("Welch Mode:                 {}", welch_mode_label);
    println!("Analyzed Duration:          {:.2} s", metrics.duration_sec);
    println!("SPL RMS:                    {:.2} dB", metrics.spl_rms_db);
    println!("Welch Integrated SPL:       {:.2} dB", welch_integrated_spl_db);
    println!("SPL Peak (0-pk):            {:.2} dB", metrics.spl_peak_db);
    println!("SPL Peak-to-Peak:           {:.2} dB", metrics.spl_pk_pk_db);
    println!("SEL (1 s ref):              {:.2} dB", metrics.sel_db);
    println!(
        "Excess Kurtosis (2-20 kHz): {:.2}",
        metrics.excess_kurtosis_2_20khz
    );
    println!("Peak Freq:                  {:.1} Hz", metrics.peak_freq_hz);
    println!(
        "Center Freq:                {:.1} Hz (90% BW: {:.1} Hz)",
        metrics.center_freq_hz, metrics.bw_90_hz
    );
    println!(
        "Ecoacoustic:                ACI={:.2}, ADI={:.3}, AEI={:.3}, BI={:.2}, NDSI={:.3}",
        eco.aci, eco.adi, eco.aei, eco.bi, eco.ndsi
    );
    println!("Decidecade Bands:           {} computed", decidecades.len());

    if let Some(p) = json_out {
        let payload = serde_json::json!({
            "file": file.display().to_string(),
            "units": unit_label,
            "welch_mode": welch_mode,
            "welch_integrated_spl_db": welch_integrated_spl_db,
            "metrics": metrics,
            "ecoacoustic_indices": eco,
            "decidecades": decidecades,
        });
        let text = serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("could not serialize metrics JSON: {}", e))?;
        std::fs::write(p, text).map_err(|e| format!("could not write '{}': {}", p.display(), e))?;
    }

    let bundle = AnalysisReportBundle {
        title: "Acoustic Metrics Analysis".into(),
        source_file: file.display().to_string(),
        container_name: src.meta.container.display_name().into(),
        sample_rate: src.meta.sample_rate,
        num_channels: src.meta.num_channels,
        duration_sec: src.meta.duration_sec,
        is_lossy: src.meta.is_lossy,
        unit_label: unit_label.into(),
        overall_metrics: Some(metrics),
        eco_indices: Some(eco),
        decidecades,
        selections: Vec::new(),
    };

    if let Some(p) = xlsx_out {
        export_excel_xlsx(&bundle, p).map_err(|e| e.to_string())?;
        println!("Saved Excel report -> {}", p.display());
    }
    if let Some(p) = pdf_out {
        export_pdf_report(&bundle, p).map_err(|e| e.to_string())?;
        println!("Saved PDF report -> {}", p.display());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_detect(
    file: &Path,
    mode: DetectMode,
    channel: usize,
    max_sec: Option<f64>,
    low_hz: Option<f64>,
    high_hz: Option<f64>,
    snr_db: Option<f64>,
    background_window_sec: Option<f64>,
    min_duration_sec: Option<f64>,
    deployment: &str,
    db_out: Option<&Path>,
    raven_out: Option<&Path>,
    audacity_out: Option<&Path>,
    csv_out: Option<&Path>,
    json_out: Option<&Path>,
    xlsx_out: Option<&Path>,
    pdf_out: Option<&Path>,
    log: &DiagnosticLog,
) -> Result<(), String> {
    // Mode-correct defaults: the previous single 500-4000 Hz / 6 dB default
    // silently crippled Click (needs ~10-90 kHz, multiplier 12) and Ship
    // (20-500 Hz) when the user passed no band/threshold.
    let (def_low, def_high, def_snr) = match mode {
        DetectMode::Bled => (500.0, 4000.0, 6.0),
        DetectMode::Click => (10_000.0, 90_000.0, 12.0),
        DetectMode::Ship => (20.0, 500.0, 5.0),
        DetectMode::Vad => (0.0, 0.0, 8.0),
        DetectMode::ReefSnap => (2_000.0, 20_000.0, 6.0),
    };
    let low_hz = low_hz.unwrap_or(def_low);
    let high_hz = high_hz.unwrap_or(def_high);
    let snr_db = snr_db.unwrap_or(def_snr);
    if !snr_db.is_finite() || snr_db < 0.0 {
        return Err(format!("--snr-db must be finite and >= 0, got {}", snr_db));
    }
    for out in [
        db_out,
        raven_out,
        audacity_out,
        csv_out,
        json_out,
        xlsx_out,
        pdf_out,
    ]
    .into_iter()
    .flatten()
    {
        ensure_output_not_input(file, out)?;
    }
    let src = Arc::new(UniversalAudioSource::open(file, log).map_err(|e| e.to_string())?);
    let total_frames = bounded_total_frames(&src, max_sec);
    let pager = PagedAudioEngine::with_default_budgets(Arc::clone(&src));
    let fs = src.meta.sample_rate as f64;
    let cal = CalibrationMode::Uncalibrated;

    if matches!(mode, DetectMode::ReefSnap) {
        let start_utc_hour = src.meta.start_utc.map(|dt| {
            dt.hour() as f64 + dt.minute() as f64 / 60.0 + dt.second() as f64 / 3600.0
        });
        let win_sec = background_window_sec.unwrap_or(10.0);
        let mut cursor = 0u64;
        let mut all_ts = Vec::new();
        let mut all_rates = Vec::new();
        let mut spl_lin_sum = 0.0_f64;
        let mut kurt_sum = 0.0_f64;
        let mut chunks = 0.0_f64;
        let mut last_eco: Option<soniclet_detect::ReefSnapEcology> = None;
        while cursor < total_frames {
            let take = (total_frames - cursor).min(CLI_CHUNK_FRAMES) as usize;
            if take < 512 {
                break;
            }
            let chunk_offset = cursor as f64 / fs;
            let chunk_utc = start_utc_hour.map(|h| (h + chunk_offset / 3600.0) % 24.0);
            let samples = pager
                .read_cached_window(channel, cursor, take)
                .map_err(|e| e.to_string())?;
            let e = compute_reef_snap_ecology(&samples, fs, chunk_utc, win_sec, &VetoConfig::default());
            for (&t, &r) in e.timestamps_sec.iter().zip(e.snaps_per_min_series.iter()) {
                all_ts.push(t + chunk_offset);
                all_rates.push(r);
            }
            spl_lin_sum += 10.0_f64.powf(e.reef_spl_2_20khz_db / 10.0);
            kurt_sum += e.excess_kurtosis_2_20khz;
            chunks += 1.0;
            last_eco = Some(e);
            cursor += take as u64;
        }
        let mut eco = last_eco.ok_or_else(|| "Audio too short for reef snap ecology".to_string())?;
        if chunks > 1.0 {
            eco.mean_snaps_per_min = if all_rates.is_empty() {
                0.0
            } else {
                all_rates.iter().sum::<f64>() / all_rates.len() as f64
            };
            eco.reef_spl_2_20khz_db = 10.0 * (spl_lin_sum / chunks).max(1e-300).log10();
            eco.excess_kurtosis_2_20khz = kurt_sum / chunks;
            eco.timestamps_sec = all_ts;
            eco.snaps_per_min_series = all_rates;
        }
        println!("=== Soniclet Reef Snap Ecology ({}) ===", file.display());
        println!(
            "Analyzed Duration:          {:.2} s ({} windows @ {:.1} s)",
            total_frames as f64 / fs,
            eco.timestamps_sec.len(),
            win_sec
        );
        println!(
            "Mean Snap Rate:             {:.1} snaps/min",
            eco.mean_snaps_per_min
        );
        println!(
            "Reef SPL (2-20 kHz):        {:.2} dB",
            eco.reef_spl_2_20khz_db
        );
        println!(
            "Excess Kurtosis (2-20 kHz): {:.2}",
            eco.excess_kurtosis_2_20khz
        );
        if let Some(d) = eco.day_db {
            println!("Day SPL (2-20 kHz):         {:.2} dB", d);
        }
        if let Some(n) = eco.night_db {
            println!("Night SPL (2-20 kHz):       {:.2} dB", n);
        }
        println!(
            "Day-Night Shift:            {:.2} dB",
            eco.day_night_shift_db
        );
        println!(
            "Crepuscular Index:          {:.3}",
            eco.crepuscular_index
        );
        if let Some(p) = csv_out {
            let csv = reef_ecology_to_csv(&eco);
            std::fs::write(p, csv)
                .map_err(|e| format!("could not write '{}': {}", p.display(), e))?;
            println!("Saved Reef Ecology CSV -> {}", p.display());
        }
        if let Some(p) = json_out {
            let text = serde_json::to_string_pretty(&eco)
                .map_err(|e| format!("could not serialize reef ecology JSON: {}", e))?;
            std::fs::write(p, text)
                .map_err(|e| format!("could not write '{}': {}", p.display(), e))?;
            println!("Saved Reef Ecology JSON -> {}", p.display());
        }
        return Ok(());
    }

    let overlap_frames = ((2.0 * fs) as u64).min(CLI_CHUNK_FRAMES / 4);
    let step_frames = CLI_CHUNK_FRAMES.saturating_sub(overlap_frames).max(1);
    let mut cursor = 0u64;
    let mut events: Vec<soniclet_detect::DetectionEvent> = Vec::new();
    while cursor < total_frames {
        let take = (total_frames - cursor).min(CLI_CHUNK_FRAMES) as usize;
        if take < 512 {
            break;
        }
        let t_off = cursor as f64 / fs;
        let samples = pager
            .read_cached_window(channel, cursor, take)
            .map_err(|e| e.to_string())?;
        let chunk_events = match mode {
            DetectMode::Bled => {
                let spec = compute_spectrogram(
                    &samples,
                    fs,
                    &SpectrogramConfig::default(),
                    &cal,
                    src.meta.sample_repr,
                )
                .map_err(|e| e.to_string())?;
                run_bled(
                    &spec,
                    &BledConfig {
                        low_freq_hz: low_hz,
                        high_freq_hz: high_hz,
                        snr_threshold_db: snr_db,
                        background_window_sec: background_window_sec
                            .unwrap_or_else(|| BledConfig::default().background_window_sec),
                        min_duration_sec: min_duration_sec
                            .unwrap_or_else(|| BledConfig::default().min_duration_sec),
                        ..Default::default()
                    },
                )
            }
            DetectMode::Click => {
                let clicks = run_spice_click_detector(
                    &samples,
                    fs,
                    &SpiceClickConfig {
                        low_freq_hz: low_hz,
                        high_freq_hz: high_hz,
                        tkeo_mad_multiplier: snr_db,
                        ..Default::default()
                    },
                )
                .map_err(|e| e.to_string())?;
                clicks.into_iter().map(|c| c.event).collect()
            }
            DetectMode::Ship => {
                let ltsa = compute_ltsa_columns(
                    &samples,
                    fs,
                    &LtsaConfig {
                        tave_sec: 5.0,
                        nfft: 1024,
                        window: WindowKind::TritonHanning,
                        detrend_mean: true,
                    },
                    &cal,
                    src.meta.sample_repr,
                )
                .map_err(|e| e.to_string())?;
                run_ship_detector(
                    &ltsa,
                    &ShipDetectorConfig {
                        low_freq_hz: low_hz,
                        high_freq_hz: high_hz,
                        snr_threshold_db: snr_db,
                        background_window_sec: background_window_sec
                            .unwrap_or_else(|| ShipDetectorConfig::default().background_window_sec),
                        min_duration_sec: min_duration_sec
                            .unwrap_or_else(|| ShipDetectorConfig::default().min_duration_sec),
                        ..Default::default()
                    },
                )
            }
            DetectMode::Vad => run_vad_segmenter(
                &samples,
                fs,
                &VadConfig {
                    threshold_db: snr_db,
                    min_duration_sec: min_duration_sec
                        .unwrap_or_else(|| VadConfig::default().min_duration_sec),
                    ..Default::default()
                },
            ),
            DetectMode::ReefSnap => Vec::new(),
        };
        for mut ev in chunk_events {
            ev.start_sec += t_off;
            ev.end_sec += t_off;
            let is_dup = events.iter().rev().take(32).any(|p| {
                p.label == ev.label
                    && (p.start_sec - ev.start_sec).abs() < 0.15
                    && (p.end_sec - ev.end_sec).abs() < 0.25
            });
            if !is_dup {
                events.push(ev);
            }
        }
        if cursor + take as u64 >= total_frames {
            break;
        }
        cursor += step_frames;
    }

    let channel_1based =
        u16::try_from(channel + 1).map_err(|_| format!("channel {} is too large", channel))?;
    let src_name = file.display().to_string();
    let records: Vec<SelectionRecord> = events
        .iter()
        .map(|ev| SelectionRecord::from_detection(deployment, &src_name, channel_1based, ev))
        .collect();

    println!("Detected {} events in '{}'", records.len(), file.display());
    for r in records.iter().take(20) {
        println!(
            "  {:.3}-{:.3} s  {:.0}-{:.0} Hz  {}  conf={:.2}",
            r.begin_time_sec, r.end_time_sec, r.low_freq_hz, r.high_freq_hz, r.label, r.confidence
        );
    }
    if records.len() > 20 {
        println!("  ... and {} more (export to see all)", records.len() - 20);
    }

    if let Some(p) = db_out {
        let mut db = ProjectDatabase::open(p).map_err(|e| e.to_string())?;
        db.insert_batch(&records).map_err(|e| e.to_string())?;
        println!("Saved to SQLite DB -> {}", p.display());
    }
    if let Some(p) = raven_out {
        export_raven_tsv(&records, p).map_err(|e| e.to_string())?;
        println!("Saved Raven TSV -> {}", p.display());
    }
    if let Some(p) = audacity_out {
        export_audacity_labels(&records, p).map_err(|e| e.to_string())?;
        println!("Saved Audacity labels -> {}", p.display());
    }
    if let Some(p) = csv_out {
        export_csv(&records, p).map_err(|e| e.to_string())?;
        println!("Saved CSV -> {}", p.display());
    }
    if let Some(p) = json_out {
        export_json(&records, p).map_err(|e| e.to_string())?;
        println!("Saved JSON -> {}", p.display());
    }

    if xlsx_out.is_some() || pdf_out.is_some() {
        let bundle = AnalysisReportBundle {
            title: "Detection Analysis Report".into(),
            source_file: src_name,
            container_name: src.meta.container.display_name().into(),
            sample_rate: src.meta.sample_rate,
            num_channels: src.meta.num_channels,
            duration_sec: src.meta.duration_sec,
            is_lossy: src.meta.is_lossy,
            unit_label: cal.psd_unit_label(src.meta.sample_repr).into(),
            overall_metrics: None,
            eco_indices: None,
            decidecades: Vec::new(),
            selections: records,
        };
        if let Some(p) = xlsx_out {
            export_excel_xlsx(&bundle, p).map_err(|e| e.to_string())?;
            println!("Saved Excel report -> {}", p.display());
        }
        if let Some(p) = pdf_out {
            export_pdf_report(&bundle, p).map_err(|e| e.to_string())?;
            println!("Saved PDF report -> {}", p.display());
        }
    }
    Ok(())
}

fn cmd_verify(
    pdf_out: Option<&Path>,
    json_out: Option<&Path>,
    bib_out: Option<&Path>,
) -> Result<(), String> {
    let cert = run_live_gold_standard_self_test();

    println!(
        "=== Soniclet v{} — Gold-Standard Scientific Verification ===",
        cert.soniclet_version
    );
    println!(
        "Author:    {} (ORCID: {})",
        cert.author, cert.orcid
    );
    println!("Zenodo:    https://doi.org/{}", cert.zenodo_doi);
    println!("Platform:  {}", cert.platform);
    println!("Timestamp: {}", cert.timestamp_utc);
    println!();
    println!(
        "{:<3} {:<6} {:<22} {:<44} {:<26} {:<24} {:>8}",
        "#", "STATUS", "CATEGORY", "CHECK", "MEASURED", "THRESHOLD", "TIME"
    );
    println!("{}", "-".repeat(139));
    for c in &cert.checks {
        let status = if c.passed { "PASS" } else { "FAIL" };
        println!(
            "{:<3} {:<6} {:<22} {:<44} {:<26} {:<24} {:>6.2}ms",
            c.id,
            status,
            truncate_col(&c.category, 22),
            truncate_col(&c.name, 44),
            truncate_col(&c.measured, 26),
            truncate_col(&c.threshold, 24),
            c.elapsed_ms
        );
    }
    println!("{}", "-".repeat(139));
    println!(
        "RESULT: {} ({}/{} checks passed in {:.2} ms)",
        if cert.all_passed {
            "VERIFIED PASS"
        } else {
            "VERIFICATION FAILED"
        },
        cert.passed_count,
        cert.total_count,
        cert.total_elapsed_ms
    );

    if let Some(p) = pdf_out {
        export_verification_certificate_pdf(&cert, p).map_err(|e| e.to_string())?;
        println!("Saved Verification Certificate PDF -> {}", p.display());
    }
    if let Some(p) = json_out {
        export_verification_certificate_json(&cert, p).map_err(|e| e.to_string())?;
        println!("Saved Verification Certificate JSON -> {}", p.display());
    }
    if let Some(p) = bib_out {
        let prov = load_gold_standard_provenance();
        let bib = format_references_bibtex(&prov.references);
        export_references_file(&bib, p).map_err(|e| e.to_string())?;
        println!(
            "Saved Scientific References BibTeX ({} entries) -> {}",
            prov.references.len(),
            p.display()
        );
    }

    if cert.all_passed {
        Ok(())
    } else {
        Err(format!(
            "Gold-Standard verification failed ({}/{} checks passed)",
            cert.passed_count, cert.total_count
        ))
    }
}

fn truncate_col(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(2)).collect();
        out.push_str("..");
        out
    }
}

fn collect_audio_files(input: &Path) -> Result<Vec<PathBuf>, String> {
    if input.is_file() {
        return Ok(vec![input.to_path_buf()]);
    }
    if input.is_dir() {
        let mut files = Vec::new();
        for entry in std::fs::read_dir(input).map_err(|e| e.to_string())? {
            let p = entry.map_err(|e| e.to_string())?.path();
            if p.is_file() {
                match sniff_file(&p) {
                    Ok(kind)
                        if !matches!(
                            kind,
                            ContainerKind::Unknown | ContainerKind::Ltsa | ContainerKind::Ltsa64
                        ) =>
                    {
                        files.push(p);
                    }
                    Ok(kind) => {
                        eprintln!(
                            "[WARN] skipping '{}' in BatchLTSA: sniffed as {} (not audio)",
                            p.display(),
                            kind.display_name()
                        );
                    }
                    Err(e) => {
                        eprintln!("[WARN] skipping '{}' in BatchLTSA: {}", p.display(), e);
                    }
                }
            }
        }
        files.sort();
        return Ok(files);
    }
    Err(format!("Path does not exist: '{}'", input.display()))
}

fn cmd_trihyb(
    input: &Path,
    output: &Path,
    nfft: usize,
    channel: usize,
    tf: Option<&Path>,
    log: &DiagnosticLog,
) -> Result<(), String> {
    let cal = load_calibration(tf, AcousticMedium::Water)?;
    let files = collect_audio_files(input)?;
    if files.is_empty() {
        return Err(format!("No audio files found at '{}'", input.display()));
    }
    let cfg = SpectrogramConfig {
        nfft,
        overlap_pct: 50.0,
        window: WindowKind::TritonHanning,
        detrend_mean: true,
        window_len: None,
    };
    let mut labeled = Vec::with_capacity(files.len());
    for path in &files {
        ensure_output_not_input(path, output)?;
        let src = Arc::new(UniversalAudioSource::open(path, log).map_err(|e| e.to_string())?);
        let (freqs_hz, psd_db) = compute_chunked_welch_psd(
            &src,
            channel,
            src.meta.total_frames,
            &cfg,
            &cal,
            WelchAveraging::Mean,
        )?;
        let label = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        labeled.push((label, freqs_hz, psd_db));
    }
    let rows = compute_trihyb_hms_batch(&labeled);
    export_trihyb_csv(&rows, output).map_err(|e| e.to_string())?;
    println!(
        "Wrote TriHyb HMS batch CSV ({} files, {} bands) -> {}",
        rows.len(),
        rows.first().map(|r| r.bins.len()).unwrap_or(0),
        output.display()
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_clips(
    file: &Path,
    out_dir: &Path,
    channel: usize,
    low_hz: f64,
    high_hz: f64,
    snr_db: f64,
    pad_sec: f64,
    log: &DiagnosticLog,
) -> Result<(), String> {
    let src = Arc::new(UniversalAudioSource::open(file, log).map_err(|e| e.to_string())?);
    let pager = PagedAudioEngine::with_default_budgets(Arc::clone(&src));
    let fs = src.meta.sample_rate as f64;
    let total_frames = src.meta.total_frames;
    let overlap_frames = ((2.0 * fs) as u64).min(CLI_CHUNK_FRAMES / 4);
    let step_frames = CLI_CHUNK_FRAMES.saturating_sub(overlap_frames).max(1);
    let mut cursor = 0u64;
    let mut events: Vec<soniclet_detect::DetectionEvent> = Vec::new();
    while cursor < total_frames {
        let take = (total_frames - cursor).min(CLI_CHUNK_FRAMES) as usize;
        if take < 512 {
            break;
        }
        let t_off = cursor as f64 / fs;
        let samples = pager
            .read_cached_window(channel, cursor, take)
            .map_err(|e| e.to_string())?;
        let spec = compute_spectrogram(
            &samples,
            fs,
            &SpectrogramConfig::default(),
            &CalibrationMode::Uncalibrated,
            src.meta.sample_repr,
        )
        .map_err(|e| e.to_string())?;
        for mut ev in run_bled(
            &spec,
            &BledConfig {
                low_freq_hz: low_hz,
                high_freq_hz: high_hz,
                snr_threshold_db: snr_db,
                ..Default::default()
            },
        ) {
            ev.start_sec += t_off;
            ev.end_sec += t_off;
            let is_dup = events.iter().rev().take(32).any(|p| {
                p.label == ev.label
                    && (p.start_sec - ev.start_sec).abs() < 0.15
                    && (p.end_sec - ev.end_sec).abs() < 0.25
            });
            if !is_dup {
                events.push(ev);
            }
        }
        if cursor + take as u64 >= total_frames {
            break;
        }
        cursor += step_frames;
    }
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("could not create '{}': {}", out_dir.display(), e))?;
    let mut written_count = 0usize;
    for (idx, ev) in events.iter().enumerate() {
        let s_sec = (ev.start_sec - pad_sec).max(0.0);
        let e_sec = (ev.end_sec + pad_sec).min(src.meta.duration_sec);
        let s_frame = (s_sec * fs).floor() as u64;
        let count = (((e_sec - s_sec).max(0.05) * fs).ceil() as usize).min(CLI_CHUNK_FRAMES as usize);
        let clip_samples = pager
            .read_cached_window(channel, s_frame, count)
            .map_err(|e| e.to_string())?;
        let mut local_ev = ev.clone();
        local_ev.start_sec = (ev.start_sec - s_sec).max(0.0);
        local_ev.end_sec = (ev.end_sec - s_sec).max(local_ev.start_sec + 0.01);
        local_ev.label = format!("{}_{:04}", ev.label, idx + 1);
        let w = export_detection_clips(&clip_samples, fs, &[local_ev], out_dir, 0.0)
            .map_err(|e| e.to_string())?;
        written_count += w.len();
    }
    println!(
        "Exported {} WAV detection clip(s) -> {}",
        written_count,
        out_dir.display()
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_spice_batch(
    file: &Path,
    channel: usize,
    tf: Option<&Path>,
    params_path: Option<&Path>,
    guided_csv: Option<&Path>,
    save_tpws: Option<&Path>,
    raven_out: Option<&Path>,
    json_out: Option<&Path>,
    dbpp: Option<f64>,
    snr: Option<f64>,
    low_hz: Option<f64>,
    high_hz: Option<f64>,
    rm_loners: bool,
    rm_echos: bool,
    max_sec: Option<f64>,
    log: &DiagnosticLog,
) -> Result<(), String> {
    for out in [save_tpws, raven_out, json_out].into_iter().flatten() {
        ensure_output_not_input(file, out)?;
    }
    let cal = load_calibration(tf, AcousticMedium::Water)?;
    let mut cfg = if let Some(pp) = params_path {
        let text = std::fs::read_to_string(pp)
            .map_err(|e| format!("could not read params '{}': {}", pp.display(), e))?;
        serde_json::from_str::<SpiceBatchConfig>(&text)
            .map_err(|e| format!("invalid SPICE params JSON '{}': {}", pp.display(), e))?
    } else {
        SpiceBatchConfig::default()
    };
    if let Some(d) = dbpp {
        cfg.threshold_mode = SpiceThresholdMode::DbPp;
        cfg.db_pp_threshold = d;
    } else if let Some(s) = snr {
        cfg.threshold_mode = SpiceThresholdMode::SnrDb;
        cfg.snr_threshold_db = s;
    } else if tf.is_none() && params_path.is_none() {
        cfg.threshold_mode = SpiceThresholdMode::SnrDb;
    }
    if let Some(lo) = low_hz {
        cfg.bp_low_hz = lo;
    }
    if let Some(hi) = high_hz {
        cfg.bp_high_hz = hi;
    }
    if rm_loners {
        cfg.rm_loner_clicks = true;
    }
    if rm_echos {
        cfg.rm_echos = true;
    }
    if let Some(gpath) = guided_csv {
        let txt = std::fs::read_to_string(gpath)
            .map_err(|e| format!("could not read guided CSV '{}': {}", gpath.display(), e))?;
        let mut wins = Vec::new();
        for line in txt.lines() {
            let parts: Vec<&str> = line.split([',', '\t', ' ']).filter(|s| !s.is_empty()).collect();
            if parts.len() >= 2 {
                if let (Ok(s), Ok(e)) = (parts[0].parse::<f64>(), parts[1].parse::<f64>()) {
                    if s.is_finite() && e.is_finite() && e > s {
                        wins.push((s, e));
                    }
                }
            }
        }
        cfg.guided_windows = Some(wins);
    }

    let src = Arc::new(UniversalAudioSource::open(file, log).map_err(|e| e.to_string())?);
    let total_frames = bounded_total_frames(&src, max_sec);
    let pager = PagedAudioEngine::with_default_budgets(Arc::clone(&src));
    let fs = src.meta.sample_rate as f64;

    // Stream chunk-by-chunk (O(1) RAM <= 12 MB/chunk) with 0.25 s overlap & deduplication
    let overlap_frames = ((0.25 * fs).round() as u64).min(CLI_CHUNK_FRAMES / 8);
    let step_frames = CLI_CHUNK_FRAMES.saturating_sub(overlap_frames).max(1);
    let mut cursor = 0u64;
    let mut all_mtt = Vec::new();
    let mut all_mpp = Vec::new();
    let mut all_msn = Vec::new();
    let mut all_msp = Vec::new();
    let mut all_noise_msp = Vec::new();
    let mut f_khz = Vec::new();
    let mut all_events = Vec::new();
    let mut total_clipped = 0usize;
    let mut total_postproc = 0usize;

    while cursor < total_frames {
        let take = (total_frames - cursor).min(CLI_CHUNK_FRAMES) as usize;
        if take < 64 {
            break;
        }
        let t_off = cursor as f64 / fs;
        let samples = pager
            .read_cached_window(channel, cursor, take)
            .map_err(|e| e.to_string())?;
        let mut chunk_cfg = cfg.clone();
        if let Some(ref wins) = cfg.guided_windows {
            let c_end = t_off + take as f64 / fs;
            let local_wins: Vec<(f64, f64)> = wins
                .iter()
                .filter_map(|&(ws, we)| {
                    if we < t_off || ws > c_end {
                        None
                    } else {
                        Some(((ws - t_off).max(0.0), (we - t_off).min(c_end - t_off)))
                    }
                })
                .collect();
            chunk_cfg.guided_windows = Some(local_wins);
        }
        let bout = run_spice_batch_detector(&samples, fs, &cal, src.meta.sample_repr, &chunk_cfg)
            .map_err(|e| e.to_string())?;
        if f_khz.is_empty() && !bout.f_khz.is_empty() {
            f_khz = bout.f_khz;
        }
        total_clipped += bout.clipped_rejected;
        total_postproc += bout.postproc_removed;
        for nm in bout.noise_msp {
            if all_noise_msp.len() < 128 {
                all_noise_msp.push(nm);
            }
        }
        for ck in bout.clicks {
            let s_abs = ck.start_sec + t_off;
            let e_abs = ck.end_sec + t_off;
            let dup = all_mtt
                .last()
                .map(|prev: &[f64; 2]| (s_abs - prev[0]).abs() < 0.0005)
                .unwrap_or(false);
            if dup {
                continue;
            }
            all_mtt.push([s_abs, e_abs]);
            all_mpp.push(ck.pp_signal_db);
            all_msn.push(ck.msn_waveform);
            all_msp.push(ck.msp_spectrum_db);
            let mut ev = ck.event;
            ev.start_sec = s_abs;
            ev.end_sec = e_abs;
            all_events.push(ev);
        }
        if cursor + take as u64 >= total_frames {
            break;
        }
        cursor += step_frames;
    }

    println!(
        "SPICE v1.0 Batch: {} clicks detected in '{}' ({:.2} s; {} clipped rejected, {} post-pruned)",
        all_mtt.len(),
        file.display(),
        total_frames as f64 / fs,
        total_clipped,
        total_postproc
    );

    if let Some(tpws_path) = save_tpws {
        let payload = TpwsPayload {
            mtt: all_mtt.clone(),
            mpp: all_mpp.clone(),
            msn: all_msn,
            msp: all_msp,
            f_khz: f_khz.clone(),
            noise_msp: all_noise_msp,
        };
        let nbytes = export_tpws_mat(&payload, tpws_path).map_err(|e| e.to_string())?;
        println!(
            "Saved MATLAB Level-5 TPWS1.mat ({} clicks, {} bytes) -> {}",
            all_mtt.len(),
            nbytes,
            tpws_path.display()
        );
    }

    let ch1 = u16::try_from(channel + 1).unwrap_or(1);
    let src_name = file.display().to_string();
    let records: Vec<SelectionRecord> = all_events
        .iter()
        .map(|ev| SelectionRecord::from_detection("SPICE_Batch", &src_name, ch1, ev))
        .collect();
    if let Some(p) = raven_out {
        export_raven_tsv(&records, p).map_err(|e| e.to_string())?;
        println!("Saved Raven Pro TSV -> {}", p.display());
    }
    if let Some(p) = json_out {
        let out = serde_json::json!({
            "file": src_name,
            "sample_rate_hz": src.meta.sample_rate,
            "analyzed_sec": total_frames as f64 / fs,
            "click_count": all_mtt.len(),
            "clipped_rejected": total_clipped,
            "postproc_removed": total_postproc,
            "mtt_sec": all_mtt,
            "mpp_db": all_mpp,
            "f_khz": f_khz,
        });
        std::fs::write(p, serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        println!("Saved SPICE JSON -> {}", p.display());
    }
    Ok(())
}

fn cmd_presets(id: Option<&str>, as_json: bool) -> Result<(), String> {
    if let Some(target_id) = id {
        let preset = find_preset_by_id(target_id)
            .ok_or_else(|| format!("Unknown preset ID '{}'. Run `soniclet presets` to list all.", target_id))?;
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&preset).map_err(|e| e.to_string())?
            );
        } else {
            println!("ID:          {}", preset.id);
            println!("Name:        {} ({})", preset.common_name, preset.scientific_name);
            println!("Region:      {}", preset.region);
            println!("Band:        {:.0}-{:.0} Hz", preset.low_freq_hz, preset.high_freq_hz);
            println!("Sample Rate: {} Hz (NFFT {})", preset.recommended_sample_rate_hz, preset.recommended_nfft);
            println!("Detector:    {}", preset.recommended_detector);
            println!("Shrimp Veto: {}", preset.recommend_shrimp_veto);
            println!("Notes:       {}", preset.notes);
            println!("Citation:    {}", preset.citation);
        }
        return Ok(());
    }

    let packs = list_regional_presets();
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&packs).map_err(|e| e.to_string())?
        );
        return Ok(());
    }

    println!("=== Soniclet v1.0.0 (2027) — Literature-Backed Regional Preset Packs ===");
    for pack in packs {
        println!("\n[{}] {} ({} presets)", pack.pack_id, pack.name, pack.presets.len());
        for p in pack.presets {
            println!(
                "  {:<26} {:<38} {:>7.0}-{:<7.0} Hz  {}",
                p.id, p.common_name, p.low_freq_hz, p.high_freq_hz, p.recommended_detector
            );
        }
    }
    Ok(())
}
