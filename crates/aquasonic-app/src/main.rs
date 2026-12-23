#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod ai_studio;
mod app;
mod canvas;
mod colormap;
mod crash;

use app::AquaSonicApp;
use aquasonic_core::DiagnosticLog;

fn main() {
    // 1. Install global panic hook + persistent crash log + native OS dialog BEFORE anything else!
    crash::install_panic_hook();

    let log = DiagnosticLog::new();
    // Optional first argument: audio/LTSA/.tf file to open at startup
    // (also enables headless smoke tests with a synthetic file).
    let initial_path = std::env::args_os().nth(1).map(std::path::PathBuf::from);
    // AQUASONIC_RENDERER=glow|wgpu forces a backend (troubleshooting /
    // headless verification); unset keeps the wgpu -> Glow ladder.
    let forced = std::env::var("AQUASONIC_RENDERER").ok();

    // 2. ADR #5 Cross-Platform GPU Ladder: prefer wgpu (DX12/Metal/Vulkan), fallback cleanly to Glow (OpenGL)
    let make_options = |renderer: eframe::Renderer| eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([960.0, 620.0])
            .with_drag_and_drop(true),
        renderer,
        ..Default::default()
    };

    let run = |renderer: eframe::Renderer,
               label: &str,
               log: DiagnosticLog,
               initial: Option<std::path::PathBuf>| {
        let label = label.to_string();
        eframe::run_native(
            "AquaSonic — Bioacoustics Workbench",
            make_options(renderer),
            Box::new(move |cc| Ok(Box::new(AquaSonicApp::new(cc, log, label, initial)))),
        )
    };

    let result = match forced.as_deref() {
        Some("glow") => run(
            eframe::Renderer::Glow,
            "Glow (OpenGL, forced)",
            log.clone(),
            initial_path.clone(),
        ),
        Some("wgpu") => run(
            eframe::Renderer::Wgpu,
            "wgpu (Hardware DX12 / Metal / Vulkan, forced)",
            log.clone(),
            initial_path.clone(),
        ),
        _ => match run(
            eframe::Renderer::Wgpu,
            "wgpu (Hardware DX12 / Metal / Vulkan)",
            log.clone(),
            initial_path.clone(),
        ) {
            Ok(()) => Ok(()),
            Err(wgpu_err) => {
                log.warn(
                    aquasonic_core::Subsystem::System,
                    None,
                    None,
                    format!(
                        "wgpu renderer unavailable ({}); falling back to OpenGL (glow).",
                        wgpu_err
                    ),
                    Some("Install/update GPU drivers for full hardware acceleration.".into()),
                );
                run(
                    eframe::Renderer::Glow,
                    "Glow (OpenGL Fallback)",
                    log.clone(),
                    initial_path.clone(),
                )
            }
        },
    };

    if let Err(e) = result {
        // Release Windows builds have no console (windows_subsystem), so
        // returning the error from main would be a silent exit — the
        // exact failure AquaSonic exists to eliminate. Dialog + stderr.
        eprintln!("[FATAL] AquaSonic could not start: {}", e);
        let _ = rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Error)
            .set_title("AquaSonic — Could Not Start")
            .set_description(format!(
                "AquaSonic could not start its graphics window:\n\n{}\n\nTry updating GPU drivers, or set AQUASONIC_RENDERER=glow.",
                e
            ))
            .show();
        std::process::exit(1);
    }
}
