#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod ai_studio;
mod app;
mod canvas;
mod colormap;
mod crash;
mod flowchart_ui;
mod icon;
mod theme;

use app::AquaSonicApp;
use aquasonic_core::DiagnosticLog;

fn main() -> eframe::Result<()> {
    crash::install_panic_hook();
    let log = DiagnosticLog::new();

    let app_icon = std::sync::Arc::new(icon::build_app_icon());
    let make_options = |renderer: eframe::Renderer| eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1520.0, 940.0])
            .with_min_inner_size([1024.0, 660.0])
            .with_icon(app_icon.clone())
            .with_drag_and_drop(true),
        renderer,
        ..Default::default()
    };

    let log_wgpu = log.clone();
    match eframe::run_native(
        "AquaSonic v1.0.0 (2027) — Bioacoustics & Marine PAM Workstation",
        make_options(eframe::Renderer::Wgpu),
        Box::new(move |cc| {
            Ok(Box::new(AquaSonicApp::new(
                cc,
                log_wgpu,
                "wgpu (Hardware DX12 / Metal / Vulkan)".into(),
            )))
        }),
    ) {
        Ok(()) => Ok(()),
        Err(wgpu_err) => {
            log.warn(
                aquasonic_core::Subsystem::System,
                None,
                None,
                format!("wgpu renderer unavailable ({}); falling back to OpenGL (glow).", wgpu_err),
                Some("Install/update GPU drivers for full hardware acceleration.".into()),
            );
            eframe::run_native(
                "AquaSonic v1.0.0 (2027) — Bioacoustics & Marine PAM Workstation",
                make_options(eframe::Renderer::Glow),
                Box::new(move |cc| {
                    Ok(Box::new(AquaSonicApp::new(
                        cc,
                        log,
                        "Glow (OpenGL Fallback)".into(),
                    )))
                }),
            )
        }
    }
}