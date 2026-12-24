#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod ai_studio;
mod app;
mod canvas;
mod colormap;
#[cfg(not(target_arch = "wasm32"))]
mod crash;
mod flowchart_ui;
mod icon;
mod provenance_ui;
mod theme;
mod user_guide_ui;
mod web_bridge;

use app::AquaSonicApp;
use aquasonic_core::DiagnosticLog;

#[cfg(not(target_arch = "wasm32"))]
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
                format!(
                    "wgpu renderer unavailable ({}); falling back to OpenGL (glow).",
                    wgpu_err
                ),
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

#[cfg(target_arch = "wasm32")]
fn main() {
    use wasm_bindgen::JsCast;
    console_error_panic_hook::set_once();

    let web_options = eframe::WebOptions::default();
    wasm_bindgen_futures::spawn_local(async {
        let document = web_sys::window()
            .expect("No window")
            .document()
            .expect("No document");
        let canvas = document
            .get_element_by_id("aquasonic_canvas")
            .expect("Missing #aquasonic_canvas")
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("#aquasonic_canvas is not a canvas");

        let log = DiagnosticLog::new();
        let start_result = eframe::WebRunner::new()
            .start(
                canvas,
                web_options,
                Box::new(move |cc| {
                    Ok(Box::new(AquaSonicApp::new(
                        cc,
                        log,
                        "WebGL2 (glow / wasm32)".into(),
                    )))
                }),
            )
            .await;

        if let Some(overlay) = document.get_element_by_id("loading_overlay") {
            let _ = overlay.class_list().add_1("hidden");
        }
        if let Err(e) = start_result {
            web_sys::console::error_1(&format!("AquaSonic WebRunner failed: {:?}", e).into());
        }
    });
}
