use egui::{Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Stroke, Style, Visuals};
use serde::{Deserialize, Serialize};

/// Embed static single-weight Inter (UI) and JetBrains Mono (telemetry/metrics) fonts
/// while preserving `epaint_default_fonts` as fallback so symbols never render as missing glyphs.
pub fn install_studio_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "inter_regular".to_owned(),
        FontData::from_static(include_bytes!("../assets/fonts/Inter-Regular.ttf")).into(),
    );
    fonts.font_data.insert(
        "jetbrains_mono".to_owned(),
        FontData::from_static(include_bytes!("../assets/fonts/JetBrainsMono-Regular.ttf")).into(),
    );

    fonts
        .families
        .entry(FontFamily::Proportional)
        .or_default()
        .insert(0, "inter_regular".to_owned());
    fonts
        .families
        .entry(FontFamily::Monospace)
        .or_default()
        .insert(0, "jetbrains_mono".to_owned());

    ctx.set_fonts(fonts);
}

/// 4 User-Selectable Studio Themes (including dark-adapted Ship Bridge Night-Watch!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StudioTheme {
    ObsidianStudio,
    TritonDeepOcean,
    RavenDaylight,
    ShipBridgeNightWatch,
}

impl StudioTheme {
    pub const ALL: [StudioTheme; 4] = [
        StudioTheme::ObsidianStudio,
        StudioTheme::TritonDeepOcean,
        StudioTheme::RavenDaylight,
        StudioTheme::ShipBridgeNightWatch,
    ];

    pub fn name(self) -> &'static str {
        match self {
            StudioTheme::ObsidianStudio => "Obsidian Studio (Pro Dark)",
            StudioTheme::TritonDeepOcean => "Triton Deep Ocean",
            StudioTheme::RavenDaylight => "Raven Daylight (Light / Print)",
            StudioTheme::ShipBridgeNightWatch => "Ship Bridge Night-Watch (Red)",
        }
    }

    pub fn accent(self) -> Color32 {
        match self {
            StudioTheme::ObsidianStudio => Color32::from_rgb(56, 189, 248),
            StudioTheme::TritonDeepOcean => Color32::from_rgb(45, 212, 191),
            StudioTheme::RavenDaylight => Color32::from_rgb(2, 132, 199),
            StudioTheme::ShipBridgeNightWatch => Color32::from_rgb(239, 68, 68),
        }
    }
}

/// User-Selectable Workspace Interface Presets (switch workflows in 1 click!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkspaceInterface {
    StudioPro,
    TritonClassic,
    RavenPro,
    PamGuardModular,
    LabelVisClickQa,
    SoundscapeRemoras,
    FlowchartBuilder,
    AiStudio,
    Surface3D,
    LiveRealtime,
    FileInspector,
    GoldStandardHub,
    UserGuide,
}

impl WorkspaceInterface {
    pub const ALL: [WorkspaceInterface; 13] = [
        WorkspaceInterface::StudioPro,
        WorkspaceInterface::TritonClassic,
        WorkspaceInterface::RavenPro,
        WorkspaceInterface::PamGuardModular,
        WorkspaceInterface::LabelVisClickQa,
        WorkspaceInterface::SoundscapeRemoras,
        WorkspaceInterface::FlowchartBuilder,
        WorkspaceInterface::AiStudio,
        WorkspaceInterface::Surface3D,
        WorkspaceInterface::LiveRealtime,
        WorkspaceInterface::FileInspector,
        WorkspaceInterface::GoldStandardHub,
        WorkspaceInterface::UserGuide,
    ];

    pub fn name(self) -> &'static str {
        match self {
            WorkspaceInterface::StudioPro => "Studio Pro",
            WorkspaceInterface::TritonClassic => "Triton 4-Panel",
            WorkspaceInterface::RavenPro => "Raven Pro",
            WorkspaceInterface::PamGuardModular => "PAMGuard",
            WorkspaceInterface::LabelVisClickQa => "LabelVis Click QA",
            WorkspaceInterface::SoundscapeRemoras => "Soundscape / FinWhale",
            WorkspaceInterface::FlowchartBuilder => "Model Flowchart",
            WorkspaceInterface::AiStudio => "AI Studio",
            WorkspaceInterface::Surface3D => "3D Surface",
            WorkspaceInterface::LiveRealtime => "Live Mic / Hydrophone",
            WorkspaceInterface::FileInspector => "File Inspector",
            WorkspaceInterface::GoldStandardHub => "Gold Standard & Proof",
            WorkspaceInterface::UserGuide => "User Guide & Help",
        }
    }
}

/// Apply refined typography, spacing, card surfaces, and accent colors for the active theme.
pub fn apply_studio_theme(ctx: &egui::Context, theme: StudioTheme) {
    let accent = theme.accent();
    let (mut v, panel_bg, card_bg, hover_bg, border) = match theme {
        StudioTheme::ObsidianStudio => (
            Visuals::dark(),
            Color32::from_rgb(13, 17, 23),  // #0D1117 calm dark slate
            Color32::from_rgb(19, 25, 36),  // #131924 elevated surface
            Color32::from_rgb(27, 36, 51),  // #1B2433 subtle hover
            Color32::from_rgb(38, 50, 69),  // #263245 1px hairline border
        ),
        StudioTheme::TritonDeepOcean => (
            Visuals::dark(),
            Color32::from_rgb(7, 19, 30),
            Color32::from_rgb(13, 33, 51),
            Color32::from_rgb(20, 49, 74),
            Color32::from_rgb(30, 72, 102),
        ),
        StudioTheme::RavenDaylight => (
            Visuals::light(),
            Color32::from_rgb(241, 245, 249),
            Color32::from_rgb(255, 255, 255),
            Color32::from_rgb(226, 232, 240),
            Color32::from_rgb(190, 203, 220),
        ),
        StudioTheme::ShipBridgeNightWatch => (
            Visuals::dark(),
            Color32::from_rgb(10, 3, 4),
            Color32::from_rgb(24, 8, 10),
            Color32::from_rgb(42, 14, 16),
            Color32::from_rgb(95, 26, 28),
        ),
    };

    v.panel_fill = panel_bg;
    v.window_fill = card_bg;
    v.extreme_bg_color = match theme {
        StudioTheme::RavenDaylight => Color32::from_rgb(230, 236, 244),
        StudioTheme::ShipBridgeNightWatch => Color32::from_rgb(6, 2, 2),
        _ => Color32::from_rgb(9, 13, 19),
    };
    v.faint_bg_color = card_bg;
    v.selection.bg_fill = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 42);
    v.selection.stroke = Stroke::new(1.0_f32, accent);
    v.window_stroke = Stroke::new(1.0_f32, border);
    v.window_corner_radius = CornerRadius::same(6);

    // WCAG AA+ text contrast on dark slate surfaces (#F1F5F9 primary, #94A3B8 secondary)
    if matches!(theme, StudioTheme::ObsidianStudio | StudioTheme::TritonDeepOcean) {
        v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(241, 245, 249));
        v.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(226, 232, 240));
        v.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(248, 250, 252));
        v.widgets.active.fg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(248, 250, 252));
    }

    v.widgets.noninteractive.bg_fill = card_bg;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, border);
    v.widgets.inactive.bg_fill = card_bg;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, border);
    v.widgets.inactive.corner_radius = CornerRadius::same(5);
    v.widgets.hovered.bg_fill = hover_bg;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, accent);
    v.widgets.hovered.corner_radius = CornerRadius::same(5);
    v.widgets.active.bg_fill = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 72);
    v.widgets.active.bg_stroke = Stroke::new(1.0_f32, accent);
    v.widgets.active.corner_radius = CornerRadius::same(5);

    if theme == StudioTheme::ShipBridgeNightWatch {
        v.override_text_color = Some(Color32::from_rgb(248, 130, 110));
    }

    let mut style = Style {
        visuals: v,
        ..Default::default()
    };
    style.spacing.item_spacing = egui::vec2(7.0, 5.0);
    style.spacing.button_padding = egui::vec2(8.0, 4.0);
    ctx.set_theme(if theme == StudioTheme::RavenDaylight {
        egui::Theme::Light
    } else {
        egui::Theme::Dark
    });
    ctx.set_style(style);
}