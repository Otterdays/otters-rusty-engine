//! orr-ui — v1 HUD strip + egui dev overlay (DESIGN §4.12).
//!
//! egui 0.38 is driven through a manual `RawInput` integration: the host converts winit input
//! into `UiEvent`s, `Ui::run` tessellates with the egui painter and emits an `orr_render::UiFrame`
//! (textured triangles + RGBA8 texture updates) that the renderer draws on the swapchain.
//!
//! The shipping HUD ("minimal diegetic strip": depth / speed / heading / sonar) is emitted
//! through the same egui batcher here as a provisional path; M5 swaps in the SDF/MSDF renderer
//! without touching gameplay or host code.

use std::collections::HashMap;

use egui::{
    Align2, Color32, CornerRadius, FontId, Frame, Id, Margin, Order, Pos2, Rect, RichText, Stroke,
    Vec2,
};
use orr_render::{UiDrawCmd, UiFrame, UiTextureUpdate, UiVertex};

// ------------------------------------------------------------------ palette

const AMBER: Color32 = Color32::from_rgb(255, 191, 99);
const WARM_WHITE: Color32 = Color32::from_rgb(238, 241, 234);
const DIM_TEAL: Color32 = Color32::from_rgb(139, 170, 180);
const CYAN: Color32 = Color32::from_rgb(126, 224, 255);
const OK_GREEN: Color32 = Color32::from_rgb(142, 230, 160);
const WARN_RED: Color32 = Color32::from_rgb(255, 128, 116);
const PANEL_BG: Color32 = Color32::from_rgba_premultiplied(10, 15, 21, 226);
const STRIP_BG: Color32 = Color32::from_rgba_premultiplied(6, 12, 18, 158);
const PANEL_EDGE: Color32 = Color32::from_rgba_premultiplied(25, 36, 38, 42);
const STRIP_EDGE: Color32 = Color32::from_rgba_premultiplied(20, 29, 31, 34);

// ------------------------------------------------------------------ public data types

/// Live tuning knobs owned by the host and mutated by the F1 dev overlay.
#[derive(Clone, Debug)]
pub struct DevSettings {
    pub show_dev: bool,
    pub show_hud: bool,
    pub paused: bool,
    /// Multiplies gameplay `dt` (0 pauses simulation; 1 = real time).
    pub time_scale: f32,
    /// Exposure multiplier applied to camera exposure.
    pub exposure_mul: f32,
    /// Ocean amplitude multiplier (0 = flat mirror).
    pub ocean_amp: f32,
    /// Gerstner choppiness multiplier.
    pub ocean_chop: f32,
    /// Foam / whitecap multiplier.
    pub ocean_foam: f32,
    /// Wave UV scale multiplier.
    pub wave_scale: f32,
    /// Wind direction offset in degrees.
    pub wind_offset_deg: f32,
    /// Overall wave height multiplier (swell).
    pub ocean_swell: f32,
    /// High-frequency ripple strength.
    pub ocean_detail: f32,
    /// Sky reflection strength.
    pub water_reflect: f32,
    /// Sun glitter strength.
    pub water_glitter: f32,
    /// Foam/ripple strength around the hull.
    pub wake_strength: f32,
    /// Underwater murk (1 = default).
    pub uw_turbidity: f32,
    /// Underwater sun shafts.
    pub uw_shafts: f32,
    /// Master audio volume 0..1.
    pub volume: f32,
    pub muted: bool,
}

impl Default for DevSettings {
    fn default() -> Self {
        Self {
            show_dev: false,
            show_hud: true,
            paused: false,
            time_scale: 1.0,
            exposure_mul: 1.0,
            ocean_amp: 1.15,
            ocean_chop: 0.80,
            ocean_foam: 1.0,
            wave_scale: 1.0,
            wind_offset_deg: 0.0,
            ocean_swell: 1.35,
            ocean_detail: 0.60,
            water_reflect: 1.15,
            water_glitter: 1.20,
            wake_strength: 1.60,
            uw_turbidity: 1.0,
            uw_shafts: 1.0,
            volume: 0.62,
            muted: false,
        }
    }
}

impl DevSettings {
    /// Reset all tuning knobs to their defaults, keeping overlay/HUD visibility and mute/volume.
    pub fn reset_tuning(&mut self) {
        let show_dev = self.show_dev;
        let show_hud = self.show_hud;
        let volume = self.volume;
        let muted = self.muted;
        *self = Self::default();
        self.show_dev = show_dev;
        self.show_hud = show_hud;
        self.volume = volume;
        self.muted = muted;
    }
}

/// Everything the UI needs to draw one frame of HUD + dev overlay.
#[derive(Clone, Debug)]
pub struct UiStatus {
    /// Surface size in physical pixels.
    pub window_size: [u32; 2],
    pub pixels_per_point: f32,
    pub time: f64,
    pub dt: f32,
    pub fps: f32,
    pub frame_ms: f32,
    /// Render resolution in physical pixels (may differ from window size).
    pub extent: [u32; 2],
    pub renderer: String,
    pub shader_status: String,
    pub shader_ok: bool,
    pub game_status: String,
    pub game_ok: bool,
    pub audio_status: String,
    pub audio_rms: f32,
    pub hot_enabled: bool,
    // HUD readouts (from EfwGameOutput).
    pub depth: f32,
    pub speed: f32,
    pub heading: f32,
    pub sonar: f32,
    pub boost: f32,
    pub throttle: f32,
    pub cockpit: bool,
    pub headlights: bool,
    pub camera_pos: [f32; 3],
    pub sub_pos: [f32; 3],
    pub ocean_time: f32,
    pub draw_calls: u32,
    pub triangles: u32,
    pub pings: u32,
}

impl Default for UiStatus {
    fn default() -> Self {
        Self {
            window_size: [1600, 900],
            pixels_per_point: 1.0,
            time: 0.0,
            dt: 1.0 / 60.0,
            fps: 60.0,
            frame_ms: 16.67,
            extent: [1600, 900],
            renderer: String::new(),
            shader_status: "ok".into(),
            shader_ok: true,
            game_status: "no gameplay module".into(),
            game_ok: false,
            audio_status: "off".into(),
            audio_rms: 0.0,
            hot_enabled: false,
            depth: 0.0,
            speed: 0.0,
            heading: 0.0,
            sonar: 0.0,
            boost: 0.0,
            throttle: 0.0,
            cockpit: false,
            headlights: true,
            camera_pos: [0.0; 3],
            sub_pos: [0.0; 3],
            ocean_time: 0.0,
            draw_calls: 0,
            triangles: 0,
            pings: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiMouseButton {
    Left,
    Right,
    Middle,
}

/// Pointer / keyboard keys understood by the UI layer (host maps winit keys onto this).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiKey {
    Char(char),
    Enter,
    Escape,
    Tab,
    Backspace,
    Delete,
    Insert,
    Home,
    End,
    PageUp,
    PageDown,
    ArrowLeft,
    ArrowRight,
    ArrowUp,
    ArrowDown,
    Space,
}

/// Host-produced input events, in physical pixels.
#[derive(Clone, Debug)]
pub enum UiEvent {
    PointerMoved {
        x: f32,
        y: f32,
    },
    PointerButton {
        x: f32,
        y: f32,
        button: UiMouseButton,
        pressed: bool,
    },
    MouseWheel {
        dx: f32,
        dy: f32,
    },
    Key {
        key: UiKey,
        pressed: bool,
        repeat: bool,
    },
    Modifiers {
        ctrl: bool,
        shift: bool,
        alt: bool,
    },
    Focus(bool),
}

// ------------------------------------------------------------------ egui driver

fn tex_key(id: egui::TextureId) -> u64 {
    match id {
        egui::TextureId::Managed(n) => n & 0x7FFF_FFFF_FFFF_FFFF,
        egui::TextureId::User(n) => n | 0x8000_0000_0000_0000,
    }
}

fn egui_key(key: UiKey) -> Option<egui::Key> {
    match key {
        UiKey::Char(c) => {
            let s = c.to_ascii_uppercase().to_string();
            egui::Key::from_name(&s)
        }
        UiKey::Enter => Some(egui::Key::Enter),
        UiKey::Escape => Some(egui::Key::Escape),
        UiKey::Tab => Some(egui::Key::Tab),
        UiKey::Backspace => Some(egui::Key::Backspace),
        UiKey::Delete => Some(egui::Key::Delete),
        UiKey::Insert => Some(egui::Key::Insert),
        UiKey::Home => Some(egui::Key::Home),
        UiKey::End => Some(egui::Key::End),
        UiKey::PageUp => Some(egui::Key::PageUp),
        UiKey::PageDown => Some(egui::Key::PageDown),
        UiKey::ArrowLeft => Some(egui::Key::ArrowLeft),
        UiKey::ArrowRight => Some(egui::Key::ArrowRight),
        UiKey::ArrowUp => Some(egui::Key::ArrowUp),
        UiKey::ArrowDown => Some(egui::Key::ArrowDown),
        UiKey::Space => Some(egui::Key::Space),
    }
}

pub struct Ui {
    ctx: egui::Context,
    tex_sizes: HashMap<u64, [u32; 2]>,
    modifiers: egui::Modifiers,
    focused: bool,
    wants_kb: bool,
    wants_ptr: bool,
    frames: u64,
}

impl Default for Ui {
    fn default() -> Self {
        Self::new()
    }
}

impl Ui {
    pub fn new() -> Self {
        let ctx = egui::Context::default();
        ctx.set_visuals(egui::Visuals::dark());
        ctx.all_styles_mut(|s| {
            s.spacing.item_spacing = Vec2::new(8.0, 5.0);
            s.spacing.slider_width = 150.0;
            s.spacing.interact_size.y = 20.0;
            s.spacing.button_padding = Vec2::new(8.0, 3.0);
        });
        Self {
            ctx,
            tex_sizes: HashMap::new(),
            modifiers: egui::Modifiers::default(),
            focused: true,
            wants_kb: false,
            wants_ptr: false,
            frames: 0,
        }
    }

    /// True when egui listened to keyboard input last frame (host should suppress gameplay keys).
    pub fn wants_keyboard(&self) -> bool {
        self.wants_kb
    }

    /// True when the pointer is over UI / being dragged by UI (host should suppress camera drag).
    pub fn wants_pointer(&self) -> bool {
        self.wants_ptr
    }

    fn convert_events(&mut self, events: Vec<UiEvent>, ppp: f32) -> Vec<egui::Event> {
        let mut out = Vec::with_capacity(events.len());
        for ev in events {
            match ev {
                UiEvent::PointerMoved { x, y } => {
                    out.push(egui::Event::PointerMoved(Pos2::new(x / ppp, y / ppp)));
                }
                UiEvent::PointerButton {
                    x,
                    y,
                    button,
                    pressed,
                } => {
                    let button = match button {
                        UiMouseButton::Left => egui::PointerButton::Primary,
                        UiMouseButton::Right => egui::PointerButton::Secondary,
                        UiMouseButton::Middle => egui::PointerButton::Middle,
                    };
                    out.push(egui::Event::PointerButton {
                        pos: Pos2::new(x / ppp, y / ppp),
                        button,
                        pressed,
                        modifiers: self.modifiers,
                    });
                }
                UiEvent::MouseWheel { dx, dy } => {
                    out.push(egui::Event::MouseWheel {
                        unit: egui::MouseWheelUnit::Point,
                        delta: Vec2::new(dx / ppp, dy / ppp),
                        phase: egui::TouchPhase::Move,
                        source: egui::MouseWheelSource::Unknown,
                        modifiers: self.modifiers,
                    });
                }
                UiEvent::Key {
                    key,
                    pressed,
                    repeat,
                } => {
                    if let Some(k) = egui_key(key) {
                        out.push(egui::Event::Key {
                            key: k,
                            physical_key: Some(k),
                            pressed,
                            repeat,
                            modifiers: self.modifiers,
                        });
                    }
                    // Text input for slider text edits / text fields.
                    match key {
                        UiKey::Char(c)
                            if pressed
                                && !self.modifiers.ctrl
                                && !self.modifiers.alt
                                && !c.is_control() =>
                        {
                            out.push(egui::Event::Text(c.to_string()));
                        }
                        UiKey::Space if pressed && !self.modifiers.ctrl && !self.modifiers.alt => {
                            out.push(egui::Event::Text(" ".to_string()));
                        }
                        _ => {}
                    }
                }
                UiEvent::Modifiers { ctrl, shift, alt } => {
                    self.modifiers = egui::Modifiers {
                        ctrl,
                        shift,
                        alt,
                        ..egui::Modifiers::default()
                    };
                    out.push(egui::Event::ModifiersChanged(self.modifiers));
                }
                UiEvent::Focus(focused) => {
                    self.focused = focused;
                    out.push(egui::Event::WindowFocused(focused));
                }
            }
        }
        out
    }

    /// Run one UI frame and return the renderer-neutral `UiFrame`.
    pub fn run(
        &mut self,
        status: &UiStatus,
        settings: &mut DevSettings,
        events: Vec<UiEvent>,
    ) -> UiFrame {
        self.frames = self.frames.wrapping_add(1);
        let ppp = if status.pixels_per_point.is_finite() && status.pixels_per_point > 0.0 {
            status.pixels_per_point.clamp(0.5, 4.0)
        } else {
            1.0
        };
        let (ww, wh) = (
            status.window_size[0].max(1) as f32 / ppp,
            status.window_size[1].max(1) as f32 / ppp,
        );

        let mut raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(ww, wh))),
            time: Some(status.time),
            predicted_dt: if status.dt.is_finite() {
                status.dt.clamp(1.0 / 480.0, 0.1)
            } else {
                1.0 / 60.0
            },
            focused: self.focused,
            events: self.convert_events(events, ppp),
            ..Default::default()
        };
        if let Some(vp) = raw.viewports.get_mut(&egui::ViewportId::ROOT) {
            vp.native_pixels_per_point = Some(ppp);
        }

        let ctx = self.ctx.clone();
        let mut full = ctx.run_ui(raw, |ui| {
            if settings.show_hud {
                hud_strip(ui, status);
            }
            if settings.show_dev {
                dev_overlay(ui, status, settings);
            }
        });

        self.wants_kb = ctx.egui_wants_keyboard_input();
        self.wants_ptr = ctx.egui_wants_pointer_input();

        // ---- tessellate into orr-render's UiFrame -----------------------------
        let ppp_out = full.pixels_per_point;
        let mut frame = UiFrame {
            pixels_per_point: ppp_out,
            ..Default::default()
        };

        let primitives = ctx.tessellate(std::mem::take(&mut full.shapes), ppp_out);
        frame.vertices.reserve(1024);
        frame.indices.reserve(2048);
        let mut index_offset: u32 = 0;
        for cp in &primitives {
            let egui::epaint::Primitive::Mesh(mesh) = &cp.primitive else {
                continue;
            };
            if mesh.indices.is_empty() || mesh.vertices.is_empty() {
                continue;
            }
            let base_vertex = frame.vertices.len() as i32;
            frame.vertices.reserve(mesh.vertices.len());
            for v in &mesh.vertices {
                let [r, g, b, a] = v.color.to_array();
                frame.vertices.push(UiVertex {
                    pos: [v.pos.x, v.pos.y],
                    uv: [v.uv.x, v.uv.y],
                    color: [
                        r as f32 / 255.0,
                        g as f32 / 255.0,
                        b as f32 / 255.0,
                        a as f32 / 255.0,
                    ],
                });
            }
            frame.indices.extend_from_slice(&mesh.indices);
            frame.draws.push(UiDrawCmd {
                texture: tex_key(mesh.texture_id),
                clip_min: [cp.clip_rect.min.x, cp.clip_rect.min.y],
                clip_max: [cp.clip_rect.max.x, cp.clip_rect.max.y],
                index_offset,
                index_count: mesh.indices.len() as u32,
                base_vertex,
            });
            index_offset += mesh.indices.len() as u32;
        }

        // ---- texture deltas ---------------------------------------------------
        for (id, deltas) in &full.textures_delta.set {
            let key = tex_key(*id);
            for d in deltas {
                let egui::epaint::ImageData::Color(img) = &d.image;
                let patch = [img.width() as u32, img.height() as u32];
                if patch[0] == 0 || patch[1] == 0 {
                    continue;
                }
                let mut rgba = Vec::with_capacity(patch[0] as usize * patch[1] as usize * 4);
                for p in img.pixels() {
                    rgba.extend_from_slice(&p.to_array());
                }
                match d.pos {
                    None => {
                        self.tex_sizes.insert(key, patch);
                        frame.textures.push(UiTextureUpdate {
                            id: key,
                            size: patch,
                            pos: [0, 0],
                            patch,
                            rgba,
                        });
                    }
                    Some([px, py]) => {
                        let size = self.tex_sizes.get(&key).copied().unwrap_or(patch);
                        frame.textures.push(UiTextureUpdate {
                            id: key,
                            size,
                            pos: [px as u32, py as u32],
                            patch,
                            rgba,
                        });
                    }
                }
            }
        }
        for id in &full.textures_delta.free {
            let key = tex_key(*id);
            self.tex_sizes.remove(&key);
            frame.freed.push(key);
        }
        // TexturesDelta panics on drop unless applied/cleared.
        full.textures_delta.clear();

        frame
    }
}

// ------------------------------------------------------------------ HUD strip

fn fmt_depth(depth: f32) -> String {
    if !depth.is_finite() {
        return "--".into();
    }
    if depth >= 0.0 {
        format!("{:05.1} m", depth)
    } else {
        format!("+{:.1} m", -depth)
    }
}

fn meter(ui: &mut egui::Ui, value: f32, width: f32, height: f32, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(
        rect,
        CornerRadius::same(2),
        Color32::from_rgba_premultiplied(26, 40, 48, 140),
    );
    let v = if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if v > 0.01 {
        let r = Rect::from_min_size(rect.min, Vec2::new(rect.width() * v, rect.height()));
        painter.rect_filled(r, CornerRadius::same(2), color);
    }
}

fn hud_strip(ui: &mut egui::Ui, st: &UiStatus) {
    egui::Area::new(Id::unique("efw.hud.strip"))
        .order(Order::Foreground)
        .anchor(Align2::CENTER_BOTTOM, [0.0, -14.0])
        .interactable(false)
        .show(ui.ctx(), |ui| {
            Frame::new()
                .fill(STRIP_BG)
                .corner_radius(CornerRadius::same(12))
                .stroke(Stroke::new(1.0, STRIP_EDGE))
                .inner_margin(Margin::symmetric(16, 7))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(7.0, 4.0);

                        // Depth / altitude
                        let depth_label = if st.depth >= 0.0 { "DEPTH" } else { "ALT" };
                        ui.label(
                            RichText::new(depth_label)
                                .font(FontId::monospace(10.0))
                                .color(DIM_TEAL),
                        );
                        ui.label(
                            RichText::new(fmt_depth(st.depth))
                                .font(FontId::monospace(13.0))
                                .strong()
                                .color(WARM_WHITE),
                        );

                        ui.add_space(8.0);
                        // Speed
                        let spd_col = if st.boost > 0.25 { CYAN } else { WARM_WHITE };
                        ui.label(
                            RichText::new("SPD")
                                .font(FontId::monospace(10.0))
                                .color(DIM_TEAL),
                        );
                        ui.label(
                            RichText::new(format!("{:04.1} m/s", st.speed.max(0.0)))
                                .font(FontId::monospace(13.0))
                                .strong()
                                .color(spd_col),
                        );

                        ui.add_space(8.0);
                        // Heading
                        ui.label(
                            RichText::new("HDG")
                                .font(FontId::monospace(10.0))
                                .color(DIM_TEAL),
                        );
                        ui.label(
                            RichText::new(format!("{:03.0}°", st.heading.rem_euclid(360.0)))
                                .font(FontId::monospace(13.0))
                                .strong()
                                .color(WARM_WHITE),
                        );

                        ui.add_space(8.0);
                        // Sonar pulse meter
                        let pulse = st.sonar.clamp(0.0, 1.0);
                        let pcol = if pulse > 0.02 {
                            AMBER
                        } else {
                            Color32::from_rgb(70, 92, 100)
                        };
                        ui.label(
                            RichText::new("SONAR")
                                .font(FontId::monospace(10.0))
                                .color(DIM_TEAL),
                        );
                        meter(ui, pulse, 50.0, 7.0, pcol);
                        ui.label(
                            RichText::new(if pulse > 0.02 { "PING" } else { "IDLE" })
                                .font(FontId::monospace(10.0))
                                .color(if pulse > 0.02 {
                                    AMBER
                                } else {
                                    Color32::from_rgb(80, 100, 108)
                                }),
                        );

                        // Contextual mode tags (kept minimal).
                        if st.cockpit || st.boost > 0.05 {
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new("|")
                                    .font(FontId::monospace(11.0))
                                    .color(DIM_TEAL),
                            );
                            if st.cockpit {
                                ui.label(
                                    RichText::new("COCKPIT")
                                        .font(FontId::monospace(10.0))
                                        .color(AMBER),
                                );
                            }
                            if st.boost > 0.05 {
                                ui.label(
                                    RichText::new("BOOST")
                                        .font(FontId::monospace(10.0))
                                        .color(CYAN),
                                );
                            }
                        }
                    });
                });
        });
}

// ------------------------------------------------------------------ dev overlay

fn stat_row(ui: &mut egui::Ui, label: &str, value: String, color: Color32) {
    ui.label(
        RichText::new(label)
            .font(FontId::monospace(10.5))
            .color(DIM_TEAL),
    );
    ui.label(
        RichText::new(value)
            .font(FontId::monospace(11.0))
            .color(color),
    );
    ui.end_row();
}

fn section(ui: &mut egui::Ui, title: &str) {
    ui.add_space(4.0);
    ui.label(
        RichText::new(title)
            .font(FontId::monospace(10.5))
            .strong()
            .color(AMBER),
    );
    ui.separator();
}

fn dev_overlay(ui: &mut egui::Ui, st: &UiStatus, settings: &mut DevSettings) {
    let max_h = (ui.ctx().content_rect().height() - 34.0).max(240.0);
    egui::Area::new(Id::unique("efw.dev.overlay"))
        .order(Order::Foreground)
        .anchor(Align2::RIGHT_TOP, [-12.0, 12.0])
        .movable(false)
        .show(ui.ctx(), |ui| {
            Frame::new()
                .fill(PANEL_BG)
                .corner_radius(CornerRadius::same(9))
                .stroke(Stroke::new(1.0, PANEL_EDGE))
                .inner_margin(Margin::same(11))
                .show(ui, |ui| {
                    ui.set_max_width(336.0);
                    egui::ScrollArea::vertical()
                        .max_height(max_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            dev_panel(ui, st, settings);
                        });
                });
        });
}

fn dev_panel(ui: &mut egui::Ui, st: &UiStatus, settings: &mut DevSettings) {
    // Header
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("EXTREME FISH WORLD")
                .font(FontId::monospace(13.0))
                .strong()
                .color(AMBER),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                RichText::new("F1 dev")
                    .font(FontId::monospace(10.0))
                    .color(DIM_TEAL),
            );
        });
    });
    ui.label(
        RichText::new(if st.hot_enabled {
            "DEV BUILD // HOT RELOAD ARMED"
        } else {
            "DEV OVERLAY // RELOAD OFF"
        })
        .font(FontId::monospace(9.5))
        .color(if st.hot_enabled { OK_GREEN } else { DIM_TEAL }),
    );
    ui.add_space(3.0);

    // ---- performance --------------------------------------------------------
    section(ui, "FRAME");
    egui::Grid::new("efw.dev.stats")
        .num_columns(2)
        .spacing([10.0, 3.0])
        .show(ui, |ui| {
            let fps_col = if st.fps >= 55.0 {
                OK_GREEN
            } else if st.fps >= 30.0 {
                AMBER
            } else {
                WARN_RED
            };
            stat_row(
                ui,
                "fps",
                format!("{:5.1}   ({:.2} ms)", st.fps, st.frame_ms),
                fps_col,
            );
            stat_row(
                ui,
                "render",
                format!(
                    "{}x{} @ {:.2} ppp  (win {}x{})",
                    st.extent[0],
                    st.extent[1],
                    st.pixels_per_point,
                    st.window_size[0],
                    st.window_size[1]
                ),
                WARM_WHITE,
            );
            stat_row(
                ui,
                "clock",
                format!(
                    "t {:.1}s  ocean {:.1}s  x{:.2}{}",
                    st.time,
                    st.ocean_time,
                    settings.time_scale,
                    if settings.paused { " PAUSED" } else { "" }
                ),
                if settings.paused { AMBER } else { WARM_WHITE },
            );
            stat_row(
                ui,
                "draws",
                format!("{} calls  {} tris", st.draw_calls, st.triangles),
                WARM_WHITE,
            );
            stat_row(ui, "pings", format!("{}", st.pings), WARM_WHITE);
        });

    // GPU + reload status (wrapping lines)
    if !st.renderer.is_empty() {
        ui.add_space(2.0);
        ui.label(
            RichText::new(&st.renderer)
                .font(FontId::monospace(9.5))
                .color(DIM_TEAL),
        );
    }
    ui.add_space(3.0);
    ui.horizontal_wrapped(|ui| {
        let s_col = if st.shader_ok { OK_GREEN } else { WARN_RED };
        ui.label(
            RichText::new(format!("shaders: {}", st.shader_status))
                .font(FontId::monospace(10.0))
                .color(s_col),
        );
    });
    ui.horizontal_wrapped(|ui| {
        let g_col = if st.game_ok { OK_GREEN } else { WARN_RED };
        ui.label(
            RichText::new(format!("gameplay: {}", st.game_status))
                .font(FontId::monospace(10.0))
                .color(g_col),
        );
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(format!("audio: {}", st.audio_status))
                .font(FontId::monospace(10.0))
                .color(DIM_TEAL),
        );
        meter(
            ui,
            st.audio_rms * 4.0,
            44.0,
            6.0,
            Color32::from_rgb(120, 200, 170),
        );
    });

    // ---- camera / sub readout ------------------------------------------------
    section(ui, "PILOT");
    egui::Grid::new("efw.dev.pilot")
        .num_columns(2)
        .spacing([10.0, 3.0])
        .show(ui, |ui| {
            let c = st.camera_pos;
            let s = st.sub_pos;
            stat_row(
                ui,
                "camera",
                format!("({:6.1}, {:6.1}, {:6.1})", c[0], c[1], c[2]),
                WARM_WHITE,
            );
            stat_row(
                ui,
                "sub",
                format!("({:6.1}, {:6.1}, {:6.1})", s[0], s[1], s[2]),
                WARM_WHITE,
            );
            stat_row(
                ui,
                "state",
                format!(
                    "spd {:.1}  thr {:+.2}  boost {:.2}  hdg {:03.0}",
                    st.speed,
                    st.throttle,
                    st.boost,
                    st.heading.rem_euclid(360.0)
                ),
                WARM_WHITE,
            );
            stat_row(
                ui,
                "gear",
                format!(
                    "depth {:+.1} m  lights {}  {}",
                    st.depth,
                    if st.headlights { "ON" } else { "OFF" },
                    if st.cockpit { "COCKPIT" } else { "CHASE" }
                ),
                WARM_WHITE,
            );
        });

    // ---- live tuning ---------------------------------------------------------
    section(ui, "TUNING (LIVE)");
    ui.add(
        egui::Slider::new(&mut settings.exposure_mul, 0.25..=2.5)
            .text("Exposure x")
            .fixed_decimals(2),
    );
    ui.add(
        egui::Slider::new(&mut settings.time_scale, 0.0..=2.0)
            .text("Time scale")
            .fixed_decimals(2),
    );

    ui.label(
        RichText::new("WAVES")
            .font(FontId::monospace(9.5))
            .color(DIM_TEAL),
    );
    ui.add(
        egui::Slider::new(&mut settings.ocean_amp, 0.0..=2.5)
            .text("Amplitude")
            .fixed_decimals(2),
    );
    ui.add(
        egui::Slider::new(&mut settings.ocean_swell, 0.0..=2.5)
            .text("Swell")
            .fixed_decimals(2),
    );
    ui.add(
        egui::Slider::new(&mut settings.ocean_chop, 0.0..=2.0)
            .text("Choppiness")
            .fixed_decimals(2),
    );
    ui.add(
        egui::Slider::new(&mut settings.ocean_detail, 0.0..=2.0)
            .text("Ripple detail")
            .fixed_decimals(2),
    );
    ui.add(
        egui::Slider::new(&mut settings.ocean_foam, 0.0..=2.5)
            .text("Foam")
            .fixed_decimals(2),
    );
    ui.add(
        egui::Slider::new(&mut settings.wave_scale, 0.5..=2.0)
            .text("Wave scale")
            .fixed_decimals(2),
    );
    ui.add(
        egui::Slider::new(&mut settings.wind_offset_deg, -180.0..=180.0)
            .text("Wind offset (deg)")
            .fixed_decimals(0),
    );

    ui.label(
        RichText::new("SURFACE")
            .font(FontId::monospace(9.5))
            .color(DIM_TEAL),
    );
    ui.add(
        egui::Slider::new(&mut settings.water_reflect, 0.0..=2.0)
            .text("Reflection")
            .fixed_decimals(2),
    );
    ui.add(
        egui::Slider::new(&mut settings.water_glitter, 0.0..=2.5)
            .text("Sun glitter")
            .fixed_decimals(2),
    );
    ui.add(
        egui::Slider::new(&mut settings.wake_strength, 0.0..=3.0)
            .text("Hull wake")
            .fixed_decimals(2),
    );

    ui.label(
        RichText::new("UNDERWATER")
            .font(FontId::monospace(9.5))
            .color(DIM_TEAL),
    );
    ui.add(
        egui::Slider::new(&mut settings.uw_turbidity, 0.2..=2.0)
            .text("Turbidity")
            .fixed_decimals(2),
    );
    ui.add(
        egui::Slider::new(&mut settings.uw_shafts, 0.0..=2.5)
            .text("Light shafts")
            .fixed_decimals(2),
    );

    ui.add(
        egui::Slider::new(&mut settings.volume, 0.0..=1.0)
            .text("Volume")
            .fixed_decimals(2),
    );

    ui.horizontal(|ui| {
        if ui.button("Calm").clicked() {
            settings.ocean_amp = 0.85;
            settings.ocean_chop = 0.45;
            settings.ocean_swell = 1.70;
            settings.ocean_detail = 0.35;
        }
        if ui.button("Golden").clicked() {
            settings.ocean_amp = 1.15;
            settings.ocean_chop = 0.80;
            settings.ocean_swell = 1.35;
            settings.ocean_detail = 0.60;
        }
        if ui.button("Storm").clicked() {
            settings.ocean_amp = 1.70;
            settings.ocean_chop = 1.70;
            settings.ocean_swell = 1.15;
            settings.ocean_detail = 1.50;
        }
    });
    ui.horizontal(|ui| {
        ui.checkbox(&mut settings.paused, "Pause");
        ui.checkbox(&mut settings.muted, "Mute");
        ui.checkbox(&mut settings.show_hud, "HUD");
    });
    if ui.button("Reset tuning").clicked() {
        settings.reset_tuning();
    }

    // ---- controls ------------------------------------------------------------
    ui.add_space(2.0);
    egui::CollapsingHeader::new(
        RichText::new("CONTROLS")
            .font(FontId::monospace(10.5))
            .color(DIM_TEAL),
    )
    .default_open(false)
    .show(ui, |ui| {
        let lines = [
            "W / S        thrust fwd / reverse",
            "A / D        yaw left / right",
            "Space / Ctrl ascend / dive (also E / Q)",
            "Shift        boost hold",
            "Mouse drag   orbit chase camera",
            "Wheel        zoom chase camera",
            "C            cockpit / chase toggle",
            "F            headlights",
            "M            sonar ping",
            "R            reset sub pose",
            "H            HUD on/off",
            "F1           dev overlay",
            "F11          borderless fullscreen",
            "Esc          release mouse / quit",
        ];
        for l in lines {
            ui.label(
                RichText::new(l)
                    .font(FontId::monospace(9.5))
                    .color(DIM_TEAL),
            );
        }
    });
}
