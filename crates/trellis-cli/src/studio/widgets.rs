//! The look of Trellis Studio: colours, type and the few controls it is made of.

use eframe::egui::{
    self, vec2, Align2, Color32, CornerRadius, CursorIcon, FontData, FontDefinitions, FontFamily, FontId, Rect, Response, RichText, Role,
    Sense, Stroke, StrokeKind, Ui, Vec2, WidgetInfo,
};

pub const PAPER: Color32 = Color32::from_rgb(0xfb, 0xfb, 0xf9);
pub const INK: Color32 = Color32::from_rgb(0x16, 0x17, 0x15);
pub const MUTED: Color32 = Color32::from_rgb(0x64, 0x66, 0x5f);
pub const LINE: Color32 = Color32::from_rgb(0xdc, 0xdd, 0xd7);
pub const TRACK: Color32 = Color32::from_rgb(0xec, 0xec, 0xe7);
pub const BLUE: Color32 = Color32::from_rgb(0x36, 0x68, 0xe8);
pub const SKY: Color32 = Color32::from_rgb(0xe6, 0xed, 0xfc);
pub const PEACH: Color32 = Color32::from_rgb(0xfb, 0xe9, 0xdc);
pub const BAD: Color32 = Color32::from_rgb(0xa6, 0x3a, 0x1e);
pub const STAGE: Color32 = Color32::from_rgb(0xe3, 0xea, 0xf0);
pub const WHITE: Color32 = Color32::WHITE;

pub const SHADOW: egui::Shadow = egui::Shadow { offset: [0, 8], blur: 32, spread: 0, color: Color32::from_black_alpha(26) };

pub fn setup(ctx: &egui::Context) {
    // The font of macOS itself, every weight in one file; no font is built in.
    let files = ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc"];
    if let Some(data) = files.iter().find_map(|f| std::fs::read(f).ok()) {
        let mut fonts = FontDefinitions::empty();
        fonts.font_data.insert("system".into(), std::sync::Arc::new(FontData::from_owned(data)));
        for family in [FontFamily::Proportional, FontFamily::Monospace] {
            fonts.families.insert(family, vec!["system".into()]);
        }
        ctx.set_fonts(fonts);
    }
    ctx.set_theme(egui::Theme::Light);
    // The page is light, whatever the Mac is set to.
    ctx.all_styles_mut(|s| {
        let v = &mut s.visuals;
        *v = egui::Visuals::light();
        v.override_text_color = Some(INK);
        v.panel_fill = STAGE;
        v.window_fill = WHITE;
        v.extreme_bg_color = WHITE;
        v.window_shadow = SHADOW;
        v.popup_shadow = SHADOW;
        v.window_stroke = Stroke::NONE;
        v.menu_corner_radius = CornerRadius::same(14);
        v.selection.bg_fill = SKY;
        v.selection.stroke = Stroke::new(1.5, BLUE);
        for w in [&mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.open] {
            w.bg_fill = WHITE;
            w.weak_bg_fill = WHITE;
            w.bg_stroke = Stroke::new(1.0, LINE);
            w.fg_stroke = Stroke::new(1.5, INK);
            w.corner_radius = CornerRadius::same(11);
            w.expansion = 0.0;
        }
        v.widgets.hovered.bg_stroke = Stroke::new(1.0, MUTED);
        v.widgets.hovered.weak_bg_fill = TRACK;
        s.spacing.item_spacing = vec2(8.0, 8.0);
        s.spacing.button_padding = vec2(12.0, 8.0);
        s.spacing.interact_size.y = 34.0;
        s.spacing.menu_margin = 8.into();
        s.spacing.scroll = egui::style::ScrollStyle::floating();
        s.interaction.tooltip_delay = 0.1;
        s.text_styles.iter_mut().for_each(|(_, f)| f.size = f.size.max(13.5));
    });
}

pub fn text(s: impl Into<String>, size: f32, weight: f32) -> RichText {
    RichText::new(s).size(size).variation(b"wght", weight).variation(b"opsz", size.clamp(17.0, 28.0))
}

pub fn note(s: impl Into<String>) -> RichText {
    text(s, 12.5, 400.0).color(MUTED)
}

/// Text painted at a place, without layout. Returns what it covers.
pub fn put(ui: &Ui, at: egui::Pos2, anchor: Align2, s: &str, size: f32, weight: f32, color: Color32) -> Rect {
    let rich = text(s, size, weight).color(color);
    let galley = egui::WidgetText::from(rich).into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, FontId::proportional(size));
    let rect = anchor.anchor_size(at, galley.size());
    ui.painter().galley(rect.min, galley, color);
    rect
}

fn width(ui: &Ui, s: &str, size: f32, weight: f32) -> f32 {
    egui::WidgetText::from(text(s, size, weight))
        .into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, FontId::proportional(size))
        .size()
        .x
}

fn blend(a: Color32, b: Color32, t: f32) -> Color32 {
    a.lerp_to_gamma(b, t)
}

#[derive(Clone, Copy)]
pub enum Look {
    Primary,
    Dark,
    Plain,
    Line,
}

/// A pill. `off` is the reason why it cannot be pressed now; it shows when the pointer rests on it.
pub fn button(ui: &mut Ui, label: &str, look: Look, size: Vec2, off: Option<&str>) -> Response {
    let font = if size.y > 44.0 { 15.0 } else { 13.5 };
    let wide = if size.x > 0.0 { size.x } else { width(ui, label, font, 590.0) + size.y * 0.9 };
    let (rect, r) = ui.allocate_exact_size(vec2(wide, size.y), if off.is_some() { Sense::hover() } else { Sense::click() });
    r.widget_info(|| WidgetInfo::labeled(Role::Button, off.is_none(), label));
    let warm = ui.ctx().animate_bool_with_time(r.id, r.hovered() && off.is_none(), 0.12);
    let (fill, ink, stroke) = match look {
        _ if off.is_some() => (Color32::from_rgb(0xdd, 0xdf, 0xe0), Color32::from_rgb(0x6a, 0x6d, 0x70), Stroke::NONE),
        Look::Primary => (blend(BLUE, Color32::from_rgb(0x25, 0x52, 0xc8), warm), WHITE, Stroke::NONE),
        Look::Dark => (blend(INK, Color32::from_rgb(0x3a, 0x3c, 0x38), warm), WHITE, Stroke::NONE),
        Look::Plain => (blend(WHITE, TRACK, warm), INK, Stroke::NONE),
        Look::Line => (blend(Color32::TRANSPARENT, TRACK, warm), INK, Stroke::new(1.0, blend(LINE, MUTED, warm))),
    };
    let shrink = if r.is_pointer_button_down_on() { 1.0 } else { 0.0 };
    ui.painter().rect(rect.shrink(shrink), size.y / 2.0, fill, stroke, StrokeKind::Inside);
    focus_ring(ui, &r, size.y / 2.0);
    put(ui, rect.center(), Align2::CENTER_CENTER, label, font, 590.0, ink);
    match off {
        Some(why) => r.on_hover_cursor(CursorIcon::NotAllowed).on_hover_text(note(why).color(INK)),
        None => r.on_hover_cursor(CursorIcon::PointingHand),
    }
}

fn focus_ring(ui: &Ui, r: &Response, radius: f32) {
    if r.has_focus() {
        ui.painter().rect_stroke(r.rect.expand(2.0), radius + 2.0, Stroke::new(2.0, BLUE), StrokeKind::Outside);
    }
}

/// Choices side by side; the dark thumb slides to the chosen one.
pub fn segments<T: Copy + PartialEq>(ui: &mut Ui, id: &str, track: Color32, wide: Option<f32>, options: &[(T, &str)], value: &mut T) {
    let (font, tall, pad) = (13.0, 36.0, 3.0);
    let widths: Vec<f32> = match wide {
        Some(w) => vec![(w - 2.0 * pad) / options.len() as f32; options.len()],
        None => options.iter().map(|o| width(ui, o.1, font, 590.0) + 26.0).collect(),
    };
    let (rect, _) = ui.allocate_exact_size(vec2(widths.iter().sum::<f32>() + 2.0 * pad, tall), Sense::hover());
    ui.painter().rect_filled(rect, tall / 2.0, track);
    let id = ui.scope_id().with(id);
    let mut x = rect.left() + pad;
    let mut cells = Vec::new();
    for (k, (option, label)) in options.iter().enumerate() {
        let cell = Rect::from_min_size(egui::pos2(x, rect.top() + pad), vec2(widths[k], tall - 2.0 * pad));
        let r = ui.interact(cell, id.with(k), Sense::click()).on_hover_cursor(CursorIcon::PointingHand);
        r.widget_info(|| WidgetInfo::selected(Role::RadioButton, true, *option == *value, *label));
        if r.clicked() {
            *value = *option;
        }
        focus_ring(ui, &r, cell.height() / 2.0);
        cells.push(cell);
        x += widths[k];
    }
    let at = options.iter().position(|o| o.0 == *value).unwrap_or(0);
    let left = ui.ctx().animate_value_with_time(id.with("left"), cells[at].left() - rect.left(), 0.16) + rect.left();
    let w = ui.ctx().animate_value_with_time(id.with("width"), widths[at], 0.16);
    let thumb = Rect::from_min_size(egui::pos2(left, rect.top() + pad), vec2(w, tall - 2.0 * pad));
    ui.painter().rect_filled(thumb, thumb.height() / 2.0, INK);
    for (cell, (option, label)) in cells.iter().zip(options) {
        put(ui, cell.center(), Align2::CENTER_CENTER, label, font, 560.0, if *option == *value { WHITE } else { INK });
    }
}

pub fn switch(ui: &mut Ui, label: &str, on: &mut bool) -> Response {
    let (rect, mut r) = ui.allocate_exact_size(vec2(42.0, 25.0), Sense::click());
    if r.clicked() {
        *on = !*on;
        r.mark_changed();
    }
    r.widget_info(|| WidgetInfo::selected(Role::CheckBox, true, *on, label));
    let t = ui.ctx().animate_bool_with_time(r.id, *on, 0.14);
    let radius = rect.height() / 2.0;
    ui.painter().rect_filled(rect, radius, blend(Color32::from_rgb(0xcf, 0xd1, 0xca), BLUE, t));
    let x = egui::lerp(rect.left() + radius..=rect.right() - radius, t);
    ui.painter().circle_filled(egui::pos2(x, rect.center().y), radius - 2.5, WHITE);
    focus_ring(ui, &r, radius);
    r.on_hover_cursor(CursorIcon::PointingHand)
}

/// A line with its name (and a short explanation) on the left and a control on the right.
pub fn row<R>(ui: &mut Ui, label: &str, about: &str, control: impl FnOnce(&mut Ui) -> R) -> R {
    let full = ui.available_width();
    let lay = |s: egui::RichText, size: f32| {
        egui::WidgetText::from(s).into_galley(ui, Some(egui::TextWrapMode::Wrap), full - 134.0, FontId::proportional(size))
    };
    let title = lay(text(label, 13.5, 480.0), 13.5);
    let more = (!about.is_empty()).then(|| lay(note(about), 12.5));
    let tall = title.size().y + more.as_ref().map_or(0.0, |m| m.size().y + 1.0);
    let (rect, _) = ui.allocate_exact_size(vec2(full, tall.max(36.0)), Sense::hover());
    let top = rect.left_center() - vec2(0.0, tall / 2.0);
    let below = title.size().y + 1.0;
    ui.painter().galley(top, title, INK);
    if let Some(m) = more {
        ui.painter().galley(top + vec2(0.0, below), m, MUTED);
    }
    let layout = egui::Layout::right_to_left(egui::Align::Center);
    ui.scope_builder(egui::UiBuilder::new().max_rect(rect).layout(layout), control).inner
}

pub fn switch_row(ui: &mut Ui, label: &str, about: &str, on: &mut bool) {
    row(ui, label, about, |ui| switch(ui, label, on));
}

pub fn number(ui: &mut Ui, value: &mut String, hint: &str) {
    ui.add(egui::TextEdit::singleline(value).hint_text(note(hint)).desired_width(96.0).margin(vec2(11.0, 8.0)).align(Align2::RIGHT_CENTER));
}

pub fn choice<T: Copy + PartialEq>(ui: &mut Ui, id: &str, options: &[(T, &str)], value: &mut T) {
    let shown = options.iter().find(|o| o.0 == *value).map_or("", |o| o.1);
    egui::ComboBox::from_id_salt(id).width(106.0).selected_text(text(shown, 13.5, 500.0)).show_ui(ui, |ui| {
        for (option, label) in options {
            ui.selectable_value(value, *option, text(*label, 13.5, 450.0));
        }
    });
}

pub fn heading(ui: &mut Ui, s: &str) {
    ui.add_space(14.0);
    ui.label(text(s, 15.5, 620.0));
    ui.add_space(2.0);
}

/// Soft coloured line of advice, with a button if something can be done about it.
pub fn advice(ui: &mut Ui, s: &str, action: Option<&str>) -> bool {
    let mut pressed = false;
    let fill = if action.is_some() { PEACH } else { SKY };
    egui::Frame::new().fill(fill).corner_radius(14).inner_margin(egui::Margin::symmetric(14, 9)).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            let room = ui.available_width() - if action.is_some() { 104.0 } else { 0.0 };
            ui.allocate_ui_with_layout(vec2(room, 30.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.set_min_width(room);
                ui.add(egui::Label::new(text(s, 13.5, 450.0)).wrap());
            });
            if let Some(a) = action {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    pressed = button(ui, a, Look::Plain, vec2(0.0, 32.0), None).clicked();
                });
            }
        });
    });
    pressed
}

/// The round play or pause button.
pub fn play(ui: &mut Ui, playing: bool, label: &str) -> Response {
    let (rect, r) = ui.allocate_exact_size(Vec2::splat(38.0), Sense::click());
    r.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    let warm = ui.ctx().animate_bool_with_time(r.id, r.hovered(), 0.12);
    ui.painter().circle_filled(rect.center(), 19.0, blend(INK, Color32::from_rgb(0x3a, 0x3c, 0x38), warm));
    let c = rect.center();
    if playing {
        for x in [-4.0, 4.0] {
            ui.painter().rect_filled(Rect::from_center_size(c + vec2(x, 0.0), vec2(4.0, 13.0)), 1.0, WHITE);
        }
    } else {
        let points = vec![c + vec2(-4.5, -7.5), c + vec2(8.0, 0.0), c + vec2(-4.5, 7.5)];
        ui.painter().add(egui::Shape::convex_polygon(points, WHITE, Stroke::NONE));
    }
    focus_ring(ui, &r, 19.0);
    r.on_hover_cursor(CursorIcon::PointingHand)
}

/// A line to drag through time; true while someone does.
pub fn timeline(ui: &mut Ui, label: &str, time: &mut f32, length: f32) -> bool {
    let (line, r) = ui.allocate_exact_size(vec2((ui.available_width() - 10.0).max(20.0), 38.0), Sense::click_and_drag());
    r.widget_info(|| WidgetInfo::slider(true, f64::from(*time), label));
    let track = Rect::from_center_size(line.center(), vec2(line.width() - 12.0, 4.0));
    let at = r.interact_pointer_pos().filter(|_| r.dragged() || r.clicked());
    if let Some(p) = at {
        *time = ((p.x - track.left()) / track.width()).clamp(0.0, 0.9999) * length;
    }
    let x = track.left() + track.width() * (*time / length).clamp(0.0, 1.0);
    ui.painter().rect_filled(track, 2.0, TRACK);
    ui.painter().rect_filled(Rect::from_min_max(track.min, egui::pos2(x, track.bottom())), 2.0, BLUE);
    ui.painter().circle(egui::pos2(x, track.center().y), 7.0, WHITE, Stroke::new(2.0, BLUE));
    at.is_some()
}
