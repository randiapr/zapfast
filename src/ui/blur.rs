//! Privacy blur over sensitive chat list and conversation regions.
//!
//! egui has no built-in Gaussian blur primitive, so this uses an OpenGL paint
//! callback (following [`super::glass`]) to blur already-painted regions in
//! place with a multi-pass separable Gaussian filter and an anti-aliased
//! rounded-rectangle mask. Render targets grow on demand in 64-pixel buckets
//! so blurring many bubbles and chat rows in one frame avoids per-call GPU
//! texture reallocations. If a legacy OpenGL context cannot compile the
//! shaders, drawing falls back to an opaque rounded cover so privacy never
//! fails open.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use eframe::egui_glow;
use eframe::glow::{self, HasContext};
use egui::{CornerRadius, Rect};

use crate::settings::BlurMode;
use crate::theme::Palette;

/// Separable horizontal + vertical Gaussian passes over the downscaled copy.
/// Three passes at ~1/3 logical resolution make text and faces illegible on
/// both 1x and HiDPI screens.
const PASSES: usize = 3;
/// Capacity growth quantum for scratch render targets, in physical pixels.
const BUCKET: i32 = 64;

const GL_UNKNOWN: u8 = 0;
const GL_AVAILABLE: u8 = 1;
const GL_UNAVAILABLE: u8 = 2;

/// Whether the current graphics context can run the privacy blur shaders.
static GL_STATUS: AtomicU8 = AtomicU8::new(GL_UNKNOWN);

/// Objects for the active OpenGL context, kept with an `Arc` to the context so
/// a reopened window from the tray never reuses dead framebuffers (#638).
static PRIVACY_BLUR: Mutex<Option<(Arc<glow::Context>, Option<BlurPipeline>)>> = Mutex::new(None);

/// Whether an item occupying `hover_rect` should be blurred under `mode`.
pub fn should_blur(ui: &egui::Ui, mode: BlurMode, hover_rect: Rect) -> bool {
    match mode {
        BlurMode::Off => false,
        BlurMode::All => true,
        BlurMode::OnHover => !is_hovered(ui, hover_rect),
    }
}

/// Whether the pointer currently rests over the visible portion of `rect` on
/// `ui`'s own layer (not covered by a popup, menu, or modal).
pub fn is_hovered(ui: &egui::Ui, rect: Rect) -> bool {
    if !ui.is_enabled() {
        return false;
    }
    let screen_rect = super::mirror::place(ui, rect);
    let visible = screen_rect.intersect(ui.clip_rect());
    if !visible.is_positive() {
        return false;
    }
    let Some(pointer) = ui.ctx().input(|input| input.pointer.hover_pos()) else {
        return false;
    };
    visible.contains(pointer)
        && ui
            .ctx()
            .layer_id_at(pointer)
            .is_none_or(|layer| layer == ui.layer_id())
}

/// Blurs `blur_rect` with rounded corners of `radius` points if `hover_rect`
/// should be blurred under `mode`. Returns `true` when blurred.
pub fn cover(
    ui: &egui::Ui,
    mode: BlurMode,
    palette: &Palette,
    blur_rect: Rect,
    hover_rect: Rect,
    radius: f32,
) -> bool {
    if !should_blur(ui, mode, hover_rect) {
        return false;
    }
    paint(ui, palette, blur_rect, radius);
    true
}

/// Paints a privacy blur over `rect` with corner radius `radius` (in points).
pub fn paint(ui: &egui::Ui, palette: &Palette, rect: Rect, radius: f32) {
    if !rect.is_positive() || !ui.is_rect_visible(rect) {
        return;
    }
    #[cfg(test)]
    record_rect(ui.ctx(), super::mirror::place(ui, rect));

    if GL_STATUS.load(Ordering::Relaxed) == GL_UNAVAILABLE {
        let clamped = radius.clamp(0.0, 255.0).round() as u8;
        let fill = if palette.dark {
            palette.surface
        } else {
            palette.surface_active
        };
        ui.painter()
            .rect_filled(rect, CornerRadius::same(clamped), fill);
        return;
    }

    let ctx = ui.ctx().clone();
    ui.painter().add(shape(rect, radius, ctx));
}

/// Resets per-frame recorded blur rects for headless tests.
#[cfg(test)]
pub(crate) fn begin_frame(ctx: &egui::Context) {
    ctx.data_mut(|data| {
        data.insert_temp(test_rects_id(), Vec::<Rect>::new());
    });
}

/// Returns all screen rects that received a privacy blur during the last frame.
#[cfg(test)]
pub(crate) fn painted_rects(ctx: &egui::Context) -> Vec<Rect> {
    ctx.data(|data| data.get_temp::<Vec<Rect>>(test_rects_id()))
        .unwrap_or_default()
}

#[cfg(test)]
fn record_rect(ctx: &egui::Context, rect: Rect) {
    ctx.data_mut(|data| {
        data.get_temp_mut_or_default::<Vec<Rect>>(test_rects_id())
            .push(rect);
    });
}

#[cfg(test)]
fn test_rects_id() -> egui::Id {
    egui::Id::unique("privacy-blur-rects")
}

fn shape(rect: Rect, radius: f32, ctx: egui::Context) -> egui::Shape {
    egui::Shape::Callback(egui::PaintCallback {
        rect,
        callback: Arc::new(egui_glow::CallbackFn::new(move |info, painter| {
            let radius_px = (radius * info.pixels_per_point).max(0.0);
            let gl = painter.gl();
            let mut slot = PRIVACY_BLUR.lock().unwrap_or_else(|p| p.into_inner());
            if is_stale(slot.as_ref().map(|(made_for, _)| made_for), gl) {
                // SAFETY: called on the painting thread with its context current.
                let pipeline = unsafe { BlurPipeline::new(gl) };
                if pipeline.is_some() {
                    GL_STATUS.store(GL_AVAILABLE, Ordering::Relaxed);
                } else {
                    GL_STATUS.store(GL_UNAVAILABLE, Ordering::Relaxed);
                    // Trigger one immediate repaint so the opaque cover fallback
                    // paints without waiting for user input.
                    ctx.request_repaint();
                }
                *slot = Some((Arc::clone(gl), pipeline));
            }
            if let Some((_, Some(pipeline))) = slot.as_mut() {
                // SAFETY: as above.
                unsafe { pipeline.blur(gl, &info, radius_px) };
            }
        })),
    })
}

fn is_stale<T>(made_for: Option<&Arc<T>>, context: &Arc<T>) -> bool {
    made_for.is_none_or(|made_for| !Arc::ptr_eq(made_for, context))
}

fn bucket_size(needed: i32) -> i32 {
    let needed = needed.max(1);
    ((needed + BUCKET - 1) / BUCKET) * BUCKET
}

struct BlurPipeline {
    blur: glow::Program,
    compose: glow::Program,
    vao: glow::VertexArray,
    sharp: Target,
    small: [Target; 2],
}

struct Target {
    texture: glow::Texture,
    framebuffer: glow::Framebuffer,
    capacity: (i32, i32),
}

const VERTEX: &str = r"
out vec2 v_uv;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    v_uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
";

/// Nine-tap separable Gaussian folded into five linear texture samples,
/// clamped strictly to the active sub-region of the scratch texture.
const BLUR: &str = r"
uniform sampler2D u_texture;
uniform vec2 u_scale;
uniform vec2 u_step;
uniform vec2 u_uv_min;
uniform vec2 u_uv_max;
in vec2 v_uv;
out vec4 o_color;
void main() {
    vec2 uv = v_uv * u_scale;
    vec2 near = u_step * 1.3846153846;
    vec2 far = u_step * 3.2307692308;
    vec2 n_pos = clamp(uv + near, u_uv_min, u_uv_max);
    vec2 n_neg = clamp(uv - near, u_uv_min, u_uv_max);
    vec2 f_pos = clamp(uv + far, u_uv_min, u_uv_max);
    vec2 f_neg = clamp(uv - far, u_uv_min, u_uv_max);
    vec2 center = clamp(uv, u_uv_min, u_uv_max);
    o_color = texture(u_texture, center) * 0.2270270270
        + (texture(u_texture, n_pos) + texture(u_texture, n_neg)) * 0.3162162162
        + (texture(u_texture, f_pos) + texture(u_texture, f_neg)) * 0.0702702703;
}
";

/// Composites the blurred sub-region over the sharp copy inside an
/// anti-aliased rounded rectangle defined in framebuffer pixel coordinates.
const COMPOSE: &str = r"
uniform sampler2D u_sharp;
uniform sampler2D u_blur;
uniform vec2 u_sharp_scale;
uniform vec2 u_sharp_min;
uniform vec2 u_sharp_max;
uniform vec2 u_blur_scale;
uniform vec2 u_blur_min;
uniform vec2 u_blur_max;
uniform vec2 u_visible_origin;
uniform vec2 u_visible_size;
uniform vec2 u_rect_origin;
uniform vec2 u_rect_size;
uniform float u_radius;
in vec2 v_uv;
out vec4 o_color;
void main() {
    vec2 sharp_uv = clamp(v_uv * u_sharp_scale, u_sharp_min, u_sharp_max);
    vec2 blur_uv = clamp(v_uv * u_blur_scale, u_blur_min, u_blur_max);
    vec2 px = u_visible_origin + v_uv * u_visible_size;
    vec2 center = u_rect_origin + u_rect_size * 0.5;
    vec2 half_size = u_rect_size * 0.5;
    float r = clamp(u_radius, 0.0, min(half_size.x, half_size.y));
    vec2 q = abs(px - center) - (half_size - vec2(r));
    float dist = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
    float mask = 1.0 - smoothstep(-0.75, 0.75, dist);
    o_color = mix(texture(u_sharp, sharp_uv), texture(u_blur, blur_uv), mask);
}
";

impl BlurPipeline {
    unsafe fn new(gl: &glow::Context) -> Option<Self> {
        let version = egui_glow::ShaderVersion::get(gl);
        if !version.is_new_shader_interface() {
            log::info!("privacy blur unavailable: {version:?} shaders");
            return None;
        }
        let header = version.version_declaration();
        unsafe {
            let blur = program(gl, header, BLUR)?;
            let compose = program(gl, header, COMPOSE)?;
            let vao = gl.create_vertex_array().ok()?;
            Some(Self {
                blur,
                compose,
                vao,
                sharp: Target::new(gl)?,
                small: [Target::new(gl)?, Target::new(gl)?],
            })
        }
    }

    unsafe fn blur(&mut self, gl: &glow::Context, info: &egui::PaintCallbackInfo, radius_px: f32) {
        let region = info.viewport_in_pixels();
        let clip = info.clip_rect_in_pixels();
        let fb_w = info.screen_size_px[0] as i32;
        let fb_h = info.screen_size_px[1] as i32;

        // Strictly intersect with clip_rect and framebuffer bounds so we never
        // read out of bounds or pull adjacent UI chrome into a scrolled item.
        let vx0 = region.left_px.max(clip.left_px).max(0);
        let vy0 = region.from_bottom_px.max(clip.from_bottom_px).max(0);
        let vx1 = (region.left_px + region.width_px)
            .min(clip.left_px + clip.width_px)
            .min(fb_w);
        let vy1 = (region.from_bottom_px + region.height_px)
            .min(clip.from_bottom_px + clip.height_px)
            .min(fb_h);
        let (vw, vh) = (vx1 - vx0, vy1 - vy0);
        if vw <= 0 || vh <= 0 || region.width_px <= 0 || region.height_px <= 0 {
            return;
        }

        // Scale downscale factor with DPI so blur width in logical points stays
        // consistent on 1x displays and 2x Retina displays alike.
        let downscale = (3.0 * info.pixels_per_point).round().clamp(2.0, 8.0) as i32;
        let small = ((vw / downscale).max(1), (vh / downscale).max(1));

        unsafe {
            let screen = gl.get_parameter_framebuffer(glow::DRAW_FRAMEBUFFER_BINDING);
            self.sharp.ensure_capacity(gl, (vw, vh));
            for target in &mut self.small {
                target.ensure_capacity(gl, small);
            }
            let (sharp_cw, sharp_ch) = self.sharp.capacity;
            let (small_cw, small_ch) = self.small[0].capacity;

            gl.disable(glow::SCISSOR_TEST);
            gl.disable(glow::BLEND);
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, screen);

            // Copy sharp visible pixels and downscaled pixels into scratch targets.
            for (target, dst_w, dst_h, filter) in [
                (&self.sharp, vw, vh, glow::NEAREST),
                (&self.small[0], small.0, small.1, glow::LINEAR),
            ] {
                gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(target.framebuffer));
                gl.blit_framebuffer(
                    vx0,
                    vy0,
                    vx1,
                    vy1,
                    0,
                    0,
                    dst_w,
                    dst_h,
                    glow::COLOR_BUFFER_BIT,
                    filter,
                );
            }

            // Separable Gaussian passes over the active sub-region.
            gl.bind_vertex_array(Some(self.vao));
            gl.use_program(Some(self.blur));
            gl.active_texture(glow::TEXTURE0);
            let blur_u = |name| gl.get_uniform_location(self.blur, name);
            gl.uniform_1_i32(blur_u("u_texture").as_ref(), 0);
            gl.uniform_2_f32(
                blur_u("u_scale").as_ref(),
                small.0 as f32 / small_cw as f32,
                small.1 as f32 / small_ch as f32,
            );
            gl.uniform_2_f32(
                blur_u("u_uv_min").as_ref(),
                0.5 / small_cw as f32,
                0.5 / small_ch as f32,
            );
            gl.uniform_2_f32(
                blur_u("u_uv_max").as_ref(),
                (small.0 as f32 - 0.5) / small_cw as f32,
                (small.1 as f32 - 0.5) / small_ch as f32,
            );
            let step = blur_u("u_step");
            gl.viewport(0, 0, small.0, small.1);

            for _ in 0..PASSES {
                for (from, to, direction) in [(0, 1, (1.0, 0.0)), (1, 0, (0.0, 1.0))] {
                    gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(self.small[to].framebuffer));
                    gl.bind_texture(glow::TEXTURE_2D, Some(self.small[from].texture));
                    gl.uniform_2_f32(
                        step.as_ref(),
                        direction.0 / small_cw as f32,
                        direction.1 / small_ch as f32,
                    );
                    gl.draw_arrays(glow::TRIANGLES, 0, 3);
                }
            }

            // Composite back onto the screen framebuffer with rounded-rect mask.
            gl.bind_framebuffer(glow::FRAMEBUFFER, screen);
            gl.viewport(vx0, vy0, vw, vh);
            gl.enable(glow::SCISSOR_TEST);
            gl.scissor(vx0, vy0, vw, vh);
            gl.use_program(Some(self.compose));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.sharp.texture));
            gl.active_texture(glow::TEXTURE1);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.small[0].texture));
            let comp_u = |name| gl.get_uniform_location(self.compose, name);
            gl.uniform_1_i32(comp_u("u_sharp").as_ref(), 0);
            gl.uniform_1_i32(comp_u("u_blur").as_ref(), 1);
            gl.uniform_2_f32(
                comp_u("u_sharp_scale").as_ref(),
                vw as f32 / sharp_cw as f32,
                vh as f32 / sharp_ch as f32,
            );
            gl.uniform_2_f32(
                comp_u("u_sharp_min").as_ref(),
                0.5 / sharp_cw as f32,
                0.5 / sharp_ch as f32,
            );
            gl.uniform_2_f32(
                comp_u("u_sharp_max").as_ref(),
                (vw as f32 - 0.5) / sharp_cw as f32,
                (vh as f32 - 0.5) / sharp_ch as f32,
            );
            gl.uniform_2_f32(
                comp_u("u_blur_scale").as_ref(),
                small.0 as f32 / small_cw as f32,
                small.1 as f32 / small_ch as f32,
            );
            gl.uniform_2_f32(
                comp_u("u_blur_min").as_ref(),
                0.5 / small_cw as f32,
                0.5 / small_ch as f32,
            );
            gl.uniform_2_f32(
                comp_u("u_blur_max").as_ref(),
                (small.0 as f32 - 0.5) / small_cw as f32,
                (small.1 as f32 - 0.5) / small_ch as f32,
            );
            gl.uniform_2_f32(comp_u("u_visible_origin").as_ref(), vx0 as f32, vy0 as f32);
            gl.uniform_2_f32(comp_u("u_visible_size").as_ref(), vw as f32, vh as f32);
            gl.uniform_2_f32(
                comp_u("u_rect_origin").as_ref(),
                region.left_px as f32,
                region.from_bottom_px as f32,
            );
            gl.uniform_2_f32(
                comp_u("u_rect_size").as_ref(),
                region.width_px as f32,
                region.height_px as f32,
            );
            gl.uniform_1_f32(comp_u("u_radius").as_ref(), radius_px);
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, None);
        }
    }
}

impl Target {
    unsafe fn new(gl: &glow::Context) -> Option<Self> {
        unsafe {
            let texture = gl.create_texture().ok()?;
            gl.bind_texture(glow::TEXTURE_2D, Some(texture));
            for (parameter, value) in [
                (glow::TEXTURE_MIN_FILTER, glow::LINEAR),
                (glow::TEXTURE_MAG_FILTER, glow::LINEAR),
                (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE),
                (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
            ] {
                gl.tex_parameter_i32(glow::TEXTURE_2D, parameter, value as i32);
            }
            gl.bind_texture(glow::TEXTURE_2D, None);
            let framebuffer = gl.create_framebuffer().ok()?;
            Some(Self {
                texture,
                framebuffer,
                capacity: (0, 0),
            })
        }
    }

    /// Grows the backing texture to at least `needed` pixels, rounded to
    /// [`BUCKET`] multiples, so varying widget sizes never reallocate textures.
    unsafe fn ensure_capacity(&mut self, gl: &glow::Context, needed: (i32, i32)) {
        if needed.0 <= self.capacity.0 && needed.1 <= self.capacity.1 {
            return;
        }
        let next = (
            self.capacity.0.max(bucket_size(needed.0)),
            self.capacity.1.max(bucket_size(needed.1)),
        );
        self.capacity = next;
        unsafe {
            gl.bind_texture(glow::TEXTURE_2D, Some(self.texture));
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA8 as i32,
                next.0,
                next.1,
                0,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(None),
            );
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(self.framebuffer));
            gl.framebuffer_texture_2d(
                glow::DRAW_FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(self.texture),
                0,
            );
            gl.bind_texture(glow::TEXTURE_2D, None);
        }
    }
}

unsafe fn program(gl: &glow::Context, header: &str, fragment: &str) -> Option<glow::Program> {
    unsafe {
        let program = gl.create_program().ok()?;
        let mut shaders = Vec::new();
        for (kind, source) in [
            (glow::VERTEX_SHADER, VERTEX),
            (glow::FRAGMENT_SHADER, fragment),
        ] {
            let shader = gl.create_shader(kind).ok()?;
            gl.shader_source(shader, &format!("{header}{source}"));
            gl.compile_shader(shader);
            if !gl.get_shader_compile_status(shader) {
                log::warn!("privacy blur shader: {}", gl.get_shader_info_log(shader));
                return None;
            }
            gl.attach_shader(program, shader);
            shaders.push(shader);
        }
        gl.link_program(program);
        for shader in shaders {
            gl.detach_shader(program, shader);
            gl.delete_shader(shader);
        }
        if !gl.get_program_link_status(program) {
            log::warn!("privacy blur program: {}", gl.get_program_info_log(program));
            return None;
        }
        Some(program)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_size_rounds_up_to_multiples_of_64() {
        assert_eq!(bucket_size(0), 64);
        assert_eq!(bucket_size(1), 64);
        assert_eq!(bucket_size(64), 64);
        assert_eq!(bucket_size(65), 128);
        assert_eq!(bucket_size(190), 192);
    }

    #[test]
    fn stale_context_check_tracks_arc_identity() {
        let first = Arc::new(1);
        assert!(is_stale(None, &first));
        assert!(!is_stale(Some(&first), &first));
        assert!(!is_stale(Some(&first), &Arc::clone(&first)));
        assert!(is_stale(Some(&first), &Arc::new(1)));
    }
}
