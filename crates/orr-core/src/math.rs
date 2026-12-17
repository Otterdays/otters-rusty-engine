//! Math conventions for OttersRustyEngine (DESIGN §4.10, §11).
//! World: +Y up, 1 unit = 1 meter. Right-handed. Clip space: Vulkan (Y down, reversed-Z, infinite far).

use glam::{Mat4, Vec3};

/// Infinite-far reversed-Z perspective projection for Vulkan: near → 1, infinity → 0.
/// Y is flipped for Vulkan's downward NDC.
pub fn proj_infinite_reverse_vk(fov_y_rad: f32, aspect: f32, near: f32) -> Mat4 {
    let f = 1.0 / (fov_y_rad * 0.5).tan();
    let cols = [
        [f / aspect, 0.0, 0.0, 0.0], // col 0
        [0.0, -f, 0.0, 0.0],         // col 1 (Y flip)
        [0.0, 0.0, 0.0, -1.0],       // col 2
        [0.0, 0.0, near, 0.0],       // col 3: z_clip = near * w_clip, w_clip = -z_view
    ];
    Mat4::from_cols_array_2d(&cols)
}

/// Right-handed view matrix looking from `eye` along `forward` (camera looks down −Z in view space).
pub fn view_rh(eye: Vec3, forward: Vec3, up: Vec3) -> Mat4 {
    let f = forward.normalize_or_zero();
    let mut r = f.cross(up);
    if r.length_squared() < 1e-10 {
        // Degenerate up vector: pick any perpendicular axis.
        let alt = if f.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        r = f.cross(alt);
    }
    let r = r.normalize();
    let u = r.cross(f);
    let cols = [
        [r.x, u.x, -f.x, 0.0],
        [r.y, u.y, -f.y, 0.0],
        [r.z, u.z, -f.z, 0.0],
        [-r.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
    ];
    Mat4::from_cols_array_2d(&cols)
}
