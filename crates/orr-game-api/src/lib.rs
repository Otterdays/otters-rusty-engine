//! orr-game-api — the stable POD boundary between host and hot-swappable gameplay (DESIGN §4.2).
//! Every type is `#[repr(C)]`, fixed-size, and free of Rust-only layouts.

use core::ffi::c_void;

pub const EFW_ABI_VERSION: u32 = 1;
pub const EFW_STATE_BYTES: usize = 1024 * 1024;

pub const EFW_INPUT_UI_MODE: u32 = 1 << 0;

pub const EFW_SESSION_HEADLIGHTS: u32 = 1 << 0;
pub const EFW_SESSION_COCKPIT: u32 = 1 << 1;

/// Key indices into `EfwFrameInput::keys` bitset.
pub const EFW_KEY_W: u32 = 0;
pub const EFW_KEY_A: u32 = 1;
pub const EFW_KEY_S: u32 = 2;
pub const EFW_KEY_D: u32 = 3;
pub const EFW_KEY_SPACE: u32 = 4;
pub const EFW_KEY_CTRL: u32 = 5;
pub const EFW_KEY_SHIFT: u32 = 6;
pub const EFW_KEY_C: u32 = 7;
pub const EFW_KEY_F: u32 = 8;
pub const EFW_KEY_M: u32 = 9;
pub const EFW_KEY_Q: u32 = 10;
pub const EFW_KEY_E: u32 = 11;
pub const EFW_KEY_R: u32 = 12;
pub const EFW_KEY_UP: u32 = 13;
pub const EFW_KEY_DOWN: u32 = 14;
pub const EFW_KEY_LEFT: u32 = 15;
pub const EFW_KEY_RIGHT: u32 = 16;

#[inline]
pub fn key_bit(index: u32) -> (usize, u32) {
    ((index / 32) as usize, 1u32 << (index % 32))
}

#[inline]
pub fn key_pressed(keys: &[u32; 4], index: u32) -> bool {
    let (w, b) = key_bit(index);
    keys[w] & b != 0
}

#[inline]
pub fn key_set(keys: &mut [u32; 4], index: u32, down: bool) {
    let (w, b) = key_bit(index);
    if down {
        keys[w] |= b;
    } else {
        keys[w] &= !b;
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EfwCamera {
    pub pos: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub fov_y: f32,
    pub exposure: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EfwSub {
    pub pos: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub forward: [f32; 3],
    pub prop_angle: f32,
    pub throttle: f32,
    pub speed: f32,
    pub headlights: f32,
    pub boost: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EfwOcean {
    pub time: f32,
    pub amplitude: f32,
    pub choppiness: f32,
    pub foam: f32,
    pub wind_angle: f32,
    pub wave_scale: f32,
    pub swell: f32,
    pub _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EfwAudio {
    pub throttle: f32,
    pub speed: f32,
    pub depth: f32,
    pub boost: f32,
    pub ping_id: u32,
    pub sonar_pulse: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EfwSession {
    pub sub_pos: [f32; 3],
    pub sub_yaw: f32,
    pub cam_yaw: f32,
    pub cam_pitch: f32,
    pub cam_dist: f32,
    pub flags: u32,
    pub seed: u32,
    pub time: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EfwGameOutput {
    pub camera: EfwCamera,
    pub sub: EfwSub,
    pub ocean: EfwOcean,
    pub audio: EfwAudio,
    pub session: EfwSession,
    pub hud_depth: f32,
    pub hud_speed: f32,
    pub hud_heading: f32,
    pub hud_sonar: f32,
    pub flags: u32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EfwFrameInput {
    pub dt: f32,
    pub time: f64,
    pub keys: [u32; 4],
    pub mouse_dx: f32,
    pub mouse_dy: f32,
    pub mouse_wheel: f32,
    pub viewport: [u32; 2],
    pub flags: u32,
    pub _pad: [u32; 1],
}

impl Default for EfwFrameInput {
    fn default() -> Self {
        Self {
            dt: 1.0 / 60.0,
            time: 0.0,
            keys: [0; 4],
            mouse_dx: 0.0,
            mouse_dy: 0.0,
            mouse_wheel: 0.0,
            viewport: [1600, 900],
            flags: 0,
            _pad: [0],
        }
    }
}

pub type LogFn = extern "C" fn(host: *mut c_void, level: u32, msg: *const u8, len: usize);
pub type EmitAudioFn = extern "C" fn(host: *mut c_void, event: u32, value: f32);

#[repr(C)]
pub struct EfwGameApi {
    pub abi_version: u32,
    pub struct_size: u32,
    pub host: *mut c_void,
    pub log: LogFn,
    pub emit_audio: EmitAudioFn,
}

pub type GameCreateFn = unsafe extern "C" fn(
    api: *const EfwGameApi,
    state: *mut u8,
    state_len: usize,
    initial: *const EfwSession,
) -> *mut c_void;
pub type GameFrameFn =
    unsafe extern "C" fn(ctx: *mut c_void, input: *const EfwFrameInput, out: *mut EfwGameOutput);
pub type GameDestroyFn = unsafe extern "C" fn(ctx: *mut c_void);
