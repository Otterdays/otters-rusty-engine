//! orr-core — shared fundamentals for OttersRustyEngine (DESIGN §4.1).
//! Logging, project path discovery, frame clock, and deterministic math helpers.

use std::path::{Path, PathBuf};
use std::time::Instant;

pub mod math;

/// Initialize logging once. Default filter: info. Override with RUST_LOG.
pub fn init_logging() {
    let _ = env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .format_timestamp_millis()
        .try_init();
}

/// Resolved project/installation layout. No hard-coded absolute paths (DESIGN §8).
#[derive(Clone, Debug)]
pub struct ProjectPaths {
    pub root: PathBuf,
}

impl ProjectPaths {
    pub fn discover() -> Self {
        if let Ok(r) = std::env::var("EFW_ROOT") {
            let p = PathBuf::from(r);
            if p.exists() {
                return Self { root: p };
            }
        }
        let mut starts: Vec<PathBuf> = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                starts.push(dir.to_path_buf());
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            starts.push(cwd);
        }
        for start in starts {
            let mut cur: Option<&Path> = Some(start.as_path());
            while let Some(c) = cur {
                if c.join("shaders").is_dir() {
                    return Self {
                        root: c.to_path_buf(),
                    };
                }
                cur = c.parent();
            }
        }
        Self {
            root: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
        }
    }

    pub fn shaders_dir(&self) -> PathBuf {
        self.root.join("shaders")
    }

    pub fn state_dir(&self) -> PathBuf {
        self.root.join("state")
    }

    pub fn spv_dir(&self) -> PathBuf {
        self.state_dir().join("spv")
    }

    pub fn dist_dir(&self) -> PathBuf {
        self.root.join("dist")
    }

    pub fn tools_dir(&self) -> PathBuf {
        self.root.join("tools")
    }

    pub fn slangc(&self) -> PathBuf {
        let p = self
            .tools_dir()
            .join("slang")
            .join("bin")
            .join("slangc.exe");
        if p.exists() {
            p
        } else {
            PathBuf::from("slangc")
        }
    }

    /// Cargo target dir for locating freshly built game DLLs.
    pub fn target_dir(&self) -> PathBuf {
        std::env::var("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| self.root.join("target"))
    }

    pub fn ensure_state_dirs(&self) {
        let _ = std::fs::create_dir_all(self.state_dir());
        let _ = std::fs::create_dir_all(self.spv_dir());
    }
}

/// Frame-rate independent frame clock with smoothed delta (DESIGN §4.10).
pub struct FrameClock {
    last: Instant,
    start: Instant,
    pub frame: u64,
    pub fps_smoothed: f32,
}

impl FrameClock {
    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            last: now,
            start: now,
            frame: 0,
            fps_smoothed: 60.0,
        }
    }

    /// Returns clamped delta seconds.
    pub fn tick(&mut self) -> f32 {
        let now = Instant::now();
        let raw = now.duration_since(self.last).as_secs_f32();
        self.last = now;
        self.frame += 1;
        let dt = raw.clamp(0.0001, 0.1);
        if raw > 0.0 {
            let inst_fps = 1.0 / raw;
            self.fps_smoothed += (inst_fps.min(240.0) - self.fps_smoothed) * 0.05;
        }
        dt
    }

    pub fn elapsed(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }
}

/// Exponential smoothing factor, frame-rate independent.
pub fn damp(current: f32, target: f32, lambda: f32, dt: f32) -> f32 {
    target + (current - target) * (-lambda * dt).exp()
}

pub fn damp_vec3(current: [f32; 3], target: [f32; 3], lambda: f32, dt: f32) -> [f32; 3] {
    let a = (-lambda * dt).exp();
    [
        target[0] + (current[0] - target[0]) * a,
        target[1] + (current[1] - target[1]) * a,
        target[2] + (current[2] - target[2]) * a,
    ]
}
