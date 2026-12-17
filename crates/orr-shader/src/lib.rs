//! orr-shader — Slang → SPIR-V compilation and hot-reload support (DESIGN §4.13, §4.14).
//! M4 uses the pinned `slangc` CLI; the Slang compiler API is bound in M5.

use std::path::Path;
use std::process::Command;

#[derive(Clone, Copy, Debug)]
pub struct ShaderStage {
    pub name: &'static str,
    pub source: &'static str,
    pub entry: &'static str,
    pub stage: &'static str,
}

/// All shader stages compiled by the v1 renderer.
pub const STAGES: &[ShaderStage] = &[
    ShaderStage {
        name: "sky_vs",
        source: "sky.slang",
        entry: "skyVS",
        stage: "vertex",
    },
    ShaderStage {
        name: "sky_fs",
        source: "sky.slang",
        entry: "skyFS",
        stage: "fragment",
    },
    ShaderStage {
        name: "ocean_vs",
        source: "ocean.slang",
        entry: "oceanVS",
        stage: "vertex",
    },
    ShaderStage {
        name: "ocean_fs",
        source: "ocean.slang",
        entry: "oceanFS",
        stage: "fragment",
    },
    ShaderStage {
        name: "sub_vs",
        source: "submarine.slang",
        entry: "subVS",
        stage: "vertex",
    },
    ShaderStage {
        name: "sub_fs",
        source: "submarine.slang",
        entry: "subFS",
        stage: "fragment",
    },
    ShaderStage {
        name: "glass_vs",
        source: "glass.slang",
        entry: "glassVS",
        stage: "vertex",
    },
    ShaderStage {
        name: "glass_fs",
        source: "glass.slang",
        entry: "glassFS",
        stage: "fragment",
    },
    ShaderStage {
        name: "particle_vs",
        source: "particles.slang",
        entry: "particleVS",
        stage: "vertex",
    },
    ShaderStage {
        name: "particle_fs",
        source: "particles.slang",
        entry: "particleFS",
        stage: "fragment",
    },
    ShaderStage {
        name: "post_vs",
        source: "post.slang",
        entry: "postVS",
        stage: "vertex",
    },
    ShaderStage {
        name: "post_fs",
        source: "post.slang",
        entry: "postFS",
        stage: "fragment",
    },
    ShaderStage {
        name: "ui_vs",
        source: "ui.slang",
        entry: "uiVS",
        stage: "vertex",
    },
    ShaderStage {
        name: "ui_fs",
        source: "ui.slang",
        entry: "uiFS",
        stage: "fragment",
    },
];

pub fn stage_by_name(name: &str) -> Option<&'static ShaderStage> {
    STAGES.iter().find(|s| s.name == name)
}

/// Compile one stage with slangc into `state/spv/<name>.spv` and return the SPIR-V words as bytes.
pub fn compile(root: &Path, stage: &ShaderStage) -> Result<Vec<u8>, String> {
    let src = root.join("shaders").join(stage.source);
    if !src.exists() {
        return Err(format!("shader source missing: {}", src.display()));
    }
    let out_dir = root.join("state").join("spv");
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir spv: {e}"))?;
    let out_path = out_dir.join(format!("{}.spv", stage.name));
    let slangc = {
        let p = root
            .join("tools")
            .join("slang")
            .join("bin")
            .join("slangc.exe");
        if p.exists() {
            p
        } else {
            std::path::PathBuf::from("slangc")
        }
    };
    let output = Command::new(&slangc)
        .arg(&src)
        .args([
            "-target",
            "spirv",
            "-entry",
            stage.entry,
            "-stage",
            stage.stage,
        ])
        .arg("-emit-spirv-directly")
        .arg("-matrix-layout-column-major")
        .arg("-I")
        .arg(root.join("shaders"))
        .arg("-o")
        .arg(&out_path)
        .output()
        .map_err(|e| format!("failed to run slangc ({}): {e}", slangc.display()))?;
    if !output.status.success() {
        let mut msg = String::new();
        msg.push_str(&String::from_utf8_lossy(&output.stdout));
        msg.push_str(&String::from_utf8_lossy(&output.stderr));
        let trimmed = msg.trim();
        let short = if trimmed.is_empty() {
            format!("slangc exited with {}", output.status)
        } else {
            trimmed.lines().take(12).collect::<Vec<_>>().join("\n")
        };
        return Err(format!("[{}:{}] {}", stage.source, stage.entry, short));
    }
    let bytes = std::fs::read(&out_path).map_err(|e| format!("read spv: {e}"))?;
    if bytes.len() < 4 || bytes.len() % 4 != 0 {
        return Err(format!("invalid SPIR-V output for {}", stage.name));
    }
    Ok(bytes)
}

/// Load a previously compiled SPIR-V from any known cache location (for dist builds without slangc).
pub fn load_cached(root: &Path, name: &str) -> Option<Vec<u8>> {
    let candidates = [
        root.join("state").join("spv").join(format!("{name}.spv")),
        root.join("spv").join(format!("{name}.spv")),
        root.join("dist").join("spv").join(format!("{name}.spv")),
        root.join("shaders").join("spv").join(format!("{name}.spv")),
    ];
    for c in candidates {
        if let Ok(b) = std::fs::read(&c) {
            if b.len() >= 4 && b.len() % 4 == 0 {
                return Some(b);
            }
        }
    }
    None
}

/// Result for every stage, compiled in parallel.
pub struct CompileReport {
    pub results: Vec<(&'static str, Result<Vec<u8>, String>)>,
}

impl CompileReport {
    pub fn ok_count(&self) -> usize {
        self.results.iter().filter(|(_, r)| r.is_ok()).count()
    }
    pub fn errors(&self) -> Vec<String> {
        self.results
            .iter()
            .filter_map(|(n, r)| r.as_ref().err().map(|e| format!("{n}: {e}")))
            .collect()
    }
}

/// Compile every stage in parallel. If slangc is unavailable, falls back to cached SPIR-V.
pub fn compile_all(root: &Path) -> CompileReport {
    compile_all_inner(root, true)
}

/// Like [`compile_all`] but never falls back to cached SPIR-V: hot reload must surface errors.
pub fn compile_all_strict(root: &Path) -> CompileReport {
    compile_all_inner(root, false)
}

fn compile_all_inner(root: &Path, allow_cache_fallback: bool) -> CompileReport {
    let root = root.to_path_buf();
    let handles: Vec<_> = STAGES
        .iter()
        .map(|stage| {
            let root = root.clone();
            std::thread::spawn(move || {
                let res = match compile(&root, stage) {
                    Ok(b) => Ok(b),
                    Err(e) => {
                        // Fallback for shipping folders without the Slang toolchain.
                        if allow_cache_fallback {
                            if let Some(cached) = load_cached(&root, stage.name) {
                                log::warn!(
                                    "slangc unavailable for {} ({e}); using cached SPIR-V",
                                    stage.name
                                );
                                Ok(cached)
                            } else {
                                Err(e)
                            }
                        } else {
                            Err(e)
                        }
                    }
                };
                (stage.name, res)
            })
        })
        .collect();
    let mut results = Vec::with_capacity(handles.len());
    for h in handles {
        match h.join() {
            Ok(r) => results.push(r),
            Err(_) => results.push((
                "unknown",
                Err("shader compiler thread panicked".to_string()),
            )),
        }
    }
    CompileReport { results }
}

/// Compile a single stage and return (name, result). Used by the hot-reload watcher.
pub fn recompile_stage(root: &Path, name: &str) -> Option<(&'static str, Result<Vec<u8>, String>)> {
    let stage = stage_by_name(name)?;
    Some((stage.name, compile(root, stage)))
}
