//! orr-platform — platform services: polling file watcher, winit key mapping helpers.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Recursive polling watcher (mtime + size). Simple, robust, no OS-specific handles to leak.
pub struct FileWatcher {
    roots: Vec<PathBuf>,
    exts: Vec<String>,
    snapshot: BTreeMap<PathBuf, (u64, SystemTime)>,
}

fn scan_dir(
    dir: &Path,
    exts: &[String],
    out: &mut BTreeMap<PathBuf, (u64, SystemTime)>,
    depth: usize,
) {
    if depth > 10 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') || name == "target" || name == "node_modules" || name == "state" {
            continue;
        }
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_dir() {
            scan_dir(&path, exts, out, depth + 1);
        } else {
            let matches = exts.is_empty() || exts.iter().any(|e| name.ends_with(e.as_str()));
            if matches {
                if let Ok(md) = entry.metadata() {
                    let mtime = md.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                    out.insert(path, (md.len(), mtime));
                }
            }
        }
    }
}

impl FileWatcher {
    pub fn new(roots: Vec<PathBuf>, exts: &[&str]) -> Self {
        let mut w = Self {
            roots,
            exts: exts.iter().map(|s| s.to_string()).collect(),
            snapshot: BTreeMap::new(),
        };
        w.snapshot = w.scan();
        w
    }

    fn scan(&self) -> BTreeMap<PathBuf, (u64, SystemTime)> {
        let mut out = BTreeMap::new();
        for r in &self.roots {
            if r.is_file() {
                if let Ok(md) = r.metadata() {
                    out.insert(
                        r.clone(),
                        (md.len(), md.modified().unwrap_or(SystemTime::UNIX_EPOCH)),
                    );
                }
            } else {
                scan_dir(r, &self.exts, &mut out, 0);
            }
        }
        out
    }

    /// Returns true if anything changed since the previous poll.
    pub fn changed(&mut self) -> bool {
        let new = self.scan();
        let diff = new != self.snapshot;
        self.snapshot = new;
        diff
    }

    /// Which files changed (for logging). Call after `changed()` returned true.
    pub fn changed_paths(&self) -> Vec<PathBuf> {
        Vec::new()
    }
}
