//! Procedural geometry for v1 (DESIGN §4.6, §4.8, §4.9, §4.14): no binary assets.
//! Ocean radial clipmap, glass cylinder, and "The Beetle" sleek yellow submarine.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Local2Vertex {
    pub p: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SubVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
    pub mat: [f32; 4], // x rough, y metal, z emissive, w flag (1 prop, 2 headlight lens)
}

#[derive(Clone, Copy)]
pub struct Mat {
    pub rough: f32,
    pub metal: f32,
    pub emis: f32,
    pub flag: f32,
}

const fn mat(rough: f32, metal: f32, emis: f32, flag: f32) -> Mat {
    Mat {
        rough,
        metal,
        emis,
        flag,
    }
}

// Linear-space palette
const YELLOW: [f32; 3] = [1.0, 0.56, 0.035];
const YELLOW_LIGHT: [f32; 3] = [1.0, 0.635, 0.065];
const GRAPHITE: [f32; 3] = [0.045, 0.062, 0.088];
const GRAPHITE_LIGHT: [f32; 3] = [0.085, 0.11, 0.145];
const STEEL: [f32; 3] = [0.33, 0.35, 0.38];
const BRASS: [f32; 3] = [0.62, 0.47, 0.19];
const GLASS: [f32; 3] = [0.014, 0.060, 0.115];
const WARM: [f32; 3] = [1.0, 0.62, 0.26];
const LENS: [f32; 3] = [1.0, 0.88, 0.64];

/// Ocean radial clipmap: geometric ring spacing from 0 to ~28 km, centered on the camera XZ.
pub fn build_ocean_grid() -> (Vec<Local2Vertex>, Vec<u32>) {
    const RINGS: usize = 170;
    const SEG: usize = 192;
    let q: f32 = 1.05;
    let mut verts = Vec::with_capacity((RINGS + 1) * SEG);
    for i in 0..=RINGS {
        let r = 7.0 * (q.powi(i as i32) - 1.0);
        for s in 0..SEG {
            let a = s as f32 / SEG as f32 * std::f32::consts::TAU;
            verts.push(Local2Vertex {
                p: [r * a.cos(), r * a.sin()],
            });
        }
    }
    let mut idx = Vec::with_capacity(RINGS * SEG * 6);
    for i in 0..RINGS {
        for s in 0..SEG {
            let s1 = (s + 1) % SEG;
            let a = (i * SEG + s) as u32;
            let b = (i * SEG + s1) as u32;
            let c = ((i + 1) * SEG + s) as u32;
            let d = ((i + 1) * SEG + s1) as u32;
            idx.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    (verts, idx)
}

/// Glass cylinder arena wall: vertices are (theta, y); radius comes from FrameUniforms.
pub fn build_glass_wall(bottom: f32, top: f32) -> (Vec<Local2Vertex>, Vec<u32>) {
    const SEG: usize = 160;
    let mut verts = Vec::with_capacity((SEG + 1) * 2);
    for s in 0..=SEG {
        let theta = s as f32 / SEG as f32 * std::f32::consts::TAU;
        verts.push(Local2Vertex { p: [theta, bottom] });
        verts.push(Local2Vertex { p: [theta, top] });
    }
    let mut idx = Vec::with_capacity(SEG * 6);
    for s in 0..SEG {
        let a = (s * 2) as u32;
        let b = (s * 2 + 1) as u32;
        let c = ((s + 1) * 2) as u32;
        let d = ((s + 1) * 2 + 1) as u32;
        idx.extend_from_slice(&[a, c, b, b, c, d]);
    }
    (verts, idx)
}

// ------------------------------------------------------------------ submarine

struct MeshBuilder {
    verts: Vec<SubVertex>,
    idx: Vec<u32>,
}

impl MeshBuilder {
    fn new() -> Self {
        Self {
            verts: Vec::with_capacity(4096),
            idx: Vec::with_capacity(8192),
        }
    }

    fn vert(&mut self, pos: Vec3, n: Vec3, color: [f32; 3], m: Mat) -> u32 {
        let id = self.verts.len() as u32;
        self.verts.push(SubVertex {
            pos: pos.to_array(),
            normal: n.normalize_or_zero().to_array(),
            color,
            mat: [m.rough, m.metal, m.emis, m.flag],
        });
        id
    }

    fn quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.idx.extend_from_slice(&[a, b, c, a, c, d]);
    }

    /// Flat quad with outward normal oriented away from `inside`.
    fn flat_quad(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        inside: Vec3,
        color: [f32; 3],
        m: Mat,
    ) {
        let center = (p0 + p1 + p2 + p3) * 0.25;
        let mut n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        let (q0, mut q1, q2, mut q3) = (p0, p1, p2, p3);
        if n.dot(center - inside) < 0.0 {
            n = -n;
            q1 = p3;
            q3 = p1;
        }
        let a = self.vert(q0, n, color, m);
        let b = self.vert(q1, n, color, m);
        let c = self.vert(q2, n, color, m);
        let d = self.vert(q3, n, color, m);
        self.quad(a, b, c, d);
    }

    fn box_(&mut self, center: Vec3, he: Vec3, color: [f32; 3], m: Mat) {
        let c = center;
        let x = Vec3::X * he.x;
        let y = Vec3::Y * he.y;
        let z = Vec3::Z * he.z;
        let corners = [
            c - x - y - z,
            c + x - y - z,
            c + x + y - z,
            c - x + y - z,
            c - x - y + z,
            c + x - y + z,
            c + x + y + z,
            c - x + y + z,
        ];
        let faces = [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [3, 2, 6, 7],
            [1, 2, 6, 5],
            [0, 3, 7, 4],
        ];
        for f in faces {
            self.flat_quad(
                corners[f[0]],
                corners[f[1]],
                corners[f[2]],
                corners[f[3]],
                c,
                color,
                m,
            );
        }
    }

    fn ellipsoid(
        &mut self,
        center: Vec3,
        radii: Vec3,
        lat: usize,
        lon: usize,
        color: [f32; 3],
        m: Mat,
    ) {
        let start = self.verts.len() as u32;
        for i in 0..=lat {
            let theta = -std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * i as f32 / lat as f32;
            let ct = theta.cos();
            let st = theta.sin();
            for j in 0..=lon {
                let phi = std::f32::consts::TAU * j as f32 / lon as f32;
                let unit = Vec3::new(ct * phi.cos(), st, ct * phi.sin());
                let p = center + unit * radii;
                let n = Vec3::new(unit.x / radii.x, unit.y / radii.y, unit.z / radii.z);
                self.vert(p, n, color, m);
            }
        }
        let row = (lon + 1) as u32;
        for i in 0..lat as u32 {
            for j in 0..lon as u32 {
                let a = start + i * row + j;
                let b = a + 1;
                let c = a + row;
                let d = c + 1;
                self.quad(a, b, c, d);
            }
        }
    }

    /// Disc facing `normal` with center `center` and radius `r`.
    fn disc(&mut self, center: Vec3, normal: Vec3, r: f32, seg: usize, color: [f32; 3], m: Mat) {
        let n = normal.normalize_or_zero();
        let helper = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let t = n.cross(helper).normalize();
        let b = n.cross(t);
        let c = self.vert(center, n, color, m);
        for k in 0..seg {
            let a0 = k as f32 / seg as f32 * std::f32::consts::TAU;
            let a1 = (k + 1) as f32 / seg as f32 * std::f32::consts::TAU;
            let p0 = center + (t * a0.cos() + b * a0.sin()) * r;
            let p1 = center + (t * a1.cos() + b * a1.sin()) * r;
            let v0 = self.vert(p0, n, color, m);
            let v1 = self.vert(p1, n, color, m);
            self.idx.extend_from_slice(&[c, v0, v1]);
        }
    }

    /// Loft a closed ring sequence: rings[k] is a loop of points (same length); normals numeric.
    fn loft(&mut self, rings: &[Vec<Vec3>], color: [f32; 3], m: Mat, flip_normal: bool) {
        let nr = rings.len();
        let ns = rings[0].len();
        let start = self.verts.len() as u32;
        for k in 0..nr {
            let kp = k.saturating_sub(1);
            let kn = (k + 1).min(nr - 1);
            for s in 0..ns {
                let sp = (s + ns - 1) % ns;
                let sn = (s + 1) % ns;
                let p = rings[k][s];
                let dp_dk = rings[kn][s] - rings[kp][s];
                let dp_ds = rings[k][sn] - rings[k][sp];
                let mut n = dp_ds.cross(dp_dk);
                if n.length_squared() < 1e-12 {
                    n = p;
                }
                n = n.normalize_or_zero();
                if flip_normal {
                    n = -n;
                }
                self.vert(p, n, color, m);
            }
        }
        let ns32 = ns as u32;
        for k in 0..(nr as u32 - 1) {
            for s in 0..ns32 {
                let s1 = (s + 1) % ns32;
                let a = start + k * ns32 + s;
                let b = start + k * ns32 + s1;
                let c = start + (k + 1) * ns32 + s;
                let d = start + (k + 1) * ns32 + s1;
                self.quad(a, b, c, d);
            }
        }
    }
}

fn hull_point(z: f32, a: f32) -> Vec3 {
    let zn = (z / 4.0).clamp(-1.0, 1.0);
    let base = (1.0 - zn * zn).max(0.0).sqrt();
    let t = ((z + 4.0) / 3.7).clamp(0.0, 1.0);
    let taper = 0.56 + 0.44 * (t * t * (3.0 - 2.0 * t));
    let rx = 1.55 * base * taper;
    let ry = 1.34 * base * taper;
    Vec3::new(rx * a.cos(), ry * a.sin() - 0.06, z)
}

/// Build "The Beetle": sleek modern yellow submarine, nose +Z, up +Y, length 8 m.
pub fn build_submarine() -> (Vec<SubVertex>, Vec<u32>) {
    let mut mb = MeshBuilder::new();
    let m_hull = mat(0.30, 0.18, 0.0, 0.0);
    let m_sail = mat(0.28, 0.18, 0.0, 0.0);
    let m_glass = mat(0.06, 0.35, 0.40, 0.0);
    let m_fin = mat(0.42, 0.35, 0.0, 0.0);
    let m_steel = mat(0.28, 0.85, 0.0, 0.0);
    let m_brass = mat(0.22, 0.92, 0.0, 1.0);
    let m_window = mat(0.10, 0.0, 1.55, 0.0);
    let m_lens = mat(0.12, 0.0, 1.0, 2.0);
    let m_emissive_small = mat(0.2, 0.0, 1.2, 0.0);

    // 1) Hull: lofted teardrop with a big curved glass bow dome.
    {
        let nz = 44usize;
        let ns = 32usize;
        let mut rings = Vec::with_capacity(nz + 1);
        for k in 0..=nz {
            let z = -4.0 + 8.0 * k as f32 / nz as f32;
            let mut ring = Vec::with_capacity(ns);
            for s in 0..ns {
                let a = s as f32 / ns as f32 * std::f32::consts::TAU;
                ring.push(hull_point(z, a));
            }
            rings.push(ring);
        }
        // Yellow hull (full loft), then overlay glass nose loft slightly grown to avoid z-fight.
        mb.loft(&rings, YELLOW, m_hull, false);

        let mut glass_rings: Vec<Vec<Vec3>> = Vec::new();
        for k in 0..=16 {
            let z = 2.90 + 1.10 * k as f32 / 16.0;
            let mut ring = Vec::with_capacity(ns);
            for s in 0..ns {
                let a = s as f32 / ns as f32 * std::f32::consts::TAU;
                let p = hull_point(z, a);
                let grow = 1.0 + 0.012 * ((z - 2.9) / 1.1).clamp(0.0, 1.0).sqrt();
                ring.push(Vec3::new(p.x * grow, (p.y + 0.06) * grow - 0.06, p.z));
            }
            glass_rings.push(ring);
        }
        mb.loft(&glass_rings, GLASS, m_glass, false);

        // Subtle chrome belt ring around the hull behind the dome (two loft rings).
        for z in [2.82f32, 2.90f32] {
            let mut ring = Vec::with_capacity(ns);
            for s in 0..ns {
                let a = s as f32 / ns as f32 * std::f32::consts::TAU;
                let p = hull_point(z, a);
                ring.push(Vec3::new(p.x * 1.022, (p.y + 0.06) * 1.022 - 0.06, p.z));
            }
            let mut ring2 = Vec::with_capacity(ns);
            for s in 0..ns {
                let a = s as f32 / ns as f32 * std::f32::consts::TAU;
                let p = hull_point(z + 0.10, a);
                ring2.push(Vec3::new(
                    p.x * 1.022,
                    (p.y + 0.06) * 1.022 - 0.06,
                    p.z + 0.10,
                ));
            }
            mb.loft(&[ring, ring2], STEEL, m_steel, false);
        }
    }

    // 2) Sail: swept teardrop fin above the hull, slightly lighter yellow.
    {
        let nz = 18usize;
        let ns = 24usize;
        let mut rings = Vec::with_capacity(nz + 1);
        for k in 0..=nz {
            let u = k as f32 / nz as f32;
            let z = -0.95 + 2.55 * u; // back → front
            let env = (std::f32::consts::PI * u).sin().max(0.0).powf(0.42);
            let hw = 0.30 * env;
            let hh = 0.68 * env;
            let cy = 1.02 + 0.28 * (std::f32::consts::PI * u).sin();
            let mut ring = Vec::with_capacity(ns);
            for s in 0..ns {
                let a = s as f32 / ns as f32 * std::f32::consts::TAU;
                // squash bottom half so the sail sits flush on the hull
                let sy = a.sin();
                let y = if sy >= 0.0 {
                    cy + hh * sy
                } else {
                    cy + hh * sy * 0.55
                };
                ring.push(Vec3::new(hw * a.cos(), y - 0.06, z));
            }
            rings.push(ring);
        }
        mb.loft(&rings, YELLOW_LIGHT, m_sail, false);

        // Mast + beacon.
        let mast_base = Vec3::new(0.0, 1.62, 0.10);
        mb.ellipsoid(
            mast_base + Vec3::Y * 0.26,
            Vec3::new(0.035, 0.30, 0.045),
            6,
            10,
            GRAPHITE_LIGHT,
            m_steel,
        );
        mb.ellipsoid(
            mast_base + Vec3::new(0.0, 0.56, -0.15),
            Vec3::new(0.055, 0.05, 0.055),
            6,
            10,
            WARM,
            m_emissive_small,
        );
        // Antenna whip swept back.
        for k in 0..5 {
            let t0 = k as f32 / 5.0;
            let t1 = (k + 1) as f32 / 5.0;
            let p0 = Vec3::new(0.10, 1.70 + 0.42 * t0, -0.35 - 0.55 * t0 * t0 - 0.35 * t0);
            let p1 = Vec3::new(0.10, 1.70 + 0.42 * t1, -0.35 - 0.55 * t1 * t1 - 0.35 * t1);
            let r0 = 0.022 * (1.0 - t0 * 0.7);
            let r1 = 0.022 * (1.0 - t1 * 0.7);
            mb.loft(
                &[
                    vec![
                        p0 + Vec3::X * r0,
                        p0 + Vec3::Z * r0,
                        p0 - Vec3::X * r0,
                        p0 - Vec3::Z * r0,
                    ],
                    vec![
                        p1 + Vec3::X * r1,
                        p1 + Vec3::Z * r1,
                        p1 - Vec3::X * r1,
                        p1 - Vec3::Z * r1,
                    ],
                ],
                GRAPHITE,
                m_fin,
                false,
            );
        }
    }

    // 3) Fins: swept tapered cruciform tail (flat shaded).
    let add_fin = |mb: &mut MeshBuilder,
                   root_center: Vec3,
                   chord_dir: Vec3,
                   span_dir: Vec3,
                   thick_dir: Vec3,
                   root_chord: f32,
                   tip_chord: f32,
                   span: f32,
                   sweep: f32,
                   thick: f32,
                   color: [f32; 3]| {
        let cf = chord_dir.normalize();
        let sf = span_dir.normalize();
        let tf = thick_dir.normalize();
        let center = root_center + sf * (span * 0.5);
        // tip corners are added separately for both sides
        let tip_lead_p =
            root_center + sf * span + cf * (tip_chord * 0.5 - sweep) + tf * thick * 0.2;
        let tip_lead_n =
            root_center + sf * span + cf * (tip_chord * 0.5 - sweep) - tf * thick * 0.2;
        let tip_trail_p =
            root_center + sf * span - cf * (tip_chord * 0.5 + sweep) + tf * thick * 0.2;
        let tip_trail_n =
            root_center + sf * span - cf * (tip_chord * 0.5 + sweep) - tf * thick * 0.2;
        let m = mat(0.42, 0.30, 0.0, 0.0);
        // + side face
        mb.flat_quad(
            root_center + cf * root_chord * 0.5 + tf * thick * 0.5,
            root_center - cf * root_chord * 0.5 + tf * thick * 0.5,
            tip_trail_p,
            tip_lead_p,
            center,
            color,
            m,
        );
        // - side face
        mb.flat_quad(
            root_center + cf * root_chord * 0.5 - tf * thick * 0.5,
            root_center - cf * root_chord * 0.5 - tf * thick * 0.5,
            tip_trail_n,
            tip_lead_n,
            center,
            color,
            m,
        );
        // leading edge
        mb.flat_quad(
            root_center + cf * root_chord * 0.5 + tf * thick * 0.5,
            tip_lead_p,
            tip_lead_n,
            root_center + cf * root_chord * 0.5 - tf * thick * 0.5,
            center,
            color,
            m,
        );
        // trailing edge
        mb.flat_quad(
            root_center - cf * root_chord * 0.5 + tf * thick * 0.5,
            tip_trail_p,
            tip_trail_n,
            root_center - cf * root_chord * 0.5 - tf * thick * 0.5,
            center,
            color,
            m,
        );
        // tip cap
        mb.flat_quad(
            tip_lead_p,
            tip_trail_p,
            tip_trail_n,
            tip_lead_n,
            center,
            YELLOW,
            m,
        );
    };
    let zc = -2.85;
    add_fin(
        &mut mb,
        Vec3::new(0.42, -0.02, zc),
        Vec3::Z,
        Vec3::X,
        Vec3::Y,
        1.75,
        0.72,
        1.70,
        0.95,
        0.11,
        GRAPHITE,
    );
    add_fin(
        &mut mb,
        Vec3::new(-0.42, -0.02, zc),
        Vec3::Z,
        -Vec3::X,
        Vec3::Y,
        1.75,
        0.72,
        1.70,
        0.95,
        0.11,
        GRAPHITE,
    );
    add_fin(
        &mut mb,
        Vec3::new(0.0, 0.44, zc + 0.12),
        Vec3::Z,
        Vec3::Y,
        Vec3::X,
        1.65,
        0.66,
        1.55,
        0.92,
        0.10,
        GRAPHITE,
    );
    add_fin(
        &mut mb,
        Vec3::new(0.0, -0.44, zc),
        Vec3::Z,
        -Vec3::Y,
        Vec3::X,
        1.50,
        0.60,
        1.05,
        0.82,
        0.10,
        GRAPHITE,
    );

    // 4) Ducted propeller: static shroud + spinning hub/blades authored around origin (flag 1).
    {
        let zc = -4.12f32;
        let r_mid = 0.68f32;
        let n_theta = 30usize;
        let n_tube = 12usize;
        let pt = |theta: f32, phi: f32| -> Vec3 {
            let rr = r_mid + 0.085 * phi.cos();
            Vec3::new(rr * theta.cos(), rr * theta.sin(), zc + 0.36 * phi.sin())
        };
        let start = mb.verts.len() as u32;
        for i in 0..n_theta {
            let th = i as f32 / n_theta as f32 * std::f32::consts::TAU;
            for j in 0..n_tube {
                let ph = j as f32 / n_tube as f32 * std::f32::consts::TAU;
                let p = pt(th, ph);
                let pth = pt(th + 0.02, ph);
                let pph = pt(th, ph + 0.05);
                let n = (pth - p).cross(pph - p).normalize_or_zero();
                let radial = Vec3::new(p.x, p.y, 0.0).normalize_or_zero();
                let n = if n.dot(radial) < 0.0 { -n } else { n };
                mb.vert(p, n, STEEL, m_steel);
            }
        }
        for i in 0..n_theta as u32 {
            for j in 0..n_tube as u32 {
                let i1 = (i + 1) % n_theta as u32;
                let j1 = (j + 1) % n_tube as u32;
                let a = start + i * n_tube as u32 + j;
                let b = start + i1 * n_tube as u32 + j;
                let c = start + i * n_tube as u32 + j1;
                let d = start + i1 * n_tube as u32 + j1;
                mb.quad(a, b, c, d);
            }
        }
        // Struts from tail hub to shroud.
        for k in 0..3 {
            let ang = k as f32 / 3.0 * std::f32::consts::TAU + 0.4;
            let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
            let side = Vec3::new(-ang.sin(), ang.cos(), 0.0);
            let center = Vec3::new(0.0, 0.0, zc);
            let r0 = 0.17;
            let r1 = 0.63;
            let c = center + dir * ((r0 + r1) * 0.5);
            let a = center + dir * r0 + side * 0.045;
            let b = center + dir * r0 - side * 0.045;
            let cc = center + dir * r1 - side * 0.03;
            let d = center + dir * r1 + side * 0.03;
            let m = mat(0.4, 0.7, 0.0, 0.0);
            // thin double-sided strut via flat quads offset along Z
            let off = Vec3::Z * 0.035;
            mb.flat_quad(a + off, b + off, cc + off, d + off, c, GRAPHITE_LIGHT, m);
            mb.flat_quad(a - off, b - off, cc - off, d - off, c, GRAPHITE_LIGHT, m);
        }

        // Spinning hub (flag 1): cone centered around z=0.
        let mut hub_rings = Vec::new();
        for k in 0..=8 {
            let u = k as f32 / 8.0;
            let z = -0.38 + 0.58 * u;
            let r = 0.045 + 0.135 * (1.0 - u).powf(0.8) + 0.02 * (std::f32::consts::PI * u).sin();
            let mut ring = Vec::with_capacity(16);
            for s in 0..16 {
                let a = s as f32 / 16.0 * std::f32::consts::TAU;
                ring.push(Vec3::new(r * a.cos(), r * a.sin(), z));
            }
            hub_rings.push(ring);
        }
        mb.loft(&hub_rings, BRASS, m_brass, false);

        // 5 scimitar-ish blades (flag 1).
        for k in 0..5 {
            let ang = k as f32 / 5.0 * std::f32::consts::TAU;
            let r = Vec3::new(ang.cos(), ang.sin(), 0.0);
            let t = Vec3::new(-ang.sin(), ang.cos(), 0.0);
            let z = Vec3::Z;
            let p0 = r * 0.15 + t * 0.11 + z * 0.075;
            let p1 = r * 0.15 - t * 0.09 - z * 0.075;
            let p2 = r * 0.60 - t * 0.17 - z * 0.125 - t * 0.05;
            let p3 = r * 0.60 + t * 0.15 + z * 0.125 - t * 0.05;
            let inside = r * 0.33 + t * 0.02;
            mb.flat_quad(p0, p1, p2, p3, inside + z * 0.2, BRASS, m_brass);
            mb.flat_quad(p0, p1, p2, p3, inside - z * 0.2, BRASS, m_brass);
        }
    }

    // 5) Ventral skids + struts.
    for side in [-1.0f32, 1.0] {
        mb.ellipsoid(
            Vec3::new(side * 0.74, -1.62, 0.15),
            Vec3::new(0.15, 0.11, 2.15),
            8,
            14,
            GRAPHITE,
            m_fin,
        );
        for z in [-1.15f32, 1.05] {
            mb.box_(
                Vec3::new(side * 0.74, -1.36, z),
                Vec3::new(0.055, 0.20, 0.26),
                GRAPHITE_LIGHT,
                m_steel,
            );
        }
    }

    // 6) Headlight pods on the bow flanks (lenses are flag 2 → modulated by headlight switch).
    for side in [-1.0f32, 1.0] {
        let pc = Vec3::new(side * 1.20, -0.42, 2.42);
        mb.ellipsoid(pc, Vec3::new(0.20, 0.20, 0.56), 9, 14, YELLOW_LIGHT, m_sail);
        let lc = pc + Vec3::new(-side * 0.02, 0.0, 0.545);
        mb.disc(lc, Vec3::new(0.0, 0.0, 1.0), 0.165, 18, LENS, m_lens);
    }

    // 7) Round portholes along the flank (warm emissive with dark rim).
    for side in [-1.0f32, 1.0] {
        for z in [1.72f32, 0.62] {
            let ang = if side > 0.0 {
                0.42
            } else {
                std::f32::consts::PI - 0.42
            };
            let p = hull_point(z, ang);
            let p2 = hull_point(z, ang + 0.05);
            let pz = hull_point(z + 0.05, ang);
            let mut n = (p2 - p).cross(pz - p).normalize_or_zero();
            if (p - Vec3::new(0.0, 0.0, z)).dot(n) < 0.0 {
                n = -n;
            }
            mb.disc(p + n * 0.006, n, 0.265, 20, GRAPHITE, m_fin);
            mb.disc(p + n * 0.012, n, 0.205, 20, WARM, m_window);
        }
    }

    (mb.verts, mb.idx)
}
