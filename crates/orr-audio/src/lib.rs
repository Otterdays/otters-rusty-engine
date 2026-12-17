//! orr-audio — realtime-safe procedural audio for EXTREME FISH WORLD (DESIGN §4.16).
//!
//! Main thread → audio thread communication uses atomics for continuous parameters and an
//! `rtrb` SPSC ring for one-shot commands. The cpal callback never allocates, locks, or logs:
//! it synthesizes a dreamy engine hum, propeller wash, water ambience, sonar pings and a
//! depth/underwater-driven low-pass filter.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, StreamConfig};

use orr_game_api::EfwAudio;

#[derive(Clone, Copy, Debug)]
enum AudioCmd {
    Ping,
    Splash,
}

struct Shared {
    throttle: AtomicU32,
    speed: AtomicU32,
    depth: AtomicU32,
    boost: AtomicU32,
    underwater: AtomicU32,
    volume: AtomicU32,
    muted: AtomicBool,
    ping_id: AtomicU32,
    rms: AtomicU32,
}

impl Shared {
    fn new() -> Self {
        Self {
            throttle: AtomicU32::new(0f32.to_bits()),
            speed: AtomicU32::new(0f32.to_bits()),
            depth: AtomicU32::new(0f32.to_bits()),
            boost: AtomicU32::new(0f32.to_bits()),
            underwater: AtomicU32::new(0f32.to_bits()),
            volume: AtomicU32::new(0.62f32.to_bits()),
            muted: AtomicBool::new(false),
            ping_id: AtomicU32::new(0),
            rms: AtomicU32::new(0f32.to_bits()),
        }
    }
}

#[inline]
fn load_f32(a: &AtomicU32) -> f32 {
    f32::from_bits(a.load(Ordering::Relaxed))
}

#[inline]
fn store_f32(a: &AtomicU32, v: f32) {
    a.store(v.to_bits(), Ordering::Relaxed);
}

/// Owns the cpal output stream; if audio is unavailable the game keeps running silently.
pub struct AudioEngine {
    stream: Option<cpal::Stream>,
    shared: Arc<Shared>,
    producer: Option<rtrb::Producer<AudioCmd>>,
    muted: bool,
    volume: f32,
    pub sample_rate: u32,
    pub channels: u16,
    pub device_name: String,
    pub available: bool,
    last_ping_id: u32,
    last_underwater: bool,
}

struct Synth {
    fs: f32,
    channels: usize,
    shared: Arc<Shared>,
    cmd: rtrb::Consumer<AudioCmd>,

    // smoothed params
    throttle: f32,
    speed: f32,
    depth: f32,
    boost: f32,
    underwater: f32,
    volume: f32,

    // engine phases
    ph_hum: f32,
    ph_whine: f32,
    ph_ping: f32,
    ph_echo1: f32,
    ph_echo2: f32,
    t: f32,

    // envelopes
    ping_env: f32,
    echo1_delay: f32,
    echo1_env: f32,
    echo2_delay: f32,
    echo2_env: f32,
    last_ping_id: u32,

    // noise + filters
    rng_l: u32,
    rng_r: u32,
    prop_lp_l: f32,
    prop_lp_r: f32,
    prop_hp_l: f32,
    prop_hp_r: f32,
    amb_lp1_l: f32,
    amb_lp1_r: f32,
    amb_lp2_l: f32,
    amb_lp2_r: f32,
    rumble_l: f32,
    rumble_r: f32,
    muffle1_l: f32,
    muffle1_r: f32,
    muffle2_l: f32,
    muffle2_r: f32,
    rms_acc: f32,
    rms_n: u32,
}

impl Synth {
    fn new(shared: Arc<Shared>, cmd: rtrb::Consumer<AudioCmd>, fs: f32, channels: usize) -> Self {
        let initial_ping = shared.ping_id.load(Ordering::Relaxed);
        Self {
            fs,
            channels,
            shared,
            cmd,
            throttle: 0.0,
            speed: 0.0,
            depth: 0.0,
            boost: 0.0,
            underwater: 0.0,
            volume: 0.0,
            ph_hum: 0.0,
            ph_whine: 0.0,
            ph_ping: 0.0,
            ph_echo1: 0.0,
            ph_echo2: 0.0,
            t: 0.0,
            ping_env: 0.0,
            echo1_delay: 0.0,
            echo1_env: 0.0,
            echo2_delay: 0.0,
            echo2_env: 0.0,
            last_ping_id: initial_ping,
            rng_l: 0x1234_5678,
            rng_r: 0x9E37_79B9,
            prop_lp_l: 0.0,
            prop_lp_r: 0.0,
            prop_hp_l: 0.0,
            prop_hp_r: 0.0,
            amb_lp1_l: 0.0,
            amb_lp1_r: 0.0,
            amb_lp2_l: 0.0,
            amb_lp2_r: 0.0,
            rumble_l: 0.0,
            rumble_r: 0.0,
            muffle1_l: 0.0,
            muffle1_r: 0.0,
            muffle2_l: 0.0,
            muffle2_r: 0.0,
            rms_acc: 0.0,
            rms_n: 0,
        }
    }

    #[inline]
    fn noise(state: &mut u32) -> f32 {
        // xorshift32 → [-1, 1)
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *state = x;
        (x as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    #[inline]
    fn one_pole_coef(fc: f32) -> f32 {
        let fc = fc.clamp(10.0, 20000.0);
        1.0 - (-std::f32::consts::TAU * fc / 48000.0).exp()
    }

    fn start_ping(&mut self) {
        self.ping_env = 1.0;
        self.ph_ping = 0.0;
        self.echo1_delay = 0.40;
        self.echo1_env = 0.0;
        self.echo2_delay = 0.86;
        self.echo2_env = 0.0;
    }

    fn next_stereo(&mut self) -> (f32, f32) {
        let dt = 1.0 / self.fs;
        self.t += dt;
        let t = self.t;

        // ---- control-rate smoothing --------------------------------------
        let sm = |cur: &mut f32, target: f32, k: f32| {
            *cur += (target - *cur) * k;
        };
        let thr_t = load_f32(&self.shared.throttle).clamp(0.0, 1.5);
        let spd_t = (load_f32(&self.shared.speed) / 32.0).clamp(0.0, 1.2);
        let dep_t = load_f32(&self.shared.depth).clamp(-10.0, 130.0);
        let bst_t = load_f32(&self.shared.boost).clamp(0.0, 1.0);
        let uw_t = load_f32(&self.shared.underwater).clamp(0.0, 1.0);
        let vol_t = if self.shared.muted.load(Ordering::Relaxed) {
            0.0
        } else {
            load_f32(&self.shared.volume).clamp(0.0, 1.0)
        };
        sm(&mut self.throttle, thr_t, 0.0007);
        sm(&mut self.speed, spd_t, 0.0007);
        sm(&mut self.depth, dep_t, 0.0005);
        sm(&mut self.boost, bst_t, 0.0005);
        sm(&mut self.underwater, uw_t, 0.0009);
        sm(&mut self.volume, vol_t, 0.0009);

        // ---- commands from the main thread (lock-free SPSC ring) ---------
        while let Ok(cmd) = self.cmd.pop() {
            match cmd {
                AudioCmd::Ping => self.start_ping(),
                AudioCmd::Splash => {
                    self.echo2_delay = 0.0;
                    self.echo2_env = 0.0;
                    self.ping_env = self.ping_env.max(0.0);
                    self.prop_lp_l += 0.4;
                    self.prop_lp_r -= 0.4;
                }
            }
        }
        let atomic_ping = self.shared.ping_id.load(Ordering::Relaxed);
        if atomic_ping != self.last_ping_id {
            self.last_ping_id = atomic_ping;
            self.start_ping();
        }

        let thr = self.throttle;
        let spd = self.speed;
        let bst = self.boost;
        let uw = self.underwater;
        let depth = self.depth.max(0.0);

        // ---- engine hum ---------------------------------------------------
        let f_hum = 38.0 + 34.0 * thr + 16.0 * bst;
        self.ph_hum += std::f32::consts::TAU * f_hum * dt;
        if self.ph_hum > std::f32::consts::TAU * 64.0 {
            self.ph_hum -= std::f32::consts::TAU * 64.0;
        }
        let p = self.ph_hum * 1.0;
        let hum = 0.55 * p.sin()
            + 0.30 * (2.0 * p + 0.4).sin()
            + 0.16 * (3.0 * p + 1.1).sin()
            + 0.10 * (4.02 * p).sin()
            + 0.06 * (6.01 * p + 0.3).sin();
        let hum_amp = 0.20 + 0.36 * thr + 0.18 * bst;

        // Electric whine.
        let f_whine = 190.0 + 480.0 * thr + 230.0 * bst;
        self.ph_whine += std::f32::consts::TAU * f_whine * dt;
        if self.ph_whine > std::f32::consts::TAU * 2048.0 {
            self.ph_whine -= std::f32::consts::TAU * 2048.0;
        }
        let whine = self.ph_whine.sin()
            * (0.018 + 0.085 * thr * thr + 0.075 * bst)
            * (0.75 + 0.25 * (t * 29.0).sin());

        // ---- propeller wash (stereo decorrelated noise) -------------------
        let nl = Self::noise(&mut self.rng_l);
        let nr = Self::noise(&mut self.rng_r);
        let cut_prop = 220.0 + 1500.0 * thr + 900.0 * bst;
        let c1 = Self::one_pole_coef(cut_prop);
        let c_hp = Self::one_pole_coef(60.0);
        self.prop_lp_l += (nl - self.prop_lp_l) * c1;
        self.prop_lp_r += (nr - self.prop_lp_r) * c1;
        self.prop_hp_l += (self.prop_lp_l - self.prop_hp_l) * c_hp;
        self.prop_hp_r += (self.prop_lp_r - self.prop_hp_r) * c_hp;
        let wash_amp = (0.10 * thr + 0.22 * thr * spd + 0.26 * bst)
            * (0.82 + 0.18 * (t * 13.0 + (t * 4.1).sin()).sin());
        let wash_l = (self.prop_lp_l - self.prop_hp_l) * wash_amp;
        let wash_r = (self.prop_lp_r - self.prop_hp_r) * wash_amp;

        // ---- water ambience -------------------------------------------------
        let c_amb = Self::one_pole_coef(240.0 + 260.0 * uw);
        let c_rumble = Self::one_pole_coef(58.0);
        self.amb_lp1_l += (nl * 0.7 - self.amb_lp1_l) * c_amb;
        self.amb_lp1_r += (nr * 0.7 - self.amb_lp1_r) * c_amb;
        self.amb_lp2_l += (self.amb_lp1_l - self.amb_lp2_l) * c_amb;
        self.amb_lp2_r += (self.amb_lp1_r - self.amb_lp2_r) * c_amb;
        self.rumble_l += (nl - self.rumble_l) * c_rumble;
        self.rumble_r += (nr - self.rumble_r) * c_rumble;
        let amb_amp = 0.55 + 0.14 * (t * 0.19).sin() + 0.06 * (t * 0.47 + 1.3).sin();
        let amb_l = self.amb_lp2_l * amb_amp * 2.2 + self.rumble_l * (0.25 * uw);
        let amb_r = self.amb_lp2_r * amb_amp * 2.2 + self.rumble_r * (0.25 * uw);

        // ---- sonar ping + echoes ---------------------------------------------
        let decay = (-2.7 * dt).exp();
        if self.ping_env > 0.0005 {
            self.ping_env *= decay;
            self.ph_ping += std::f32::consts::TAU * 1170.0 * dt;
        } else {
            self.ping_env = 0.0;
        }
        if self.echo1_delay > 0.0 {
            self.echo1_delay -= dt;
            if self.echo1_delay <= 0.0 {
                self.echo1_env = 0.42;
                self.ph_echo1 = 0.0;
            }
        }
        if self.echo1_env > 0.0005 {
            self.echo1_env *= (-3.4 * dt).exp();
            self.ph_echo1 += std::f32::consts::TAU * 1170.0 * dt;
        } else {
            self.echo1_env = 0.0;
        }
        if self.echo2_delay > 0.0 {
            self.echo2_delay -= dt;
            if self.echo2_delay <= 0.0 {
                self.echo2_env = 0.19;
                self.ph_echo2 = 0.0;
            }
        }
        if self.echo2_env > 0.0005 {
            self.echo2_env *= (-4.2 * dt).exp();
            self.ph_echo2 += std::f32::consts::TAU * 1170.0 * dt;
        } else {
            self.echo2_env = 0.0;
        }
        let ping_l = (self.ph_ping.sin() + 0.32 * (self.ph_ping * 1.5).sin())
            * self.ping_env
            * 0.30
            + (self.ph_echo1.sin() + 0.25 * (self.ph_echo1 * 1.5).sin()) * self.echo1_env * 0.30
            + (self.ph_echo2.sin()) * self.echo2_env * 0.30;

        // ---- mix + depth/underwater-driven muffle ---------------------------
        let mono = hum * hum_amp * 0.85 + whine + ping_l;
        let mut l = mono + wash_l + amb_l * 0.34;
        let mut r = mono + wash_r + amb_r * 0.34;

        let depth_scale = (-depth / 170.0).exp();
        let cut = (if uw > 0.5 { 1250.0 } else { 7500.0 } * (0.45 + 0.55 * uw) * depth_scale)
            .clamp(160.0, 12000.0);
        let cm = Self::one_pole_coef(cut);
        self.muffle1_l += (l - self.muffle1_l) * cm;
        self.muffle1_r += (r - self.muffle1_r) * cm;
        self.muffle2_l += (self.muffle1_l - self.muffle2_l) * cm;
        self.muffle2_r += (self.muffle1_r - self.muffle2_r) * cm;
        l = self.muffle2_l * self.volume;
        r = self.muffle2_r * self.volume;

        // Soft saturation keeps pings and boost wash from clipping.
        l = (l * 1.15).tanh();
        r = (r * 1.15).tanh();

        // Telemetry for the dev overlay.
        self.rms_acc += l * l + r * r;
        self.rms_n += 1;
        if self.rms_n >= 2048 {
            let rms = (self.rms_acc / (self.rms_n as f32 * 2.0)).sqrt();
            store_f32(&self.shared.rms, rms);
            self.rms_acc = 0.0;
            self.rms_n = 0;
        }

        (l, r)
    }

    fn render<T>(&mut self, out: &mut [T])
    where
        T: Sample + SizedSample + FromSample<f32>,
    {
        let ch = self.channels.max(1);
        for frame in out.chunks_mut(ch) {
            let (l, r) = self.next_stereo();
            if ch == 1 {
                frame[0] = T::from_sample((l + r) * 0.5);
            } else {
                frame[0] = T::from_sample(l);
                if ch >= 2 {
                    frame[1] = T::from_sample(r);
                }
                for s in frame.iter_mut().skip(2) {
                    *s = T::from_sample(0.0f32);
                }
            }
        }
    }
}

impl AudioEngine {
    /// Try to start the default output device. Returns an error (never panics) if unavailable.
    pub fn start(muted: bool) -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| anyhow!("no default audio output device"))?;
        let device_name = device
            .description()
            .map(|d| d.name().to_string())
            .unwrap_or_else(|_| "unknown output".to_string());
        let supported = device.default_output_config()?;
        let sample_format = supported.sample_format();
        let config: StreamConfig = supported.config();
        let sample_rate = config.sample_rate;
        let channels = config.channels;

        let shared = Arc::new(Shared::new());
        shared.muted.store(muted, Ordering::Relaxed);
        let (producer, consumer) = rtrb::RingBuffer::<AudioCmd>::new(64);
        let fs = sample_rate as f32;

        let stream = {
            let wrap = |e: cpal::Error| anyhow!("audio stream: {e}");
            match sample_format {
                SampleFormat::F32 => {
                    build_stream::<f32>(&device, &config, shared.clone(), consumer, fs)
                        .map_err(wrap)?
                }
                SampleFormat::I16 => {
                    build_stream::<i16>(&device, &config, shared.clone(), consumer, fs)
                        .map_err(wrap)?
                }
                SampleFormat::U16 => {
                    build_stream::<u16>(&device, &config, shared.clone(), consumer, fs)
                        .map_err(wrap)?
                }
                SampleFormat::I32 => {
                    build_stream::<i32>(&device, &config, shared.clone(), consumer, fs)
                        .map_err(wrap)?
                }
                SampleFormat::I8 => {
                    build_stream::<i8>(&device, &config, shared.clone(), consumer, fs)
                        .map_err(wrap)?
                }
                other => return Err(anyhow!("unsupported output sample format {other:?}")),
            }
        };

        stream.play().map_err(|e| anyhow!("audio play: {e}"))?;
        log::info!(
            "audio: {} | {} Hz | {} ch | {:?} | {}",
            device_name,
            sample_rate,
            channels,
            sample_format,
            if muted { "muted" } else { "on" }
        );

        Ok(Self {
            stream: Some(stream),
            shared,
            producer: Some(producer),
            muted,
            volume: 0.62,
            sample_rate,
            channels,
            device_name,
            available: true,
            last_ping_id: 0,
            last_underwater: false,
        })
    }

    /// Construct a silent, inert engine (used for `--no-audio` / capture runs).
    pub fn silent() -> Self {
        Self {
            stream: None,
            shared: Arc::new(Shared::new()),
            producer: None,
            muted: true,
            volume: 0.62,
            sample_rate: 48000,
            channels: 2,
            device_name: "disabled".to_string(),
            available: false,
            last_ping_id: 0,
            last_underwater: false,
        }
    }

    /// Push per-frame gameplay audio parameters (realtime-safe: atomics + ring only).
    pub fn update(&mut self, audio: &EfwAudio, underwater: f32, depth_m: f32) {
        let is_uw = underwater > 0.5;
        store_f32(&self.shared.throttle, audio.throttle);
        store_f32(&self.shared.speed, audio.speed);
        store_f32(&self.shared.depth, depth_m.max(0.0));
        store_f32(&self.shared.boost, audio.boost);
        store_f32(&self.shared.underwater, underwater.clamp(0.0, 1.0));
        if audio.ping_id != self.last_ping_id {
            self.last_ping_id = audio.ping_id;
            self.shared.ping_id.store(audio.ping_id, Ordering::Relaxed);
            if let Some(p) = self.producer.as_mut() {
                let _ = p.push(AudioCmd::Ping);
            }
        }
        if is_uw != self.last_underwater {
            self.last_underwater = is_uw;
            if is_uw {
                if let Some(p) = self.producer.as_mut() {
                    let _ = p.push(AudioCmd::Splash);
                }
            }
        }
    }

    /// Short splash/foam burst (waterline crossings, prop cavitation).
    pub fn splash(&mut self) {
        if let Some(p) = self.producer.as_mut() {
            let _ = p.push(AudioCmd::Splash);
        }
    }

    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        self.shared.muted.store(muted, Ordering::Relaxed);
    }

    pub fn muted(&self) -> bool {
        self.muted
    }

    pub fn set_volume(&mut self, volume: f32) {
        self.volume = volume.clamp(0.0, 1.0);
        store_f32(&self.shared.volume, self.volume);
    }

    pub fn volume(&self) -> f32 {
        self.volume
    }

    /// Output RMS estimate (for the dev overlay meter).
    pub fn rms(&self) -> f32 {
        load_f32(&self.shared.rms)
    }

    /// True when a real output stream is running.
    pub fn available(&self) -> bool {
        self.available
    }

    /// Name of the output device (or "disabled" for the silent engine).
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn stop(&mut self) {
        self.stream = None;
        self.available = false;
    }
}

fn build_stream<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    shared: Arc<Shared>,
    consumer: rtrb::Consumer<AudioCmd>,
    fs: f32,
) -> Result<cpal::Stream, cpal::Error>
where
    T: Sample + SizedSample + FromSample<f32>,
{
    let mut synth = Synth::new(shared, consumer, fs, config.channels as usize);
    device.build_output_stream::<T, _, _>(
        config.clone(),
        move |data: &mut [T], _info: &cpal::OutputCallbackInfo| {
            synth.render(data);
        },
        |err| {
            // Audio thread error callback: cannot allocate/log safely; write nothing.
            let _ = err;
        },
        None,
    )
}
