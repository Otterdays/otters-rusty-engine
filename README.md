# OttersRustyEngine

**`orr`** — a from-scratch, agent-first Rust game engine.

Raw Vulkan. Pure Rust. Procedural by default. Gameplay as a hot-swappable cdylib.
Built to let one person and their agents ship real games fast, on real hardware,
without hiding the GPU behind a black box.

> The engine grows with the games it ships. Its first game is
> [EXTREME FISH WORLD](https://github.com/Otterdays/extreme-fish-world).

## Why another engine

- **You own the frame.** A small custom RHI over `ash` + `gpu-allocator`:
  dynamic rendering, timeline semaphores, synchronization2, buffer device address,
  bindless-ready descriptors. No scene-graph tax, no render-pass objects, no magic.
- **Hot everything.** Slang shaders recompile and swap pipelines atomically; gameplay
  lives in a cdylib that is rebuilt and swapped in-process behind a `#[repr(C)]` POD ABI;
  host changes save the session and relaunch. The window survives.
- **Agents are first-class.** Small crates, explicit APIs, a strict design contract and
  [`AGENTS.md`](AGENTS.md) written for automated collaborators. Easy to navigate, hard to
  break silently.
- **Performance is a feature.** Tiered pipeline with a locked 60 fps floor on an Intel
  N150 iGPU (Tier 0: analytic Gerstner ocean, no FFT, no mesh shaders). Better GPUs scale
  up without different content.
- **Procedural-first.** v1 needs no binary assets: meshes, sky, ocean, particles and UI
  fonts are generated or embedded. Assets become an optimization, not a prerequisite.

## Crates

| Crate | Role |
|---|---|
| `orr-core` | logging, project paths, frame clock, math (reversed-Z projection, view) |
| `orr-rhi` | Vulkan device, swapchain, frames, buffers/images, descriptor helpers |
| `orr-render` | frame graph, pipelines, procedural meshes, UI batching, frame capture |
| `orr-shader` | Slang → SPIR-V compilation, caching and hot-reload support |
| `orr-platform` | polling file watcher and platform helpers |
| `orr-audio` | cpal output with a realtime-safe procedural synth |
| `orr-ui` | egui dev overlay and diegetic HUD batching |
| `orr-game-api` | the POD host ↔ gameplay contract (`#[repr(C)]`, fixed-size) |

The host application (window, input, loop, hot reload, session) is game-owned; see
[`orr-host`](https://github.com/Otterdays/extreme-fish-world/tree/main/crates/orr-host)
in the reference game.

## Design principles

1. **Pure Rust** for engine and tools. Shaders are Slang compiled to SPIR-V.
2. **Raw Vulkan 1.3/1.4** via `ash` + `gpu-allocator` behind a zero-overhead RHI.
   DX12/Metal come later through the same shader pipeline.
3. **The host owns the GPU.** Gameplay never touches Vulkan: it receives a POD input
   snapshot and writes a POD output into host-owned memory. `catch_unwind` and an ABI
   version check guard the boundary.
4. **Hot reload is a first-class path**, not a debug afterthought: versioned DLL copies,
   last-good pipelines on compile failure, session save/restore across relaunches.
5. **Procedural-first**, deterministic world generation from seeds (no `thread_rng` in
   world-building code).
6. **Tiered performance**: the minimum spec is a 60 fps target, features scale by tier.
7. **Agent-first ergonomics**: one responsibility per crate, explicit data flow,
   documented invariants, no hidden global state.

## Status

Vertical slice (M1–M4) is implemented and running:

- winit windowing, Vulkan 1.3/1.4 device with dynamic rendering, timeline semaphores,
  swapchain recreation, reversed-Z depth
- HDR frame graph with sky, ocean, submarine, glass wall, particles, post and UI passes
- Slang hot reload with atomic pipeline swap and last-good fallback
- gameplay cdylib hot swap with a 1 MiB host-owned state buffer
- cpal audio graph (procedural engine hum, sonar, ambience) with a realtime-safe callback
- egui dev overlay + diegetic HUD batching

Planned next: GPU FFT ocean cascades, TAAU, dynamic resolution, froxel volumetrics,
SDF/MSDF UI, asset cooker, and the fish ecosystem.

## Getting started

This repository is a library workspace:

```powershell
cargo check --workspace
cargo build --workspace
```

To run something, use the reference game:

```powershell
git clone https://github.com/Otterdays/extreme-fish-world
cd extreme-fish-world
launch.bat
```

## Documentation

- [`AGENTS.md`](AGENTS.md) — how to work in this repo (humans and agents)
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — crates, frame lifecycle, ABI, hot reload

## License

MIT OR Apache-2.0.
