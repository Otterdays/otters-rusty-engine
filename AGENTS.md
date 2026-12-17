# AGENTS.md

You are working in **OttersRustyEngine** (`orr`), a from-scratch Rust game engine.
This file is the operating manual for agents (and the humans supervising them).

## What this repo is

- A **library workspace**: eight crates that implement the engine.
- The engine is consumed by games. The reference game is
  [EXTREME FISH WORLD](https://github.com/Otterdays/extreme-fish-world), which owns the
  host binary, the Slang shaders, the gameplay cdylib and the design document.
- There is **no runnable binary here**. `cargo check --workspace` is the primary loop.

## Layout

```
crates/
  orr-core/       logging, ProjectPaths, FrameClock, math (reversed-Z projection, RH view)
  orr-rhi/        Vulkan instance/device/swapchain/frames/buffers/images/descriptors
  orr-render/     frame graph, pipelines, procedural meshes, UI batching, capture
  orr-shader/     Slang -> SPIR-V compile, cache, recompile single stage
  orr-platform/   FileWatcher (polling mtime+size), platform helpers
  orr-audio/      cpal stream + realtime-safe procedural synth
  orr-ui/         egui dev overlay + HUD, neutral UiFrame output
  orr-game-api/   #[repr(C)] POD ABI between host and gameplay
docs/ARCHITECTURE.md
```

## Commands

```powershell
cargo check --workspace        # always run before claiming success
cargo build --workspace
cargo fmt --all
cargo test --workspace         # when tests exist
```

No `cargo run` target exists in this repo.

## Invariants (do not break these)

1. **Host owns the GPU.** Gameplay code never links Vulkan and never sees GPU handles.
   All GPU work happens in the host through `orr-rhi` / `orr-render`.
2. **The ABI is POD.** `orr-game-api` types are `#[repr(C)]`, fixed-size, no Rust
   runtime types, no references, no `String`/`Vec` across the boundary. Bump
   `EFW_ABI_VERSION` on any layout change.
3. **State lives in host memory.** Gameplay keeps persistent state in the host-owned
   fixed buffer (`EFW_STATE_BYTES`), never in DLL globals that a hot swap would lose.
4. **Frame math is fixed.** +Y up, metres, right-handed. Reversed-Z infinite projection
   (`orr_core::math::proj_infinite_reverse_vk`), depth compare `GREATER`, clear 0.0.
   Uniform matrices are column-major (`FrameData` mirrors `FrameUniforms` field by field,
   std140-compatible, 512-byte UBO budget).
5. **No allocation, locking or logging in the audio callback.** Commands go through the
   `rtrb` SPSC ring; continuous parameters through atomics.
6. **Hot reload must keep the last good state.** A failed shader compile keeps the old
   pipelines; a failed gameplay load keeps the old instance.
7. **Pure Rust.** No C/C++ toolchains, no build.rs code generators, no non-Rust deps in
   the engine. Shaders are Slang, compiled to SPIR-V.
8. **Procedural-first.** World generation is seeded and deterministic; no
   `thread_rng()` in generation code.

## How to make a change

1. Read `docs/ARCHITECTURE.md` and the crate you are touching. The docs are the contract:
   if behavior must change, update the doc in the same change.
2. Keep each crate's responsibility intact. A new feature belongs in the crate that
   already owns that data flow; do not reach across crates for convenience.
3. Public API: small, explicit, documented. Prefer POD structs and free functions over
   trait objects and hidden globals.
4. Unsafe is only allowed around Vulkan/FFI calls, and must be justified by a `// SAFETY:`
   comment when non-obvious.
5. Run `cargo check --workspace` and `cargo fmt --all`. Report warnings, do not hide them.
6. When changing the UBO layout, update **both** `shaders/common.slang` in the consuming
   game and `FrameUniforms` in `orr-render` in lockstep.

## Integrating the engine into a game

A game workspace depends on these crates (path or git), provides:
- a window + event loop (winit),
- a `Gpu` created from the window,
- Slang shaders and a `ShaderBlobs` set,
- a `Renderer`,
- a gameplay cdylib exporting `efw_game_abi_version`, `efw_game_create`,
  `efw_game_frame`, `efw_game_destroy`,
- an `EfwGameApi` with log/audio callbacks and a host-owned state buffer.

See the reference game's `crates/orr-host/src/main.rs` for the complete integration.

## Verification before you finish

- [ ] `cargo check --workspace` is clean (no new warnings).
- [ ] `cargo fmt --all` applied.
- [ ] Docs updated if an invariant, layout or public API changed.
- [ ] No new game-specific content (arena sizes, "The Beetle", HUD strings). Note:
  `orr-render`/`orr-ui` still carry the reference game's pass list and HUD; they are
  generalized as the next games demand it.
