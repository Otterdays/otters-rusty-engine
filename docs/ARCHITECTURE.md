# Architecture

`orr` is a small, explicit engine: one process owns the GPU, gameplay is a swappable
library, and every boundary is a POD struct you can read in one sitting.

## Crate graph

```
orr-game-api ── POD ABI types (no deps beyond core)
     ▲   ▲
     │   │
orr-core  │     logging · paths · clock · math
     ▲    │
     │    │
orr-rhi ──┘     Vulkan device/swapchain/frames/buffers/images/descriptors
     ▲
     │
orr-render      frame graph · pipelines · meshes · UI batching · capture
     ▲
     │
orr-ui          egui overlay + HUD -> neutral UiFrame
orr-audio       cpal stream + procedural synth
orr-shader      Slang -> SPIR-V (+ hot reload)
orr-platform    watcher + platform helpers
```

Dependencies point downward only. `orr-render` depends on `orr-core`, `orr-rhi`,
`orr-game-api` and `orr-shader`; `orr-ui` depends on `orr-render` for its neutral UI types;
`orr-audio` only needs `orr-game-api` types.

## Frame lifecycle

1. Host gathers input into an `EfwFrameInput` POD snapshot (keys bitset, mouse delta,
   wheel, viewport, dt, time).
2. Host calls the gameplay cdylib: `efw_game_frame(ctx, &input, &mut output)`.
   Gameplay simulates and writes `EfwGameOutput` (camera, sub, ocean, audio, session, HUD).
3. Host validates, applies dev-overlay overrides to a copy, feeds audio parameters.
4. Host runs the UI (`orr-ui`) against a `UiStatus`, producing an `orr_render::UiFrame`.
5. Host acquires a swapchain image, records the render graph (`orr-render`), submits and
   presents (`orr-rhi`). Optional frame capture copies the image to a staging buffer.

No callbacks go from host into gameplay mid-frame, and gameplay never runs during
rendering.

## RHI (`orr-rhi`)

- `ash` for Vulkan, `gpu-allocator` for memory (`GpuAllocatorManaged`), one graphics
  family for everything in v1.
- Vulkan 1.3+ features: dynamic rendering, synchronization2, timeline semaphores,
  buffer device address, descriptor indexing (bindless-ready).
- `MAX_FRAMES = 2` frame slots, each with a command pool/buffer, acquire semaphore and a
  timeline value. `begin_frame` waits on the slot's last timeline value, acquires the
  swapchain image and starts recording; `end_frame` submits (wait acquire, signal
  present + timeline) and presents.
- Swapchain prefers a UNORM format so the post shader owns gamma. Recreation happens on
  resize/out-of-date while the queue is idle.
- Depth is `D32_SFLOAT` with a **reversed-Z infinite projection**: clip depth is
  `near / -z_view`, far maps to 0, compare `GREATER`, clear 0.0.

## Render graph (`orr-render`)

One frame, all dynamic rendering (no `VkRenderPass`):

| Pass | Target | Notes |
|---|---|---|
| sky | HDR | fullscreen, depth-less |
| ocean | HDR | clipmap, opaque, depth test + write |
| submarine | HDR | opaque, 52-byte vertices |
| glass wall | HDR | alpha blend, depth test, no write |
| particles | HDR | additive, instanced quads, no vertex buffer |
| post | swapchain | fullscreen tonemap/grade from HDR |
| UI | swapchain | premultiplied blend, per-draw scissor, load-op |

The HDR target is `R16G16B16A16_SFLOAT`; the UI samples `R8G8B8A8_UNORM` textures
uploaded through staging buffers with explicit layout transitions (partial updates
preserve existing texels).

`FrameUniforms` is the single UBO (512-byte budget): matrices, camera, sun, ocean
parameters, sub transforms, viewport, misc/time/exposure and arena bounds. It mirrors
`FrameData` in the consuming game's `shaders/common.slang` field for field, column-major.

## Shaders (`orr-shader`)

- Slang sources live with the game. `STAGES` lists every (source, entry, stage) triple.
- Each stage compiles independently:
  `slangc <src> -target spirv -entry <entry> -stage <stage> -emit-spirv-directly -matrix-layout-column-major -I shaders -o spv/<name>.spv`.
- SPIR-V is cached under `state/spv/`; shipping builds load the cache without a
  compiler. Hot reload uses a strict compile that never falls back to stale cache, then
  rebuilds every pipeline before swapping (last good set stays active on failure).

## Gameplay ABI (`orr-game-api`)

```c
// versioned exports of efw_game.dll
uint32_t efw_game_abi_version();
void*    efw_game_create(const EfwGameApi* api, uint8_t* state, size_t state_len,
                         const EfwSession* initial);
void     efw_game_frame(void* ctx, const EfwFrameInput* input, EfwGameOutput* out);
void     efw_game_destroy(void* ctx);
```

- `EfwGameApi` carries the ABI version, struct size, a host pointer and log/audio
  function pointers.
- The host owns `EFW_STATE_BYTES` (1 MiB) of 8-byte-aligned state. The gameplay writes a
  header (`EFW_STAT` magic + state version) followed by its own POD `SimState`.
- Every export wraps its body in `catch_unwind`; a panic logs and skips the frame instead
  of unwinding into the host.
- ABI/layout changes bump `EFW_ABI_VERSION` (and the game's state version).

## Hot reload

| Change | Path |
|---|---|
| Slang shader | watcher -> strict compile -> rebuild pipelines -> swap |
| Gameplay Rust | `cargo build -p <game>` -> copy DLL to a versioned name -> `LoadLibrary` -> `efw_game_create` on the same state buffer -> destroy old instance -> keep old library mapped |
| Host/engine Rust | supervisor rebuild -> `state/relaunch.request` -> host saves `state/session.toml`, spawns the new binary, exits |

Windows locks loaded DLLs, hence the versioned copy. Old libraries are intentionally kept
mapped for the process lifetime.

## Performance model

- Tier 0 (min spec, Intel N150 iGPU): analytic Gerstner ocean, no FFT, no mesh shaders,
  no ray tracing; 60 fps floor.
- Tier 1+: FFT cascades, TAAU, dynamic resolution, froxel volumetrics, mesh-shader ocean
  where available.
- Content is tier-independent; only quality knobs change.

## Adding to the engine

- New render pass: add the Slang stage to the game's `STAGES`, a pipeline to
  `Pipelines`, and a pass to `render_frame` in the documented order; keep depth/blend
  state explicit in `PipelineDesc`.
- New crate: it must earn its place by owning one data flow, depend only downward, and be
  added to both the workspace and this document.
- UBO changes: update `FrameUniforms` and the game's `FrameData` together, keep the total
  within 512 bytes.
