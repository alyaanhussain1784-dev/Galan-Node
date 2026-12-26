# Galan-Node - Agent Rules (OpenCode)

## Project Goal
Build **Galan-Node**, a clean-slate, lightweight, GPU-accelerated node-based VFX compositor in Rust (`~/Projects/Galan-Node`) targeting Fedora Linux on Wayland with integrated graphics (low RAM/disk footprint).

## Source of Truth & Clean-Room Boundary
- `docs/ARCHITECTURE.md` and `docs/natron-ref.txt` are the sole architectural contract.
- **Do NOT** read, copy, vendor, link, or modify `~/refs/natron`. Keep all code clean-slate Rust.
- Never introduce Qt, Boost, Python, CMake, or heavy native C++ bindings.

## Tech Stack Constraints
- **Language:** Rust (edition 2021)
- **UI & Windowing:** `eframe` / `egui` (Wayland backend)
- **GPU:** `wgpu` (Vulkan on Linux) with WGSL compute/fragment shaders
- **Image I/O:** `image` crate (PNG/JPEG/TIFF) + `exr` (pure Rust OpenEXR)
- **Caching:** `lru` with a strict configurable byte cap (default 512 MB–1 GB for laptop safety)
- Keep `Cargo.toml` dependencies minimal. Do not add crates without a concrete MVP need.

## Repository Layout
- `src/core/` — `rect.rs` (RectI/RectD, RoD/RoI math), `image.rs` (RGBA32F metadata, proxy level), `cache.rs` (CacheKey, LRU TileCache)
- `src/graph/` — `node.rs` (Node trait), `dag.rs` (connections, cycle detection, dirty hash propagation), `evaluator.rs` (pull-based scheduler)
- `src/nodes/` — `read.rs`, `grade.rs`, `blur.rs`, `viewer.rs`
- `src/shaders/` — `grade.wgsl`, `blur.wgsl`
- `src/ui/` — `node_graph.rs`, `properties.rs`, `viewport.rs`

## Engineering Rules
- Work in **small vertical slices** in order: `core` -> `graph` -> `shaders` -> `nodes` -> `ui`.
- Keep all internal color processing in **linear 32-bit float RGBA**; apply linear-to-sRGB transform only in the Viewer display pass.
- Make `core/` and `graph/` pure and unit-testable without creating a window or GPU device.
- Keep public traits minimal—avoid speculative abstractions for future features (rotoscoping, tracking, OpenFX) until the MVP (`Read -> Grade/Blur -> Viewer`) works end-to-end.
- Follow standard Rust idioms (`cargo fmt` clean, no unnecessary `unwrap()` in runtime paths).

## Verification Gate
After every edit, run:
1. `cargo check`
2. `cargo test` (whenever touching `core/` or `graph/`)

Report the exact command output and fix any warnings/errors before stopping.
