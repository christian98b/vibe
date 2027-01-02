# Vibe Architecture

## Overview

Vibe is a desktop transcription app built with **Tauri** (Rust + TypeScript frontend).

## Components

### Desktop App (`desktop/`)

- **Frontend**: TypeScript + React (UI)
- **Backend**: Rust/Tauri (`desktop/src-tauri/`)
- Handles UI, file management, settings, analytics
- Spawns and communicates with the server via local HTTP

### Server (`server/`)

- **Language**: Rust on ggml (`whisper-rs`, `parakeet-rs`, `nemotron-rs`, `cohere-rs`, `zipformer-rs`, `vad-rs`, `nemotron-diarize-rs`)
- **Location**: `server/` in this repository, its own Cargo workspace; crate and binary `vibe-server`
- **Purpose**: single local process for audio transcription, model loading, streaming, and diarization, behind an OpenAI-compatible HTTP API
- Bundled as the `vibe-server` sidecar with the desktop app
- Diarization is in-process via `nemotron-diarize-rs` (Nemotron-3-Diarization GGUF from its `scripts/export.py`); Vibe does not bundle or spawn a separate binary
- **Build**: `server-libs.yml` publishes the prebuilt ggml libraries (`libraries-ggml-<version>-r<revision>`, inputs under `server/libs/`); `server-release.yml` publishes `server-v*` prereleases; `server-test.yml` runs a release across platforms
- **Distribution**: the app downloads the release named by `.server-version` at build time (`setup` task in the root `chorefile`); `chore server-build` stages an in-tree build instead. Server release assets per platform: `vibe-server-darwin-arm64-with-ffmpeg.tar.gz`, `vibe-server-darwin-amd64-with-ffmpeg.tar.gz`, `vibe-server-windows-amd64-with-ffmpeg.zip`, `vibe-server-windows-arm64-with-ffmpeg.zip` (mapped in `setup` since the ARM64 port), `vibe-server-linux-amd64`, `vibe-server-linux-arm64`. The ggml libraries ship separately as `ggml-libs-<platform>.tar.gz` from the `libraries-ggml-*` release (`windows-aarch64-msvc` flavor produced by `chore build-libs`).

### FFmpeg Helper

- macOS and Windows builds also bundle `ffmpeg` from the server release archives
- Vibe passes its path to the server with `VIBE_SERVER_FFMPEG_PATH`

### Downloaded on demand

Not part of the installers. Each comes from its own GitHub releases into the app's local data folder, and is checked against a SHA256 before use.

- **yt-dlp** ([Unlicense](https://github.com/yt-dlp/yt-dlp/blob/master/LICENSE); its executables bundle parts under other licenses): on the first use of links. The user picks when to update it, except for a YouTube link that failed, which updates it by itself unless update checks are off
- **Deno** ([MIT](https://github.com/denoland/deno/blob/main/LICENSE.md), © the Deno authors): when a YouTube link failed in a way a JavaScript runtime may fix (`desktop/src/lib/youtube-fallback.ts`). Version and hashes are pinned in `cmd/js_runtime.rs`

### Build Flow

1. Vibe CI runs `chore setup <target-triple>`
2. It downloads the prebuilt `vibe-server` from the `server-v*` release in `.server-version`
3. Binaries placed in `desktop/src-tauri/binaries/`
4. Tauri bundles `vibe-server` and, where configured, `ffmpeg` into the final app

## Key Point for Agents

Native runtime compatibility issues for transcription usually come from the server or its linked ggml libraries, not the Vibe UI code.

To fix one, change `server/` (a ggml fix goes in `server/libs/patches/` with a revision bump), tag a `server-v*` release, then bump `.server-version` here.

## Windows on ARM64 (aarch64-pc-windows-msvc)

Native ARM64 Windows builds have `windows-11-arm` release legs (contract:
`plans/windows-arm-support/`). Verified on a Snapdragon dev device: the workspace
compiles with `clang-cl` (`CC_aarch64_pc_windows_msvc=clang-cl` — `ring` and ggml
both refuse MSVC on ARM), the ggml libs build with clang-cl + Kitware's native ARM64
cmake and `-DGGML_OPENMP=OFF`, and the NSIS installer installs and launches natively.
Crypto stays on the existing providers (ring + aws-lc-rs via rustls); both compile
for ARM64 with clang-cl, so no provider switch was needed. Vulkan stays off on WoA.
Cohere Transcribe 2 additionally has a selectable Adreno OpenCL hybrid: encoder,
CTC and boundary-head work can run on the GPU while the decoder, KV caches and
alignment stay on the CPU. Whisper, Parakeet, Nemotron, Zipformer and diarization
remain CPU-only there, and the hardware settings are shown only for Cohere.
`ggml-rs-sys/build.rs` links ggml-vulkan on x86_64 Windows and ggml-opencl on
Windows ARM64. OpenCL.dll is resolved at runtime, not imported, so a missing driver
or ICD leaves server startup and CPU transcription working. The existing
`model.noGpu` and `model.gpuDevice` settings select the path; no config migration is
involved. Hardware evidence, numerical CPU/GPU differences and the separate release
gate are tracked in `plans/snapdragon-cohere-gpu/plan.json`.

`chore build-libs` produces the windows-aarch64-msvc libs locally (clang-cl + Ninja
+ Kitware's native ARM64 cmake, fetched by the task pinned by sha256), verified by a
whisper transcription bit-identical to the x64 server. The CI recipe also pins
clang-cl's target explicitly and checks each library's COFF machine before upload,
because the runner's LLVM may be x64-emulated.
