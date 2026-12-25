# Session 1 plan + research notes — Windows on ARM64 port

Companion to `app_spec.txt` (the contract) and `windows-arm-support_001.py`
(generator of `feature_list.json`). Plan-validation-script convention:
`plans/<name>/<name>_001.py` + `.md`.

## Question

Can Vibe ship a native Windows-on-ARM64 install option (NSIS installer + updater
channel entry), with the full native stack (Tauri app, vibe-server sidecar with all
ggml engines incl. the new cohere-rs, ffmpeg sidecar)?

## Answer (short)

Yes — the toolchain already pinned in the repo supports it. The one real engineering
risk is the ggml CPU backend on Windows ARM64 (MSVC NEON gaps); everything else is
configuration, packaging and CI work. x64-emulation on WoA already runs today's build,
so this port is about native performance (ggml inference) and compatibility, not about
making WoA work at all.

## What was verified against source (not just web summaries)

| Claim | Evidence |
|---|---|
| NSIS bundler supports aarch64 | tauri-cli 2.10.0's own Cargo.lock pins tauri-bundler 2.8.0; in that crate `binary_arch()` maps `aarch64*` → `Arch::AArch64` (settings.rs) and the NSIS bundler maps it to `"arm64"` (nsis/mod.rs:183), pinning NSIS 3.11 |
| Updater resolves an ARM64 Windows key | tauri-plugin-updater 2.10.0 (repo Cargo.lock), updater.rs `updater_arch()`: `cfg!(target_arch = "aarch64")` → `"aarch64"`; lookup order `{os}-{arch}-{installer}` then `{os}-{arch}` → `windows-aarch64-nsis`, `windows-aarch64` |
| Sidecar naming fits | root chorefile already names sidecars `vibe-server-<triple>.exe`; Tauri externalBin expects exactly that |
| ggml libs are self-built per platform | server-libs.yml matrix (windows msvc+gnu flavors), server/libs/libs.chore `platform-id`/`build-libs`/`fetch-libs`; patches dir exists for upstream gaps |

## Web leads to verify during implementation

- GitHub-hosted `windows-11-arm` runners GA (actions/runner-images) → native CI legs
- WebView2 Runtime ARM64 (Microsoft) → installer/runtime story
- BtbN/FFmpeg-Builds `*-winarm64-gpl/lgpl.zip` → ffmpeg sidecar (check license vs current)
- ggml on Windows ARM64: MSVC NEON incomplete (ggml-org/llama.cpp#8446); PRs #7191, #28362
  (MSVC/LLVM ARM64 builds) → mitigation: clang-cl CPU backend or a patch in server/libs/patches

## Repo-specific findings that shape the work

- `chore setup <triple>` is already triple-parameterized; it fails loudly for unpublished
  triples — the new asset branch is a small, well-contained change.
- `cmd/app.rs::is_avx2_enabled()` returns `true` on non-x86 and feeds ggml CPU-variant
  selection → must be audited for ARM64 (feature in the list).
- Updater channel files are generated (scripts/channel.py in the release workflow), so the
  new platform keys belong there, not in hand-edited JSON.
- `desktop/src-tauri/src/updater/` has a single owner (docs/UPDATER.md) — prefer
  channel/config-side changes.
- Release workflow matrix: macos x2, ubuntu x2 (incl. ubuntu-22.04-arm), windows-latest x64.
  A windows-11-arm leg is additive.

## Validation performed this session

- `uv run plans/windows-arm-support/windows-arm-support_001.py` → writes feature_list.json
  and asserts the skill minimums: 205 total (≥200), both categories present, 25 tests with
  10+ steps (≥25), all `passes: false`. Output: "skill requirements OK".
- No code changed; nothing else to validate yet. First implementation validation belongs to
  the toolchain + ggml SPIKE features.
