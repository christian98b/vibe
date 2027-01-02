# Building

### Prerequisites

[pnpm](https://pnpm.io/) | [uv](https://docs.astral.sh/uv/) | [Cargo](https://www.rust-lang.org/tools/install)

Install [chore](https://getchore.github.io/chore/) to use the tasks in the root `chorefile` (run `chore list` to see them; it includes each area's `tasks.chorefile`):

```console
# macOS / Linux
curl -fsSL https://getchore.github.io/chore/install.sh | sh
# Windows
irm https://getchore.github.io/chore/install.ps1 | iex
```

**Linux**:

```console
chore linux-deps
```

That is the apt list from [tauri/prerequisites/#setting-up-linux](https://v2.tauri.app/start/prerequisites/#linux)
plus what Vibe adds — alsa, xdo and the appindicator bindings. The release
workflow runs the same task, so the packages CI has are the packages you get.

**macOS**:

Make sure to install XCode from the AppStore and open it once so it will download essential macOS libraries.

**Windows on ARM64** (native `aarch64-pc-windows-msvc` development; verified on a
Snapdragon device, full port contract and research notes in
`plans/windows-arm-support/app_spec.txt`):

- Rust: use the native ARM64 toolchain (`rustup default stable-aarch64-pc-windows-msvc`).
  The MSVC ARM64 build tools and Windows SDK ARM64 libs come from the Visual Studio
  Installer ("MSVC v143 C++ ARM64 build tools").
- **clang is required** — MSVC cannot target ARM64 Windows here: `ring` fails without
  it, and ggml refuses MSVC on ARM outright ("MSVC is not supported for ARM, use
  clang"). Install LLVM (`winget install -e --id LLVM.LLVM`, gets the native ARM64
  build) and export `CC_aarch64_pc_windows_msvc=clang-cl` and
  `CXX_aarch64_pc_windows_msvc=clang-cl` for cargo builds.
- **Native ARM64 cmake** for the ggml libs: the pip/uv cmake is x64-emulated on WoA and
  reports `CMAKE_SYSTEM_PROCESSOR=AMD64`, which makes ggml compile x86 arch sources
  into the ARM64 build (duplicate symbols at link). Use Kitware's
  `cmake-<ver>-windows-arm64.zip` from the CMake releases. On CI, LLVM may also be
  x64-emulated even on `windows-11-arm`; `libs.chore` therefore passes
  `--target=aarch64-pc-windows-msvc` explicitly and checks every packaged library
  with `llvm-readobj`, so a wrong-architecture archive fails before upload.
- **Native ARM64 chore**: the install script fetches the x64 build when run from an
  emulated shell. Grab `chore-aarch64-pc-windows-msvc.zip` from the getchore release
  instead, so `$ARCH` and `platform-id` report arm64 (`windows-aarch64-msvc`).
- pnpm: install the exact version pinned in `packageManager` (`npm i -g pnpm@<pin>`);
  a newer global pnpm tries to auto-switch to the pin and fails silently.
- **Native vs cross**: the native flow (this device, and the `windows-11-arm` CI
  runners) is the verified full-build flow — build on WoA with the native ARM64
  toolchain. Cross-compiling also works for checks: from the x64 Windows
  toolchain (`rustup target add aarch64-pc-windows-msvc --toolchain
  stable-x86_64-pc-windows-msvc`), `cargo +stable-x86_64-pc-windows-msvc check
  -p vibe --target aarch64-pc-windows-msvc` succeeds on this device (verified
  session 5; the x64 toolchain runs under emulation here, a physical x64 host
  was not available). A full cross *link* additionally needs the MSVC ARM64
  build tools + Windows SDK ARM64 libs on the host (init.sh checks for them) and
  the clang-cl env for ring/aws-lc-sys; the ggml libs still need the clang-cl +
  native-cmake recipe below, which `chore build-libs` encodes.
- **Sidecars**: `chore setup aarch64-pc-windows-msvc` maps to
  `vibe-server-windows-arm64-with-ffmpeg.zip` in the server release pinned by
  `.server-version`. A 404 means that pinned release does not carry the asset yet;
  publish it before building, or stage the sidecars from in-tree builds
  (`chore server-build aarch64-pc-windows-msvc` once the ggml bundle is published,
  or copy a locally built `vibe-server.exe` plus a winarm64 ffmpeg into
  `desktop/src-tauri/binaries/` under their triple names). The ffmpeg inside that
  asset is pinned in `server/chorefile` `package-release`: FFmpeg-Builds (BtbN)
  winarm64 GPL at the immutable `autobuild-2026-12-24-14-01` tag, sha256-pinned
  (GyanD, the amd64 source, publishes no arm64 build; GPL matches the amd64
  essentials build's license).
- **Adreno OpenCL**: `chore build-libs` downloads the pinned Khronos headers and
  uses Python for embedded kernels; cargo linking needs no OpenCL SDK or import
  library. Patches 0007/0008 provide runtime loading and the X1E Q8 workaround.
  A Qualcomm driver/ICD is needed only for GPU inference; without it, the server
  starts and Cohere runs on the CPU. Other engines and diarization stay on the CPU.
  See `plans/snapdragon-cohere-gpu/plan.json` for the limited hybrid design,
  validation evidence and separate release gate.
- **Known ggml gaps on WoA** (MSVC refusal, OpenMP off, advapi32, llvm-rc,
  OpenCL runtime loading): documented with the recipe in
  `server/docs/BUILDING.md` ("Windows on ARM64").
- **Installing ARM64 over an existing x64 install** (verified on a WoA device):
  NSIS performs an in-place upgrade — same install dir, every payload file
  replaced with the ARM64 build, a single uninstall entry, no block or migration
  prompt. App data is untouched because it lives in the per-identifier profile
  dir (`%APPDATA%/<identifier>` for settings/projects/logs, `%LOCALAPPDATA%/
  <identifier>` for downloaded models and the yt-dlp cache), not the install dir,
  and the identifier does not encode the arch. Settings, projects and downloaded
  GGUF models are arch-independent and carry over as-is (verified live: a
  display-language change written by an x64 session rendered in German after the
  ARM64-over-x64 upgrade, and the profile's whisper model transcribed on both
  arches). The one arch-specific cache is yt-dlp, and its filename is
  arch-disambiguated at compile time (`yt-dlp.exe` vs `yt-dlp_arm64.exe`,
  `cmd/ytdlp.rs` `get_binary_name`), so each arch downloads and runs its own
  binary — no wrong-arch execution, at the cost of one duplicate download per
  arch. The vc_redist hook picks the runtime by installer filename (`_x64-` /
  `_arm64-`), so an x64 install on WoA keeps the x64 runtime for emulation and
  an ARM64 install gets the ARM64 runtime.

## Build

```console
chore dev      # fetch the sidecars, then run the app
chore build    # fetch the sidecars, then build for production
```

Both start with `chore setup`, which downloads the sidecars from the server
release pinned by `.server-version` into `desktop/src-tauri/binaries/`. The same steps by hand:

```console
chore setup
cd desktop
pnpm install
pnpm exec tauri dev    # or: pnpm exec tauri build
```

`chore setup` takes a target triple for cross-compiles — `chore setup
x86_64-pc-windows-msvc` — which is how the release workflow uses it. Without one
it fetches for this machine.

On macOS, `chore upgrade` builds the app, replaces `/Applications/vibe.app` and
relaunches it.

## Build the server locally (dev)

The engine lives in `server/` and ships as the `vibe-server` sidecar. To run the
app against a build of the tree instead of the pinned release:

```console
chore setup            # ffmpeg and the released server, once
chore server-build     # fetch the ggml libraries, build server/, stage it as the sidecar
```

`server-build` puts `vibe-server-<triple>` where `setup` put the release, so
`tauri dev` and `tauri build` pick it up unchanged. See `server/docs/BUILDING.md`
for the engine on its own.

## Test

```console
chore test     # frontend tests (vitest)
```

Rust tests:

```console
export RUST_LOG=trace
cargo test -- --nocapture
```

# Lint

```console
chore ci           # everything below, in one go
chore lint         # eslint, then cargo fmt and clippy with CI's flags
chore format       # prettier and cargo fmt, in place
chore check-types  # tsc over desktop and website
chore check-i18n   # translation coverage against en-US
```

# Create new release

1. Add the release notes at `i18n/changelog/<version>.md` and commit them to `main`.
2. Fetch `main`, tag its current tip with a release request, and push the tag. For
   example, for version 3.5.0:

    ```console
    git fetch origin main
    git tag release-v3.5.0 origin/main
    git push origin release-v3.5.0
    ```

The requested version must be the same as or newer than the version in
`tauri.conf.json`; downgrades are rejected. The Release workflow checks that the
request tag points at the current `main` tip, sets `desktop/src-tauri/tauri.conf.json`
to the requested version, generates the translation types, and runs the
version-updater tests, type and translation checks, frontend tests, and Rust
workspace tests. If the version changed, it commits and pushes the bump to `main`
only after those tests pass.

The workflow creates a draft prerelease targeted at that verified commit. The
Windows x64 and ARM64 jobs run sequentially and upload their installers, updater
artifacts and architecture entries to `latest.json` in the draft. Serializing the
legs lets `tauri-action` merge both architectures without concurrent updates to the
same asset. Only after both jobs succeed does the final job publish the release;
GitHub then creates the real `v<version>` tag at the verified SHA. Immediately before
publishing, it rechecks `main` and leaves the draft unpublished if a newer version
has landed. The `release-v<version>` request tag remains on the original commit,
while the real release tag includes any version bump. Existing tags and releases
are never replaced, and runs for the same request tag are serialized.

If `main` advances before the version push, the workflow stops before creating a
draft. Move the request tag to the current `origin/main` and retry. If a build leg
fails, the release stays a draft and no real `v<version>` tag is created. After
fixing the problem, delete the draft, move the `release-v<version>` request tag to
the current `origin/main`, and push it again to retry. Do not delete a published
release as part of a retry.

Updater artifacts are signed on every tag. Authenticode signing is opt-in through
the `VIBE_SIGN_WINDOWS=true` repository variable or the manual `sign-windows`
input; without it, Windows may show a SmartScreen warning. Users get the release
only once an updater channel points at it; channel promotion remains manual — see
[UPDATER.md](UPDATER.md). For the fork's Pages and release-asset migration, see
[FORK.md](FORK.md).

# Landing

## Compress images

```console
pnpx tinypng-go static/*.png
```

## Privacy policy PDF

Edit `website/public/privacy_policy.md`, which the website shows, then make the PDF people download from it (needs Chrome and `pnpm install` in `website/`):

```console
uv run scripts/privacy_pdf.py
```

## Normalize wav file for tests

```console
ffmpeg -i file.wav -ar 16000 -ac 1 -c:a pcm_s16le normal.wav
```

## Edit PR before merge

1. Install [gh cli](https://cli.github.com/)

```console
gh pr checkout <url>
git push <fork url>
```

## Update packages

```console
pnpm install
pnpx ncu -u
cd src-tauri
cargo install cargo-edit
rm -rf ../Cargo.lock
CARGO_NET_GIT_FETCH_WITH_CLI=true cargo upgrade
# OR
cargo +nightly -Zunstable-options update --breaking
```

## Clear Github actions cache

```console
gh cache delete -a
```

## Notes

- Always update crates and lock in specific commit so it will be easy to revert!!
- Don't upgrade important crates such as tauri as long as it stable and works and there's no real need!!

## Windows Code Signing

See [Windows Code Signing](https://gist.github.com/thewh1teagle/06022cf1ec17a62949377a17c1b590bd)

Install Windows SDK:

```console
winget install -e --id Microsoft.WindowsSDK.10.0.26100
```

Generate a self-signed certificate (valid 10 years):

```console
openssl req -x509 -newkey rsa:2048 -keyout key.pem -out cert.pem -days 3650 -nodes -subj "/CN=Vibe" -addext "extendedKeyUsage=codeSigning"
openssl pkcs12 -export -out cert.pfx -inkey key.pem -in cert.pem -password pass:YOUR_PASSWORD
base64 -i cert.pfx
```

Copy the base64 output and update GitHub secrets:

- `WINDOWS_CERTIFICATE` — the base64 output
- `WINDOWS_CERTIFICATE_PASSWORD` — the password used above

Then delete the local files:

```console
rm key.pem cert.pem cert.pfx
```

## Analytics (Optional)

Vibe uses [Aptabase](https://aptabase.com/) for analytics. Not required for development. To enable, set these env vars at build time:

```console
export APTABASE_APP_KEY="A-..."
export APTABASE_BASE_URL="https://..."
```

## Gotchas

## Build faster in dev mode (useful in Windows)

```console
rustup nightly install
rustup component add rustc-codegen-cranelift-preview --toolchain nightly
# Unix
CARGO_PROFILE_DEV_CODEGEN_BACKEND="cranelift" cargo +nightly build -Zcodegen-backend
# Powershell
$env:CARGO_PROFILE_DEV_CODEGEN_BACKEND="cranelift" ; cargo +nightly build -Zcodegen-backend
```
