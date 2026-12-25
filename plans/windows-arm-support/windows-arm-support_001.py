# /// script
# requires-python = ">=3.10"
# ///
"""Session-1 generator for plans/windows-arm-support/feature_list.json.

One-shot bootstrap for the Windows-on-ARM64 long-running contract (see app_spec.txt
in this folder). Run once: `uv run plans/windows-arm-support/windows-arm-support_001.py`.

The generated feature_list.json is the contract future agents work through:
never remove or edit entries afterwards, only flip "passes" to true with evidence
noted in claude-progress.txt. Re-running this script would overwrite that state,
so it is kept only as documentation of how the list was built.

Tags used in descriptions:
  [ci-arm]      runnable on a GitHub-hosted windows-11-arm runner
  [woa-device]  needs a physical Windows-on-ARM device (or self-hosted ARM64 runner)
"""

import json
import pathlib

FEATURES: list[dict] = []


def f(description: str, steps: list[str], category: str = "functional") -> None:
    FEATURES.append(
        {
            "category": category,
            "description": description,
            "steps": steps,
            "passes": False,
        }
    )


TRIPLE = "aarch64-pc-windows-msvc"

# ---------------------------------------------------------------- toolchain
f("[toolchain][ci-arm] Rust target aarch64-pc-windows-msvc is installed and visible",
  ["Run `rustup target add aarch64-pc-windows-msvc` on a windows-11-arm runner",
   "Run `rustup target list --installed` and confirm aarch64-pc-windows-msvc is listed",
   "Run `rustc --print target-list | grep aarch64-pc-windows-msvc` and confirm the target exists"],
  )
f("[toolchain] MSVC ARM64 build tools are detected with a clear error when missing",
  ["Locate where the build could fail with a cryptic MSVC error on a machine without ARM64 build tools",
   "Add a check (chore task or build script) that verifies the MSVC ARM64 toolchain and Windows SDK ARM64 libs are present",
   "Run the check on a machine without the tools and confirm it prints an actionable message",
   "Run the check on a machine with the tools and confirm it passes"])
f("[toolchain][ci-arm] Desktop app compiles for ARM64: cargo check -p vibe --target aarch64-pc-windows-msvc",
  ["On a windows-11-arm runner, check out the branch",
   "Run `cargo check -p vibe --target aarch64-pc-windows-msvc` from the repo root",
   "Confirm it finishes without errors",
   "Record the command and result in claude-progress.txt"])
f("[toolchain][ci-arm] Server workspace compiles for ARM64",
  ["On a windows-11-arm runner, `cd server`",
   "Run `cargo check --target aarch64-pc-windows-msvc`",
   "Confirm all server crates (vibe-server and the engine crates) check cleanly",
   "Record the result in claude-progress.txt"])
f("[toolchain] Cross-compiling from an x64 Windows host works",
  ["On an x64 Windows machine, install the MSVC ARM64 build tools and `rustup target add aarch64-pc-windows-msvc`",
   "Run `cargo check -p vibe --target aarch64-pc-windows-msvc`",
   "Confirm it succeeds (linking may need the ARM64 SDK libs; document any extra setup)",
   "Note in docs/BUILDING.md whether cross or native is the supported dev flow"])
f("[toolchain] init.sh runs idempotently and prints useful next steps",
  ["Run `bash plans/windows-arm-support/init.sh` twice in a row",
   "Confirm the second run changes nothing and reports already-satisfied steps",
   "Confirm the output names the next unimplemented feature area"])
f("[toolchain] Frontend build is arch-independent and still succeeds",
  ["`cd desktop && pnpm install`",
   "`pnpm build`",
   "Confirm dist/ is produced unchanged (the frontend is plain web assets)"])
f("[toolchain] chore tasks used by the port accept the new triple",
  ["Run `chore list` and identify setup, server-build, fetch-libs, build-libs",
   "Run each with aarch64-pc-windows-msvc where applicable",
   "Confirm none of them hardcode x86_64 in a way that breaks the new triple",
   "Fix and document any that do"])
f("[toolchain][ci-arm] Desktop Rust unit tests pass on ARM64",
  ["On a windows-11-arm runner, run `cargo test --target aarch64-pc-windows-msvc` from the repo root",
   "Confirm the desktop crate tests pass natively (not under emulation)",
   "Record failures, if any, as new findings in claude-progress.txt"])
f("[toolchain][ci-arm] meeting-detect crate tests pass on ARM64",
  ["Run `cargo test -p meeting-detect --target aarch64-pc-windows-msvc` on a windows-11-arm runner",
   "Confirm all tests pass"])
f("[toolchain] Audit build scripts for x86_64 hardcoding",
  ["Grep the repo (desktop/src-tauri/build.rs, build scripts, chorefiles, workflows) for x86_64/amd64 assumptions",
   "List every hit in claude-progress.txt with a keep/fix decision for ARM64",
   "Fix the ones that break the ARM64 build"])
f("[toolchain] docs/BUILDING.md gains a Windows-on-ARM64 section",
  ["Document the prerequisites: MSVC ARM64 build tools, Windows SDK ARM64, rustup target",
   "Document native (windows-11-arm) vs cross (x64 host) build flows",
   "Document `chore setup aarch64-pc-windows-msvc` once the sidecar asset exists"])

# ---------------------------------------------------------------- server-libs (ggml)
f("[server-libs] platform-id prints windows-aarch64-msvc for the ARM64 Windows build",
  ["Open server/libs/libs.chore and read the platform-id task",
   "Extend it so an ARM64 Windows build yields `windows-aarch64-msvc` (arch mapping currently knows amd64 only)",
   "Run `chore platform-id` on an ARM64 Windows host (or with the right env) and confirm the output",
   "Confirm existing platforms still print their previous ids (regression)"])
f("[server-libs] lib-flavor works for the ARM64 Windows build",
  ["Read the lib-flavor task in server/libs/libs.chore",
   "Confirm VIBE_SERVER_WINDOWS_LIB_FLAVOR=msvc is accepted for the ARM64 build",
   "Confirm invalid values still fail loudly"])
f("[server-libs][ci-arm] SPIKE: ggml CPU backend builds for aarch64-pc-windows-msvc",
  ["On a windows-11-arm runner, run `chore build-libs` (server/libs/libs.chore) for windows-aarch64-msvc",
   "If MSVC NEON intrinsics fail (known upstream gap, ggml-org/llama.cpp#8446), try clang-cl for the CPU backend",
   "If that fails too, add a patch under server/libs/patches/ following the existing patch convention",
   "Record which approach worked, with commands, in claude-progress.txt — this spike gates the whole port"])
f("[server-libs][ci-arm] Built ARM64 ggml libs actually compute (smoke test, not just compile)",
  ["Write a tiny Rust test that links ggml-rs-sys against the built ARM64 libs",
   "Run a small matmul/add on a windows-11-arm runner",
   "Compare the result against the same computation on x64 (bit-exact or within float tolerance)",
   "Confirm NEON kernels are actually used (not a slow scalar fallback) or document the fallback"])
f("[server-libs] CPU-variant lib set for ARM64 is defined",
  ["Decide: one generic arm64 CPU lib, or named variants (the x64 build ships ggml-cpu-hsw/sse/x64.lib)",
   "Implement the variant set in build-libs",
   "Make the archive layout match what fetch-libs extracts into server/libs/lib",
   "Document the decision in server/libs/libs.chore comments"])
f("[server-libs] Vulkan decision for windows-aarch64-msvc is documented",
  ["Check whether GGML_VULKAN=ON is viable on Windows on ARM (Qualcomm Adreno) at implementation time",
   "Default to the CPU baseline if unsure; Vulkan on WoA is out of scope for the first release",
   "Make the build-libs flags match the decision and say why in a comment"])
f("[server-libs][ci-arm] server-libs.yml builds and uploads ggml-libs-windows-aarch64-msvc.tar.gz",
  ["Add a windows-11-arm matrix leg to .github/workflows/server-libs.yml",
   "Run the workflow manually and confirm the archive is attached to the libs release tag",
   "Confirm the existing legs (macos, linux, windows msvc/gnu x64) still pass"])
f("[server-libs] chore fetch-libs downloads the new archive on an ARM64 host",
  ["On a windows-11-arm runner (or WoA device), run `chore fetch-libs` in server/",
   "Confirm ggml-libs-windows-aarch64-msvc.tar.gz is downloaded and extracted to server/libs/lib",
   "Confirm the lib files are ARM64 (PE/COFF machine type of a sample .lib member)"])
f("[server-libs] ggml version pinning stays deliberate",
  ["Read server/libs/ggml-version and libs-tag",
   "Confirm the ARM64 build uses the same pinned ggml tag as other platforms (or record a deliberate bump)",
   "Confirm patches in server/libs/patches apply cleanly to that tag for the ARM64 build"])
f("[server-libs][ci-arm] Server crates that link ggml pass their tests on ARM64",
  ["On a windows-11-arm runner with fetch-libs done, run the ggml-rs-sys tests",
   "Run the engine crate tests that link ggml (see the engines section)",
   "Confirm no wrong-arch link errors and no runtime failures"])
f("[server-libs] x64 Windows lib flavors (msvc + gnu) are unchanged",
  ["Re-run the existing windows-latest legs of server-libs.yml",
   "Confirm the produced archives are equivalent to the previous release",
   "Record the comparison in claude-progress.txt"])
f("[server-libs] server/docs/BUILDING.md documents the ARM64 lib build",
  ["Add a Windows ARM64 section: prerequisites, build-libs, fetch-libs, known ggml gaps",
   "Cross-link to plans/windows-arm-support/app_spec.txt for the research notes"])

# ---------------------------------------------------------------- server
f("[server][ci-arm] vibe-server builds for ARM64",
  ["On a windows-11-arm runner with ggml libs fetched, `cd server`",
   "Run `cargo build -p vibe-server --release --target aarch64-pc-windows-msvc`",
   "Confirm the binary is produced and is an ARM64 PE"])
f("[server][ci-arm] vibe-server starts natively on ARM64",
  ["Run the built vibe-server on a windows-11-arm runner",
   "Confirm it answers its health/version endpoint",
   "Confirm the log shows the correct arch and ggml backend"])
f("[server] server-release.yml publishes a windows-arm64 binary",
  ["Add a windows-11-arm leg to .github/workflows/server-release.yml",
   "Produce `vibe-server-windows-arm64.exe` like the amd64 leg produces vibe-server-windows-amd64.exe",
   "Run the workflow and confirm the asset lands on the server-v* tag"])
f("[server] server-release.yml packages vibe-server-windows-arm64-with-ffmpeg.zip",
  ["Extend the packaging step (chore package-release) to take windows + arm64",
   "Produce the zip with vibe-server.exe and ffmpeg.exe inside, mirroring the amd64 archive",
   "Confirm the archive uploads to the same server release tag"])
f("[server][ci-arm] server-test.yml runs on windows-11-arm",
  ["Add a windows-11-arm leg to .github/workflows/server-test.yml",
   "Confirm the server test suite passes natively on ARM64",
   "If a leg is not feasible yet, document why in the workflow and in claude-progress.txt"])
f("[server] Binary hygiene checks have an ARM64 equivalent",
  ["Read the macOS weak-import check in server-release.yml",
   "Decide the Windows ARM64 equivalent (e.g. dumpbin /headers for machine type and imports)",
   "Implement it or document why it is not applicable"])
f("[server] .server-version pinning works with an ARM64-capable server release",
  ["Publish a server release that includes the windows-arm64 assets",
   "Bump .server-version to it",
   "Confirm `chore setup` for existing triples still resolves the same assets as before"])
f("[server] No hardcoded arch-specific paths in the server",
  ["Grep server/ for x86_64/amd64/AVX assumptions in model loading and backend selection",
   "List hits in claude-progress.txt with a decision for each",
   "Fix the ones that would break on ARM64"])

# ---------------------------------------------------------------- sidecars
f("[sidecars] chorefile setup maps the new triple to the windows-arm64 asset",
  ["Open the root chorefile `setup` task",
   "Add a branch: aarch64-pc-windows-msvc -> vibe-server-windows-arm64-with-ffmpeg.zip",
   "Keep the existing branches byte-identical",
   "Run `chore setup aarch64-pc-windows-msvc` and confirm it fetches and extracts"])
f("[sidecars] setup places correctly named sidecars for Tauri",
  ["After `chore setup aarch64-pc-windows-msvc`, list desktop/src-tauri/binaries/",
   "Confirm `vibe-server-aarch64-pc-windows-msvc.exe` exists (Tauri's externalBin naming)",
   "Confirm `ffmpeg-aarch64-pc-windows-msvc.exe` exists",
   "Confirm a re-run prints 'already in place' (idempotency check covers the new triple)"])
f("[sidecars] ffmpeg winarm64 source is chosen, license-checked and pinned",
  ["Check what license/ source the current ffmpeg sidecar ships (see the server release packaging)",
   "Pick a winarm64 build (BtbN/FFmpeg-Builds publishes winarm64 gpl/lgpl builds — verify at implementation time)",
   "Pin it by URL + sha256 in the packaging flow, like the other sidecars",
   "Record the choice and license reasoning in claude-progress.txt"])
f("[sidecars] chore server-build stages an ARM64 sidecar from the tree",
  ["Run `chore server-build aarch64-pc-windows-msvc` on an ARM64 host",
   "Confirm it puts vibe-server-aarch64-pc-windows-msvc.exe where setup would have",
   "Confirm `tauri dev`/`tauri build` pick it up unchanged"])
f("[sidecars] Cross setup from an x64 host never executes wrong-arch binaries",
  ["Read the setup task's host-vs-target suffix handling (the $exe comment)",
   "Run `chore setup aarch64-pc-windows-msvc` from an x64 Windows host",
   "Confirm no ARM64 binary is executed and no wrong chmod/move happens"])
f("[sidecars] e2e config picks the ARM64 sidecars for an ARM64 e2e build",
  ["Read desktop/src-tauri/tauri.e2e.conf.json and the e2e chore tasks",
   "Make the e2e build use the aarch64 sidecars when built for aarch64-pc-windows-msvc",
   "Confirm an x64 e2e build still uses the x64 sidecars"])
f("[sidecars] Unknown-triple failure message still works",
  ["Run `chore setup <some-unpublished-triple>`",
   "Confirm it fails with 'the server publishes no build for <triple>'"])
f("[sidecars] docs/BUILDING.md sidecar documentation lists the windows-arm64 asset",
  ["Update the setup/build docs with the new asset name",
   "Mention the ffmpeg winarm64 pin and where it comes from"])

# ---------------------------------------------------------------- desktop-build
f("[desktop-build][ci-arm] tauri build produces an ARM64 NSIS installer",
  ["On a windows-11-arm runner: `chore setup aarch64-pc-windows-msvc`",
   "`cd desktop && pnpm install`",
   "`pnpm exec tauri build --target aarch64-pc-windows-msvc --bundles nsis`",
   "Confirm the build finishes and an installer exe is produced",
   "Record the exact command in claude-progress.txt"])
f("[desktop-build][ci-arm] The produced vibe.exe is a native ARM64 PE",
  ["Locate the built vibe.exe",
   "Check the PE machine type (0xAA64 for ARM64) with dumpbin /headers or a Python PE parse",
   "Confirm it is not an x64 binary running under emulation"])
f("[desktop-build] Both sidecars are bundled beside the binary",
  ["Inspect the bundle output (NSIS staging dir)",
   "Confirm vibe-server and ffmpeg for aarch64-pc-windows-msvc are included via externalBin",
   "Confirm no x64 sidecar slipped in"])
f("[desktop-build] Frontend assets load in the ARM64 build",
  ["Run the built app on a windows-11-arm runner",
   "Confirm the main window renders (screenshot or webdriver check)",
   "Confirm the dev console/log shows no missing-asset errors"])
f("[desktop-build] Updater artifacts are produced for the ARM64 target",
  ["Run the tauri build with createUpdaterArtifacts active (it is on in tauri.conf.json)",
   "Confirm the .sig signature file and updater archive for the ARM64 nsis bundle exist",
   "Confirm their names follow the same pattern as the x64 artifacts"])
f("[desktop-build] Release profile works for ARM64",
  ["Confirm the workspace release profile (lto, codegen-units=1, panic=abort, opt-level=s) links on ARM64",
   "If a profile setting breaks the ARM64 link, document it and adjust minimally"])
f("[desktop-build] Capabilities and permissions are unchanged and valid",
  ["Diff desktop/src-tauri/capabilities/ against main — expect no changes",
   "Confirm the ARM64 build runs with the same permissions as x64"])

# ---------------------------------------------------------------- engines
ENGINES = [
    ("whisper", "whisper-rs", "transcribes server/fixtures/single.wav with a whisper catalog model",
     "the transcript matches the fixture's expected text"),
    ("parakeet", "parakeet-rs", "transcribes server/fixtures/single.wav with a parakeet catalog model",
     "the transcript matches the fixture's expected text"),
    ("cohere", "cohere-rs", "transcribes server/fixtures/single.wav with a cohere_v2 GGUF model (the engine added on the cohere-transcribe branch)",
     "the transcript matches the expected text word for word"),
    ("nemotron", "nemotron-rs", "transcribes server/fixtures/single.wav with a nemotron catalog model",
     "the transcript matches the fixture's expected text"),
    ("nemotron-diarize", "nemotron-diarize-rs", "diarizes server/fixtures/multi.wav with a nemotron-diarize model",
     "the speaker segments match the expected speakers and times"),
    ("zipformer", "zipformer-rs", "transcribes server/fixtures/single.wav with a zipformer catalog model",
     "the transcript matches the fixture's expected text"),
    ("vad", "vad-rs", "runs VAD over server/fixtures/single.wav",
     "the detected speech regions match the expected timestamps"),
]

for name, crate, task, check in ENGINES:
    f(f"[engines][ci-arm] {name}: crate tests pass on ARM64",
      [f"On a windows-11-arm runner with ggml libs fetched, `cd server`",
       f"Run `cargo test -p {crate} --target {TRIPLE}`",
       "Confirm all tests pass natively",
       "Record the result in claude-progress.txt"])
    f(f"[engines][ci-arm] {name}: vibe-server on ARM64 {task}",
      ["Build vibe-server for aarch64-pc-windows-msvc on a windows-11-arm runner (see server features)",
       "Fetch the ggml libs for windows-aarch64-msvc (chore fetch-libs)",
       "Obtain the model file from the website catalog (or the repo's model fixtures)",
       "Start the ARM64 vibe-server with that model loaded",
       f"Call the transcription endpoint with server/fixtures/single.wav (or multi.wav for diarize)",
       f"Verify {check}",
       "Verify word/segment timestamps are present, monotonic and inside the audio duration (where the engine supports them)",
       "Check the server log for warnings about fallback kernels or wrong-arch libs",
       "Compare the output against the same request on the x64 server (text equal, timestamps within tolerance)",
       "Stop the server and record command + result in claude-progress.txt"])
    f(f"[engines][woa-device] {name}: dictation through the desktop app on a WoA device",
      ["Install the ARM64 build on a Windows-on-ARM device",
       "Open Settings and select a model for the engine",
       "Download the model through the model manager and watch the hash verification pass",
       "Grant microphone permission when prompted",
       "Trigger a dictation (global shortcut or UI) and speak a known sentence",
       "Confirm the recording indicator shows during recording",
       "Confirm the transcript appears with the expected text",
       "Confirm word-level timestamps render in the transcript view (where supported)",
       "Check the app log for engine errors",
       "Record device model, Windows build and result in claude-progress.txt"])
    f(f"[engines] {name}: model download + sha256 verification works in the ARM64 app",
      ["In the ARM64 app, open the model manager",
       f"Download a {name} model from the catalog",
       "Confirm the downloaded file's sha256 matches the catalog hash (the app verifies on download)",
       "Confirm the model then loads and runs (ties into the dictation test above)"])

f("[engines][ci-arm] cohere: CTC forced alignment matches the x64 reference on ARM64",
  ["Run the cohere-rs alignment tests on a windows-11-arm runner",
   "Transcribe the same reference clip on ARM64 and on x64",
   "Compare word-boundary placements: within the published 0-5 cs tolerance",
   "Record the comparison in claude-progress.txt"])
f("[engines][ci-arm] cohere: long-form chunking keeps every word exactly once on ARM64",
  ["Take the 50 s long-form fixture used in the engine's commit message",
   "Transcribe it on the ARM64 server",
   "Verify no word is duplicated or dropped across the VAD chunk seam",
   "Compare against the x64 output"])
f("[engines][ci-arm] cohere: auto language detection (ja/zh) works on ARM64",
  ["Transcribe the Japanese and Chinese reference clips on the ARM64 server with auto detection",
   "Confirm the detected language and transcript match the published reference",
   "Record the result in claude-progress.txt"])
f("[engines][ci-arm] cohere: mel frontend matches reference vectors on ARM64",
  ["Run the cohere-rs mel/loader unit tests on a windows-11-arm runner",
   "Confirm pre-emphasis and mel filterbank outputs match the checked-in test vectors",
   "Investigate any float drift beyond tolerance (NEON vs x64 SIMD ordering)"])
f("[engines][ci-arm] vibe-server ARM64: HTTP API behaves like x64",
  ["Start the ARM64 server and the x64 server side by side (different ports)",
   "Call health, model-list and transcribe on both",
   "Compare status codes and response shapes",
   "Run two transcribe requests concurrently on the ARM64 server and confirm both succeed"])
f("[engines] Engine routing picks the right engine per model type on ARM64",
  ["Load one catalog model per engine type into the ARM64 server",
   "Confirm cohere_v2 GGUF routes to cohere-rs, whisper GGML to whisper-rs, etc.",
   "Confirm an unknown model type fails with a clear error, not a panic"])

# ---------------------------------------------------------------- installer
f("[installer][ci-arm] NSIS installer builds with an arm64 filename",
  ["Run the ARM64 tauri build (see desktop-build)",
   "Confirm the installer is named `vibe_<version>_arm64-setup.exe` (arch suffix like the x64 `_x64-setup.exe`)",
   "If the name lacks the arch, fix the bundler config/naming so users can tell them apart"])
f("[installer][ci-arm] Silent install works on windows-11-arm",
  ["Copy the ARM64 installer to a windows-11-arm runner",
   "Run it with /S (silent)",
   "Confirm vibe.exe, both sidecars and the uninstaller land in the install dir",
   "Confirm the install log/registry shows a complete install"])
f("[installer][woa-device] Interactive install on a WoA device",
  ["Download the ARM64 installer on a Windows-on-ARM device",
   "Run the wizard and step through every page (license, dir, shortcuts)",
   "Confirm branding and text render correctly (screenshot each page)",
   "Finish the install and launch the app from the last page",
   "Record device + Windows build in claude-progress.txt"])
f("[installer] vc_redist.nsh installs the ARM64 VC++ redistributable",
  ["Read desktop/src-tauri/vc_redist.nsh",
   "Make the hook detect the install arch and fetch the ARM64 vc_redist (not x64) on ARM64",
   "Verify on a WoA device/VM that the ARM64 redist registry key appears after install",
   "Confirm the x64 installer still installs the x64 redist (regression)"])
f("[installer][woa-device] WebView2 Runtime is present after install",
  ["On a clean WoA device/VM without WebView2, install the ARM64 build",
   "Confirm the app window renders (runtime present or the bootstrapper installed the ARM64 runtime)",
   "If a runtime install is needed, confirm the ARM64 runtime is what gets installed"])
f("[installer][ci-arm] Installed app launches on windows-11-arm",
  ["Silent-install on a windows-11-arm runner",
   "Launch the installed vibe.exe",
   "Confirm the main window appears (webdriver/screenshot) and the process is native ARM64",
   "Quit cleanly"])
f("[installer] Shortcuts and uninstaller entry are correct",
  ["After install, check the Start menu shortcut name and icon",
   "Check Apps & Features (or the registry uninstall key) shows the right name/version",
   "Confirm the entries are in the 64-bit registry view on ARM64"])
f("[installer][ci-arm] Uninstall is clean",
  ["Run the uninstaller on a windows-11-arm runner",
   "Confirm the app dir, sidecars, shortcuts and registry keys are removed",
   "Confirm user data handling matches the x64 installer's behavior"])
f("[installer] ARM64-over-x64 upgrade path is defined",
  ["Install the x64 build on a WoA device (it runs under emulation)",
   "Install the ARM64 build over it",
   "Define and implement the behavior: migrate, or block with a clear message",
   "Document the chosen behavior in docs/BUILDING.md or UPDATER.md"])
f("[installer] Settings/data compatibility between x64 and ARM64 installs",
  ["Check where the app stores settings/models (same app data dir for both arches?)",
   "Verify an x64 install's settings and downloaded models are usable by the ARM64 install",
   "Document any incompatibility (e.g. cached native blobs) and how the app handles it"])
f("[installer] Signing covers the ARM64 binaries",
  ["Run scripts/sign.py (remote YubiKey flow) on the ARM64 vibe.exe and installer",
   "Verify with Get-AuthenticodeSignature that the signature is valid",
   "Confirm the release workflow's sign-windows step signs the ARM64 leg too"])
f("[installer] The installed app reports its arch correctly",
  ["Open the about/settings panel on an ARM64 install",
   "Confirm version and arch (aarch64) are shown correctly",
   "Confirm analytics os_info props report windows + aarch64"])
f("[installer][woa-device] First-launch experience on WoA",
  ["Launch the freshly installed ARM64 app on a WoA device",
   "Confirm no crash dialogs or emulation warnings appear",
   "Walk the onboarding/permission prompts (mic access)",
   "Open the model manager and confirm the catalog loads"])
f("[installer] Deep-link registration works from the ARM64 install",
  ["After install, open a vibe:// link in a browser on the WoA device",
   "Confirm the app opens and handles the link",
   "Confirm the protocol registry entries point at the ARM64 install dir"])
f("[installer] x64 installer is untouched (regression)",
  ["Build the x64 installer from the same branch",
   "Confirm vc_redist.nsh, hooks and naming behave exactly as on main",
   "Install it on an x64 VM and confirm the app runs"])

# ---------------------------------------------------------------- updater
f("[updater] channel.py emits windows-aarch64 platform entries",
  ["Read scripts/channel.py and how the release workflow builds latest.json",
   "Add the windows-aarch64 (and windows-aarch64-nsis) entries for the ARM64 artifacts",
   "Run channel.py over a release containing the ARM64 installer and inspect the output JSON"])
f("[updater] Channel files carry the new keys after a release",
  ["Produce a release with the ARM64 leg",
   "Confirm website/public/updater/stable.json (and beta.json) gain windows-aarch64 entries with url + signature",
   "Confirm the files are generated by the workflow, not hand-edited"])
f("[updater][ci-arm] ARM64 app finds its update",
  ["Install an older ARM64 build on a windows-11-arm runner",
   "Point the updater endpoints at a channel file containing a newer ARM64 entry (or use the e2e simulate commands)",
   "Trigger a check and confirm update_found fires with the right from/to versions",
   "Confirm the offered URL is the arm64-setup.exe"])
f("[updater][woa-device] Full update e2e on a WoA device",
  ["Install ARM64 build N on a WoA device",
   "Publish ARM64 build N+1 to a channel the device reads",
   "Wait for the scheduled check (20 s after launch) and confirm the update dot appears",
   "Confirm the download happens in the background and the signature verifies",
   "Click install and confirm the app restarts on N+1",
   "Confirm the 'Vibe was updated to N+1' toast and update_applied telemetry (via marker)",
   "Record all telemetry events seen in claude-progress.txt"])
f("[updater] x64 apps are never offered the ARM64 build (and vice versa)",
  ["With both entries in the channel file, run an x64 app and confirm it resolves windows-x86_64 only",
   "Run an ARM64 app and confirm it resolves windows-aarch64(-nsis) only",
   "Confirm the plugin's key order (windows-aarch64-nsis, then windows-aarch64) is what the channel file provides"])
f("[updater] Signature verification passes for ARM64 artifacts",
  ["Take the .sig produced for the ARM64 nsis bundle",
   "Verify it against the minisign pubkey in tauri.conf.json",
   "Confirm the app accepts the downloaded ARM64 installer (ties into the e2e above)"])
f("[updater] Telemetry for ARM64 updates matches x64 props",
  ["Walk an update on ARM64 (simulate or real)",
   "Confirm update_found, update_downloaded, update_prompt_shown, update_install_clicked, update_applied carry the documented props",
   "Confirm update_check_failed/update_download_failed rate limits behave the same"])
f("[updater] Update settings behave identically on ARM64",
  ["Toggle 'Download updates automatically' off and confirm nothing downloads until clicked",
   "Toggle the beta channel and confirm beta.json's windows-aarch64 entry is used",
   "Confirm the 2-day reminder banner and 5-day snooze work on ARM64"])
f("[updater] e2e simulate commands work in an ARM64 e2e build",
  ["Build the e2e config for aarch64-pc-windows-msvc",
   "Run the update_simulate_state / update_simulate_relaunch commands from docs/UPDATER.md",
   "Confirm the webview shows the simulated states"])
f("[updater] docs/UPDATER.md documents the new platform keys",
  ["Add windows-aarch64 / windows-aarch64-nsis to the channel-file documentation",
   "Note that the plugin resolves the key itself (verified: updater_arch() = aarch64), so tauri.conf.json endpoints need no change"])
f("[updater] Release workflow merges ARM64 latest.json into the channels",
  ["Read the release workflow's channel-update step",
   "Confirm the ARM64 leg's latest.json is merged (channel.py) into stable/beta channel files",
   "Confirm a missing ARM64 artifact fails the release loudly instead of publishing a partial channel"])
f("[updater] Version comparator and downgrade protection behave the same on ARM64",
  ["Check allow_downgrades handling with an ARM64 app and a lower-version channel entry",
   "Confirm the behavior matches x64"])
f("[updater] Regression: x64 Windows update flow unchanged",
  ["Diff the x64 entries of the channel files against the previous release (only version/notes may change)",
   "Run an x64 app against the new channel file and confirm it updates exactly as before"])
f("[updater] desktop/src-tauri/src/updater/ changes respect the single-owner rule",
  ["Read docs/UPDATER.md's ownership note before touching desktop/src-tauri/src/updater/",
   "Prefer channel/config-side changes over app-side changes; if app-side changes are needed, keep them minimal and documented"])

# ---------------------------------------------------------------- app-runtime
f("[app-runtime][woa-device] App runs natively (not under emulation) on WoA",
  ["Install the ARM64 build on a WoA device",
   "Launch it and open Task Manager / Process Explorer",
   "Confirm vibe.exe shows as ARM64 (not x64 emulated)",
   "Confirm cold-start time is in the normal budget"])
f("[app-runtime][woa-device] Microphone recording works on ARM64",
  ["Open the app and start a recording",
   "Speak for ~10 seconds and stop",
   "Play the recording back: non-silent, correct duration",
   "Check the log for cpal/WASAPI errors",
   "Repeat with a second audio device (e.g. USB mic) if available"])
f("[app-runtime][woa-device] System audio capture on ARM64",
  ["Try system-audio recording on the WoA device",
   "If WASAPI loopback works, confirm a known playing audio is captured",
   "If unsupported, confirm the app fails gracefully with a clear message (no panic)"])
f("[app-runtime][woa-device] Global dictation shortcut works on ARM64",
  ["Set/confirm the dictation shortcut in settings",
   "Press it while another app is focused",
   "Confirm recording starts and the indicator shows",
   "Press again to stop and confirm the transcript is produced"])
f("[app-runtime][woa-device] Tray icon and menu work on ARM64",
  ["Confirm the tray icon appears",
   "Open the menu, trigger each entry (show, settings, quit)",
   "Confirm quit exits cleanly"])
f("[app-runtime] Single-instance behavior on ARM64",
  ["Launch the app, then launch it again",
   "Confirm the second launch focuses the first window instead of starting a second instance"])
f("[app-runtime] Autostart works on ARM64",
  ["Enable autostart in settings",
   "Reboot (or log off/on) the WoA device",
   "Confirm the app starts with the login"])
f("[app-runtime] Window state persists across restarts on ARM64",
  ["Move/resize the window, quit, relaunch",
   "Confirm position and size are restored (window-state plugin)"])
f("[app-runtime][woa-device] Crash recovery keeps recordings on ARM64",
  ["Start a recording on the WoA device",
   "Kill the app process mid-recording",
   "Relaunch and confirm the recording survives with the live-recording-indicator flow (the 3.4.0 feature)",
   "Confirm the recovered recording transcribes"])
f("[app-runtime] Meeting detection runs without panics on ARM64",
  ["Exercise the meeting-detect paths on an ARM64 build (unit tests + a real meeting app if available)",
   "Confirm no arch-specific crash (the crate is pure Rust — verify)"])
f("[app-runtime] Handoff feature on ARM64",
  ["Try the handoff flow on an ARM64 build",
   "Confirm it works, or is cleanly disabled with an explanatory message"])
f("[app-runtime] Diagnostics bundle is correct on ARM64",
  ["Trigger a diagnostics bundle from the app",
   "Confirm it collects logs and system info including the correct arch (os_info)",
   "Confirm the bundle opens/exports"])
f("[app-runtime] Logging works on ARM64",
  ["Set RUST_LOG=trace, reproduce an issue, find the log file in the usual location",
   "Confirm entries are complete and the arch is identifiable"])
f("[app-runtime] Analytics props are correct on ARM64",
  ["Trigger any analytics event on an ARM64 install",
   "Confirm the os/arch props say windows/aarch64 and the install id is stable"])
f("[app-runtime] Notifications work on ARM64",
  ["Trigger a notification (e.g. transcript ready)",
   "Confirm it appears and clicking it focuses the app"])
f("[app-runtime] Keep-awake works during recording on ARM64",
  ["Start a long recording on the WoA device",
   "Confirm the device does not sleep while recording (keepawake crate)"])
f("[app-runtime][woa-device] Model manager end-to-end on ARM64",
  ["Open the model manager on the WoA device",
   "Browse the catalog (all engine types listed)",
   "Download a model and watch progress",
   "Confirm sha256 verification passes",
   "Load the model and run a transcription",
   "Delete the model and confirm cleanup",
   "Re-download to confirm resumable downloads still work (3.4.0 feature)"])
f("[app-runtime] Transcript view renders long transcripts on ARM64",
  ["Transcribe a long file on the ARM64 build",
   "Scroll the transcript view, click timestamps to seek",
   "Confirm no webview jank or rendering artifacts"])
f("[app-runtime][ci-arm] ffmpeg sidecar runs natively on ARM64",
  ["On a windows-11-arm runner, run the bundled ffmpeg-aarch64-pc-windows-msvc.exe -version",
   "Normalize server/fixtures/single.wav with it (the same command docs/BUILDING.md documents)",
   "Confirm the output wav is correct",
   "Transcribe a short.mp4 / two-tracks.mp4 fixture through the app flow that uses ffmpeg"])
f("[app-runtime] ytdlp command is safe on ARM64",
  ["Read desktop/src-tauri/src/cmd/ytdlp.rs (it mentions arm64 already)",
   "Confirm the ARM64 path works or fails gracefully with a clear error"])
f("[app-runtime] Sleep/resume does not corrupt recorder state on ARM64",
  ["Start recording, sleep the WoA device, resume",
   "Confirm the recorder recovers or fails gracefully (no lost-state panic)"])
f("[app-runtime] Clipboard paste of transcripts works on ARM64",
  ["Copy a transcript from the app",
   "Paste into another app on the WoA device",
   "Confirm the text arrives intact"])
f("[app-runtime] is_avx2_enabled and ggml CPU-variant selection are correct on ARM64",
  ["Read cmd/app.rs is_avx2_enabled (returns true on non-x86 today)",
   "Trace how the server uses it to pick a ggml CPU-variant lib",
   "Confirm on ARM64 a valid ARM64 lib is picked (no attempt to load an x86 variant lib)",
   "Adjust the detection/selection if needed and document it"])
f("[app-runtime] Every cfg(target_arch) site in the desktop app is audited for ARM64",
  ["Grep desktop/src-tauri/src for target_arch cfgs",
   "List each site in claude-progress.txt with its ARM64 decision",
   "Fix any that assume x86"])

# ---------------------------------------------------------------- ci
f("[ci] release.yml gains a windows-11-arm leg",
  ["Add `{ platform: windows-11-arm, args: '--target aarch64-pc-windows-msvc', target_triple: aarch64-pc-windows-msvc }` to the matrix",
   "Verify the runner label against actions/runner-images at implementation time (GA label)",
   "Run the workflow manually and confirm the leg builds"])
f("[ci] The ARM64 leg fetches sidecars and builds with tauri-action",
  ["Confirm the leg runs `chore setup aarch64-pc-windows-msvc`",
   "Confirm tauri-action receives the --target arg",
   "Confirm pnpm/uv/chore setup steps work on the ARM64 runner"])
f("[ci] Release uploads ARM64 artifacts with clear names",
  ["Confirm the prerelease gets vibe_<version>_arm64-setup.exe plus updater artifacts",
   "Confirm names cannot collide with the x64 artifacts"])
f("[ci] Signing step covers the ARM64 leg",
  ["Run the release workflow with sign-windows=true",
   "Confirm the ARM64 installer and vibe.exe are signed",
   "Confirm signatures verify"])
f("[ci] server-libs.yml and server-release.yml ARM64 legs are wired in",
  ["Cross-check the workflows against the server-libs/server features above",
   "Confirm the libs release tag carries ggml-libs-windows-aarch64-msvc.tar.gz before the app release needs it"])
f("[ci] server-test.yml runs the suite on windows-11-arm",
  ["Add/confirm the leg",
   "Confirm results are reported like other platforms"])
f("[ci] Existing workflow legs are unchanged",
  ["Diff .github/workflows against main: only additive changes for ARM64",
   "Re-run lint_rust.yml and test-release.yml and confirm they pass"])
f("[ci] A failing ARM64 leg fails the release visibly",
  ["Check fail-fast/reporting settings",
   "Confirm a broken ARM64 build cannot publish a release that looks complete"])
f("[ci] Rust cache works with the additional target",
  ["Confirm swatinem/rust-cache covers the ARM64 target dir",
   "Confirm cache keys do not collide between x64 and ARM64 legs"])
f("[ci] The channel-update step includes windows-aarch64",
  ["Run a full release dry-run",
   "Inspect the generated channel files for the new keys (ties into the updater features)"])

# ---------------------------------------------------------------- website
f("[website] Download page offers Windows ARM64 next to Windows x64",
  ["Find the download page implementation (website/src/lib/download-intent.ts, latestRelease.ts)",
   "Add a Windows ARM64 option that resolves to the arm64-setup.exe URL",
   "Confirm the x64 option is unchanged and remains the default"])
f("[website] latest_release.json includes the ARM64 asset",
  ["Check website/src/lib/latest_release.json and how it is generated",
   "Confirm the ARM64 installer URL appears after a release",
   "Confirm scripts/website_links.py validates the new links"])
f("[website] WoA users are led to the ARM64 build",
  ["Decide: automatic arch detection or a clear manual choice (document the decision)",
   "Implement it",
   "Confirm non-WoA visitors still get the x64 default"])
f("[website] Changelog entry for the first ARM64 release",
  ["Write i18n/changelog/<version>.md mentioning native Windows on ARM64 support",
   "Run chore check-i18n to confirm translation coverage"])
f("[website] Published channel files include windows-aarch64",
  ["After a release, fetch https://thewh1teagle.github.io/vibe/updater/stable.json",
   "Confirm the windows-aarch64 entry is live",
   "Confirm beta.json likewise when a beta is cut"])
f("[website] Download page copy states the requirement",
  ["Mention Windows 11 + ARM64 (Snapdragon X etc.) near the ARM64 option",
   "Keep the wording consistent with the rest of the page"])
f("[website] Model catalog pages are unchanged",
  ["Diff the catalog against main — engines and models are untouched by this port",
   "Confirm catalog model files download fine on an ARM64 app (ties into engines)"])

# ---------------------------------------------------------------- docs
f("[docs] docs/BUILDING.md covers Windows ARM64",
  ["Prerequisites, native vs cross build, chore setup for the triple, known ggml gaps",
   "Cross-link plans/windows-arm-support/app_spec.txt"])
f("[docs] docs/UPDATER.md covers the new platform keys",
  ["Document windows-aarch64 / windows-aarch64-nsis and that no endpoint change was needed"])
f("[docs] docs/ARCHITECTURE.md lists the windows-arm64 sidecar assets",
  ["Update the sidecar/asset documentation",
   "Keep the existing platform entries unchanged"])
f("[docs] README.md mentions Windows on ARM64 support",
  ["Add it to the platform/support list once the first release ships"])
f("[docs] claude-progress.txt is updated every session",
  ["Each session appends: what was implemented, evidence for every passes:true flip, next steps",
   "Never rewrite history — append only"])
f("[docs] server/docs mention the ARM64 target",
  ["server/docs/BUILDING.md: building vibe-server + ggml libs for Windows ARM64",
   "server/docs/ARCHITECTURE.md: backend notes for ARM64 (NEON/clang-cl findings)"])

# ---------------------------------------------------------------- capstone
f("[capstone][woa-device] First native ARM64 release, end to end",
  ["Cut a release with the ARM64 leg on CI (release workflow)",
   "Confirm the prerelease contains the signed arm64-setup.exe and the channel files carry windows-aarch64",
   "On a WoA device, download and install the ARM64 build",
   "Confirm the app runs natively (Task Manager)",
   "Record audio with the microphone",
   "Transcribe with a whisper model and with a cohere_v2 model",
   "Confirm word timestamps render",
   "Publish the next version and run the full update flow on the device",
   "Confirm the updated app still transcribes",
   "Write the summary in claude-progress.txt and mark the release notes complete"])
f("[capstone][ci-arm] ARM64 prerelease pipeline validates itself",
  ["Dispatch the release workflow for a test version",
   "Confirm all legs (existing + ARM64) pass",
   "Validate the generated channel JSON parses and every entry's signature verifies against the pubkey",
   "Confirm the website download data picks up the ARM64 asset"])

# ---------------------------------------------------------------- regression
f("[regression][ci-arm] x64 Windows installer still builds and installs",
  ["Run the windows-latest leg of the release workflow",
   "Install the x64 installer on an x64 VM",
   "Confirm the app launches and transcribes"])
f("[regression] x64 Windows update flow is unchanged",
  ["Covered by the updater regression feature — keep both in sync",
   "Confirm channel keys and artifact names for x64 are byte-identical to main's scheme"])
f("[regression] macOS legs (arm64 + x86_64) are unchanged",
  ["Re-run the macOS release legs",
   "Confirm artifacts and updater entries match the previous release's scheme"])
f("[regression] Linux legs (x86_64 + aarch64) are unchanged",
  ["Re-run the Linux release legs",
   "Confirm deb/rpm artifacts and channel entries are unchanged"])
f("[regression] chore setup behaves identically for all previously supported triples",
  ["Run `chore setup <triple>` for each existing triple",
   "Confirm the same assets are fetched as on main"])
f("[regression] Server release assets for existing platforms are unchanged",
  ["Compare asset names/sizes of a new server release against the previous one (excluding the new arm64 assets)"])
f("[regression] ggml libs for existing platforms are unchanged",
  ["Same pins, same patches, same archive contents for non-ARM64 platforms",
   "Confirm fetch-libs on an x64 host extracts the same files as before"])
f("[regression] Engine outputs on existing platforms are unchanged",
  ["Run the existing fixture transcription tests on x64 Windows/macOS/Linux",
   "Confirm transcripts match the previous release (the port must not alter engine behavior)"])
f("[regression] Channel files: existing platform entries untouched",
  ["Diff stable.json against the previous release: only version/notes/pub_date and the new windows-aarch64 keys may differ"])
f("[regression] No behavioral changes outside the port's scope",
  ["Review the full diff of the branch before each release",
   "Confirm every change maps to a feature in feature_list.json"])

# ---------------------------------------------------------------- style
f("[style][woa-device] Installer wizard renders correctly on ARM64",
  ["Step through the installer on a WoA device",
   "Screenshot every page",
   "Confirm branding, fonts and layout match the x64 installer"], category="style")
f("[style][woa-device] App UI renders correctly at 100% and 150% scaling",
  ["Set Windows scaling to 100%, screenshot the main window, settings and transcript view",
   "Repeat at 150%",
   "Confirm no clipped text or blurry assets"], category="style")
f("[style] About/settings panel shows version and arch",
  ["Open the about panel on an ARM64 install",
   "Confirm version string and arch display are correct and formatted like other platforms"], category="style")
f("[style][woa-device] Tray icon and recording indicator render sharply",
  ["Screenshot the tray icon and the recording indicator on a WoA device",
   "Confirm they match the x64 rendering"], category="style")
f("[style] Download page ARM64 option matches the design system",
  ["Compare the new ARM64 download option against existing options (spacing, icons, buttons)",
   "Confirm light/dark mode both look right"], category="style")
f("[style][woa-device] Onboarding and error dialogs render correctly",
  ["Walk the first-run onboarding on a WoA device",
   "Trigger an engine error and an update error dialog",
   "Screenshot both and compare with x64"], category="style")
f("[style][ci-arm] E2E screenshots from windows-11-arm match the x64 baseline",
  ["Run the e2e screenshot flow on a windows-11-arm runner (docs/E2E.md)",
   "Compare against the x64 baseline screenshots (manual or diff)",
   "Investigate any rendering difference"], category="style")

# ---------------------------------------------------------------- additional engine robustness
for name, crate, task, check in ENGINES:
    f(f"[engines][ci-arm] {name}: memory stays bounded during transcription on ARM64",
      [f"Transcribe a long fixture (50 s+) with the {name} engine on the ARM64 server",
       "Sample the server process memory before, during and after",
       "Confirm memory returns near baseline after the request (no leak)",
       "Compare peak memory with the x64 server for the same request",
       "Record numbers in claude-progress.txt"])
    f(f"[engines][ci-arm] {name}: cancelling a transcription mid-run works on ARM64",
      ["Start a long transcription on the ARM64 server",
       "Cancel it mid-run (the same cancel path the app uses)",
       "Confirm the server stays healthy and answers the next request",
       "Confirm no partial result is published as final"])

# ---------------------------------------------------------------- additional runtime/installer/updater/ci depth
f("[app-runtime][woa-device] Audio device hot-plug during recording on ARM64",
  ["Start a recording with the built-in mic",
   "Unplug/switch the audio device mid-recording",
   "Confirm the app handles it gracefully (keeps recording on the new device or stops cleanly with a message)",
   "Plug the device back and record again",
   "Confirm no panic and no corrupted audio file",
   "Check the log for the device-change handling",
   "Repeat with a Bluetooth device if available",
   "Confirm the selected device persists in settings",
   "Record behavior + device types in claude-progress.txt",
   "File any bug found as a new finding, not a silent skip"])
f("[app-runtime] Sample-rate conversion chain works on ARM64",
  ["Record at the device's native sample rate on a WoA device",
   "Confirm the app converts to the 16 kHz mono wav the engines expect (ffmpeg sidecar path)",
   "Transcribe the result and confirm quality matches an x64 recording of the same sentence",
   "Check the wav on disk (sample rate, channels) with ffprobe"])
f("[app-runtime] CLI commands work on ARM64",
  ["Read desktop/src-tauri/src/cli.rs for the CLI surface",
   "Run each CLI command on an ARM64 build",
   "Confirm output matches the x64 behavior"])
f("[app-runtime] i18n: all UI languages render on ARM64",
  ["Run chore check-i18n (coverage unchanged)",
   "Switch the app through each available language on an ARM64 build",
   "Screenshot one non-Latin script (e.g. ja/zh) to confirm font fallback works in the ARM64 webview"])
f("[app-runtime][woa-device] Soak: a day of realistic use on ARM64",
  ["Install the ARM64 build on a WoA device",
   "Run 20 record/transcribe sessions spread over hours (mix of engines and file imports)",
   "Keep the app running between sessions (tray)",
   "Monitor memory growth across sessions",
   "Put the device to sleep and resume twice during the day",
   "Confirm no crash, no leak trend, no lost recordings",
   "Confirm the log has no repeating errors",
   "Run a transcription at the end of the day and compare with the morning result",
   "Record session count, memory trend and issues in claude-progress.txt",
   "File any bug found before marking this passing"])
f("[app-runtime] Update path from emulated x64 to native ARM64 is defined",
  ["On a WoA device running the x64 build under emulation, check what the updater offers",
   "Decide: stay on x64, or offer the native ARM64 build (document the decision and why)",
   "Implement the decision (channel keys or app-side logic)",
   "Test the chosen path on the device",
   "Confirm settings/models survive the switch",
   "Record the decision in docs/UPDATER.md",
   "Confirm x64-only machines are unaffected",
   "Confirm the telemetry distinguishes the two paths",
   "Confirm a rollback (ARM64 back to x64) is not offered accidentally",
   "Record evidence in claude-progress.txt"])
f("[installer][woa-device] Install matrix: user/machine scope and non-ASCII paths",
  ["Install per-user on a WoA device with a non-ASCII username",
   "Confirm the app runs from that path (sidecar loading, logging)",
   "Uninstall and confirm cleanup",
   "Install per-machine (admin) if the x64 installer offers the choice",
   "Confirm both scopes behave like x64",
   "Install to a custom directory with spaces",
   "Launch and transcribe from the custom dir",
   "Uninstall and verify no leftovers",
   "Record each combination's result in claude-progress.txt",
   "File any path-handling bug found"])
f("[installer][woa-device] Clean VM cycle: install, use, uninstall, reinstall",
  ["Start from a clean Windows 11 ARM64 VM (no dev tools, no WebView2)",
   "Install the ARM64 build and complete first launch",
   "Record and transcribe one session",
   "Uninstall and confirm the system returns to clean",
   "Reinstall and confirm first-launch works again",
   "Confirm WebView2/redist handling on the second install",
   "Confirm settings from the first install were or were not kept, per the documented behavior",
   "Screenshot key steps",
   "Record VM build number in claude-progress.txt",
   "File any issue found before marking passing"])
f("[updater][woa-device] Update while a recording is in progress",
  ["Start a recording on the WoA device",
   "Trigger an available update install mid-recording",
   "Confirm the app defers or warns instead of killing the recording",
   "Confirm the recording survives and transcribes after the update",
   "Confirm the update completes on the next launch",
   "Check telemetry for what actually happened",
   "Compare with the x64 behavior (must match)",
   "Record the outcome in claude-progress.txt",
   "File a bug if the recording is lost",
   "Only mark passing with the recording intact"])
f("[updater] Missing ARM64 entry in a channel file is handled cleanly",
  ["Point an ARM64 app at a channel file without windows-aarch64 keys",
   "Confirm the app reports 'no update' rather than an error",
   "Confirm update_check_failed does not fire spuriously",
   "Confirm the x64 app against the same file behaves as before"])
f("[sidecars][ci-arm] Full chore setup from a clean checkout on windows-11-arm",
  ["Start a clean windows-11-arm runner with only the repo checked out",
   "Install chore, pnpm, uv, Rust per docs/BUILDING.md",
   "Run `chore setup aarch64-pc-windows-msvc`",
   "Run `chore fetch-libs` in server/",
   "Run `cd desktop && pnpm install`",
   "Run `pnpm exec tauri build --target aarch64-pc-windows-msvc --bundles nsis --no-bundle` first, then with bundle",
   "Confirm every step's output is free of wrong-arch warnings",
   "Time the whole flow and record it",
   "Write any missing prerequisite into docs/BUILDING.md",
   "Record the full command list in claude-progress.txt"])
f("[ci] Full release dry-run with all legs including ARM64",
  ["Dispatch the release workflow for a test version",
   "Watch every matrix leg (macOS x2, Linux x2, Windows x64, Windows ARM64)",
   "Confirm all artifacts upload with correct names",
   "Inspect the generated latest.json for all platforms including windows-aarch64",
   "Verify every signature in the channel files against the pubkey",
   "Confirm the website data files update",
   "Confirm the prerelease notes are complete",
   "Delete the test release afterwards",
   "Record the run link in claude-progress.txt",
   "File any leg failure as a blocking finding"])
f("[ci][ci-arm] E2E flow runs on windows-11-arm",
  ["Read docs/E2E.md and the e2e chore tasks",
   "Run chore e2e-build for aarch64-pc-windows-msvc on a windows-11-arm runner",
   "Run chore e2e-app and a basic chore e2e script against it",
   "Confirm webdriver drives the ARM64 webview",
   "Fix or document whatever blocks e2e on ARM64"])
f("[website][woa-device] Download flow on a WoA device",
  ["Open the project website on a WoA device",
   "Confirm the Windows ARM64 option is offered (auto-detected or clearly selectable)",
   "Download the installer through the UI",
   "Confirm the downloaded file is the arm64-setup.exe",
   "Run it and complete the install",
   "Confirm the x64 option still downloads the x64 file when chosen manually",
   "Screenshot the download section",
   "Record the flow in claude-progress.txt",
   "Check the page works with JS disabled (fallback links)",
   "File any UX issue found"])
f("[capstone][ci-arm] Nightly ARM64 engine matrix",
  ["Create a workflow (or extend server-test.yml) that builds the ARM64 server",
   "Run the fixture transcription for every engine on windows-11-arm",
   "Compare each result against the stored x64 reference outputs",
   "Fail on any text difference or timestamp drift beyond tolerance",
   "Upload the results as a report artifact",
   "Run it on a schedule or before each release",
   "Record the first green run in claude-progress.txt",
   "Keep the reference outputs versioned in the repo",
   "Document how to update the references deliberately",
   "Confirm the matrix covers cohere long-form and diarization fixtures too"])

# ---------------------------------------------------------------- validate + write
out = pathlib.Path(__file__).parent / "feature_list.json"
out.write_text(json.dumps(FEATURES, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

total = len(FEATURES)
functional = sum(1 for x in FEATURES if x["category"] == "functional")
style = sum(1 for x in FEATURES if x["category"] == "style")
comprehensive = sum(1 for x in FEATURES if len(x["steps"]) >= 10)
print(f"wrote {out}")
print(f"total={total} functional={functional} style={style} comprehensive(10+ steps)={comprehensive}")
assert total >= 200, "skill requires >= 200 features"
assert style >= 1 and functional >= 1, "need both categories"
assert comprehensive >= 25, "skill requires >= 25 tests with 10+ steps"
assert all(x["passes"] is False for x in FEATURES), "all tests start with passes: false"
print("skill requirements OK")
