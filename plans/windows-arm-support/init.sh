#!/usr/bin/env bash
# Environment setup for the Windows-on-ARM64 port (plans/windows-arm-support).
# Idempotent: safe to run on every session start. Run from anywhere:
#   bash plans/windows-arm-support/init.sh
# Read app_spec.txt and claude-progress.txt in this folder first.

set -u
cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)
TRIPLE=aarch64-pc-windows-msvc

echo "== Windows-on-ARM64 port: environment setup =="
echo "repo: $ROOT"
echo

# 1. Rust target ------------------------------------------------------------
if command -v rustup >/dev/null 2>&1; then
  if rustup target list --installed | grep -q "$TRIPLE"; then
    echo "[ok] rust target $TRIPLE already installed"
  else
    echo "[..] installing rust target $TRIPLE"
    rustup target add "$TRIPLE" && echo "[ok] rust target installed" \
      || echo "[warn] rustup target add failed — install it manually"
  fi
else
  echo "[warn] rustup not found — install Rust from https://rustup.rs"
fi

# 2. MSVC ARM64 build tools (only meaningful on Windows) --------------------
# $OS is Windows_NT in every Windows shell; the uname grep is the fallback.
# (An unquoted `grep -qi mingw\|msys...` never matches: bash eats the backslashes
# and grep sees one literal string — fixed by quoting + -E.)
#
# Why this check exists: linking an aarch64-pc-windows-msvc app needs link.exe
# from the MSVC ARM64 build tools plus the Windows SDK ARM64 libs; without them
# `cargo build --target aarch64-pc-windows-msvc` dies with a cryptic linker
# error ("linker `link.exe` not found" / LNK1181 on the ARM64 libs). This check
# fails early with an actionable message instead.
# VIBE_VC_ROOT / VIBE_SDK_ROOT override the roots (used to test the failure
# message on a machine without the tools); VIBE_STRICT_TOOLS=1 exits nonzero
# when the tools are missing instead of only warning.
check_win_arm64_tools() {
  local vc_root="${VIBE_VC_ROOT:-}" sdk_root="${VIBE_SDK_ROOT:-}" found=""
  if [ -z "$vc_root" ]; then
    for d in "/c/Program Files (x86)/Microsoft Visual Studio"/*/BuildTools/VC/Tools/MSVC \
             "/c/Program Files/Microsoft Visual Studio"/*/Community/VC/Tools/MSVC \
             "/c/Program Files/Microsoft Visual Studio"/*/Enterprise/VC/Tools/MSVC; do
      [ -d "$d" ] && vc_root="$d" && break
    done
  fi
  if [ -z "$sdk_root" ]; then
    for d in "/c/Program Files (x86)/Windows Kits/10"; do
      [ -d "$d" ] && sdk_root="$d" && break
    done
  fi
  # link.exe that can target arm64 (Hostarm64/arm64 or Hostx64/arm64) …
  if [ -n "$vc_root" ]; then
    found=$(ls "$vc_root"/*/bin/Host*/arm64/link.exe 2>/dev/null | head -1)
  fi
  # … and the MSVC + Windows SDK ARM64 libraries.
  local vc_arm64="" sdk_arm64=""
  [ -n "$vc_root" ] && vc_arm64=$(ls -d "$vc_root"/*/lib/arm64 2>/dev/null | head -1)
  [ -n "$sdk_root" ] && sdk_arm64=$(ls -d "$sdk_root"/Lib/*/um/arm64 2>/dev/null | head -1)
  if [ -n "$found" ] && [ -n "$vc_arm64" ] && [ -n "$sdk_arm64" ]; then
    echo "[ok] MSVC ARM64 build tools found (linker: $found)"
    echo "     VC ARM64 libs: $vc_arm64"
    echo "     SDK ARM64 libs: $sdk_arm64"
    return 0
  fi
  echo "[fail] MSVC ARM64 build tools or Windows SDK ARM64 libs NOT found."
  echo "       Without them, linking aarch64-pc-windows-msvc fails with a cryptic"
  echo "       linker error (link.exe not found / LNK1181 on ARM64 libs)."
  echo "       Install via Visual Studio Installer: 'MSVC v143 - VS 2022 C++ ARM64"
  echo "       build tools' plus the Windows SDK (ARM64 libs), then re-run init.sh."
  echo "       (checked vc root: ${vc_root:-none}; sdk root: ${sdk_root:-none})"
  return 1
}

if [ "${OS:-}" = "Windows_NT" ] || uname -s | grep -qiE 'mingw|msys|cygwin|windows'; then
  if check_win_arm64_tools; then
    :
  elif [ "${VIBE_STRICT_TOOLS:-}" = "1" ]; then
    echo "[fail] strict mode: aborting setup."
    exit 1
  fi
else
  echo "[info] not Windows — native ARM64 Windows builds run on windows-11-arm CI runners"
fi

# 2b. clang for C/asm crates (ring requires clang on aarch64-pc-windows-msvc;
#     found in session 2: no clang.exe on a fresh WoA dev machine)
if command -v clang-cl >/dev/null 2>&1 || command -v clang >/dev/null 2>&1 \
  || ls "/c/Program Files/LLVM/bin/clang-cl.exe" >/dev/null 2>&1; then
  echo "[ok] clang/clang-cl found (on PATH or in the well-known LLVM install)"
else
  echo "[warn] no clang/clang-cl on PATH — the ring crypto dep needs clang to build for ARM64 Windows."
  echo "       Install LLVM (winget install -e --id LLVM.LLVM) or the VS 'C++ Clang tools' component."
fi

# 3. Sidecars ---------------------------------------------------------------
if command -v chore >/dev/null 2>&1; then
  echo "[..] chore found; trying sidecar fetch for $TRIPLE"
  echo "     (no-ops when the sidecars are already staged; without them it fetches"
  echo "      vibe-server-windows-arm64-with-ffmpeg.zip, which 404s until the server"
  echo "      release publishes that asset — see claude-progress.txt)"
  chore setup "$TRIPLE" 2>&1 | tail -3
else
  echo "[warn] chore not found — see docs/BUILDING.md for installation"
fi

# 4. Frontend deps ----------------------------------------------------------
# The repo pins pnpm via the packageManager field; a newer global pnpm tries to
# auto-switch to the pin and fails silently (session 2: exit 4, no output).
# Install the pinned version: npm i -g pnpm@<pin>
if command -v node >/dev/null 2>&1; then
  pin=$(node -p "require('./package.json').packageManager || ''" 2>/dev/null)
  echo "[info] repo packageManager pin: ${pin:-none}"
fi
if command -v pnpm >/dev/null 2>&1; then
  echo "[ok] pnpm $(pnpm --version 2>/dev/null) on PATH (must match the pin above)"
else
  echo "[warn] pnpm not found — install the repo pin: npm i -g pnpm@<pin>"
fi
if [ -d desktop ]; then
  if [ -d desktop/node_modules ]; then
    echo "[ok] desktop/node_modules present"
  else
    echo "[..] running pnpm install in desktop/"
    (cd desktop && pnpm install) && echo "[ok] frontend deps installed" \
      || echo "[warn] pnpm install failed"
  fi
fi

echo
echo "== port progress =="
# Name the next unimplemented feature area from the contract's feature list.
if [ -f plans/windows-arm-support/feature_list.json ] && command -v uv >/dev/null 2>&1; then
  uv run python -c "
import json
with open('plans/windows-arm-support/feature_list.json', encoding='utf-8') as f:
    features = json.load(f)
done = sum(1 for f in features if f.get('passes'))
nxt = next((f['description'] for f in features if not f.get('passes')), None)
print(f'[info] port progress: {done}/{len(features)} features passing')
print(f'[info] next up: {nxt}' if nxt else '[info] all features passing')
" 2>/dev/null || echo "[warn] could not read feature_list.json progress"
fi

echo
echo "== next steps =="
echo "1. Read plans/windows-arm-support/app_spec.txt and claude-progress.txt"
echo "2. Pick the highest-priority \"passes\": false entry in feature_list.json"
echo "3. Implement, verify, flip passes, note evidence in claude-progress.txt, commit"
echo "   (continue with the longrunning-code skill)"
