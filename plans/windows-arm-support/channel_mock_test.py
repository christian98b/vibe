#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "httpx==0.28.1",
# ]
# ///
"""Local mock verification for the windows-aarch64 updater channel keys.

scripts/channel.py copies a release's latest.json into website/public/updater/
<channel>.json verbatim; the platform keys themselves are produced by
tauri-action in release.yml (an ARM64 matrix leg is CI work, out of scope for a
local run). This script verifies, with mock artifacts, that:

1. channel.py carries windows-aarch64 / windows-aarch64-nsis entries through to
   the channel files unchanged (url + signature), next to the existing keys.
2. The updater plugin's key resolution order (tauri-plugin-updater 2.10.0
   updater.rs: search `{os}-{arch}-{installer}` then `{os}-{arch}`) picks
   windows-aarch64-nsis for an ARM64 app and windows-x86_64-nsis for an x64 app
   from the same produced channel file — each arch gets only its own build.
3. A manifest without ARM64 keys passes through unchanged (the missing-entry
   case resolves to no target for an ARM64 app, i.e. "no update", not an error
   in channel.py).

Run: uv run plans/windows-arm-support/channel_mock_test.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CHANNEL_PY = ROOT / "scripts/channel.py"
REAL_MANIFEST = ROOT / "plans/ggml-spike/latest-v3.4.0.json"


def load_channel_module():
    spec = importlib.util.spec_from_file_location("channel", CHANNEL_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plugin_resolve(manifest: dict, os_name: str, arch: str, installer: str | None) -> str | None:
    """Mirror tauri-plugin-updater 2.10.0 updater.rs:578-597 key search order."""
    targets = []
    if installer:
        targets.append(f"{os_name}-{arch}-{installer}")
    targets.append(f"{os_name}-{arch}")
    platforms = manifest.get("platforms", {})
    for target in targets:
        if target in platforms:
            return target
    return None


def main() -> int:
    base = json.loads(REAL_MANIFEST.read_text(encoding="utf-8"))
    assert "windows-x86_64" in base["platforms"], "real manifest lacks windows-x86_64"

    # Mock what tauri-action produces once an ARM64 leg builds the NSIS installer:
    # both the bundle-suffixed and the generic key, like windows-x86_64 has.
    mock = json.loads(json.dumps(base))
    mock["version"] = "99.0.0"
    arm_url = "https://github.com/thewh1teagle/vibe/releases/download/v99.0.0/vibe_99.0.0_arm64-setup.exe"
    arm_sig = "dW50cnVzdGVkIGNvbW1lbnQ6IG1vY2stYXJtNjQtc2ln"
    mock["platforms"]["windows-aarch64-nsis"] = {"url": arm_url, "signature": arm_sig}
    mock["platforms"]["windows-aarch64"] = {"url": arm_url, "signature": arm_sig}

    channel = load_channel_module()
    failures = []

    with tempfile.TemporaryDirectory() as tmp:
        channel.CHANNELS_DIR = Path(tmp)
        channel.fetch_manifest = lambda version: mock  # network mocked
        sys.argv = ["channel.py", "99.0.0", "--channel", "stable"]
        channel.main()

        stable = json.loads((Path(tmp) / "stable.json").read_text(encoding="utf-8"))
        beta = json.loads((Path(tmp) / "beta.json").read_text(encoding="utf-8"))

        # 1. ARM64 keys carried through, url + signature intact, both channels.
        for name, doc in (("stable", stable), ("beta", beta)):
            for key in ("windows-aarch64-nsis", "windows-aarch64"):
                entry = doc["platforms"].get(key)
                if not entry or entry["url"] != arm_url or entry["signature"] != arm_sig:
                    failures.append(f"{name}.json: {key} missing or altered: {entry}")
        # Existing keys untouched.
        for key, entry in base["platforms"].items():
            if stable["platforms"].get(key) != entry:
                failures.append(f"stable.json: existing key {key} changed")
        if stable["version"] != "99.0.0":
            failures.append(f"stable.json version: {stable['version']}")

        # 2. Plugin key resolution on the produced file: each arch gets its own build.
        arm_pick = plugin_resolve(stable, "windows", "aarch64", "nsis")
        x64_pick = plugin_resolve(stable, "windows", "x86_64", "nsis")
        if arm_pick != "windows-aarch64-nsis":
            failures.append(f"ARM64 app resolves {arm_pick}, expected windows-aarch64-nsis")
        if x64_pick != "windows-x86_64-nsis":
            failures.append(f"x64 app resolves {x64_pick}, expected windows-x86_64-nsis")
        if stable["platforms"][arm_pick]["url"] == stable["platforms"][x64_pick]["url"]:
            failures.append("ARM64 and x64 resolved the same url")
        # Generic-key fallback (no bundle suffix in the manifest).
        generic_only = json.loads(json.dumps(stable))
        del generic_only["platforms"]["windows-aarch64-nsis"]
        if plugin_resolve(generic_only, "windows", "aarch64", "nsis") != "windows-aarch64":
            failures.append("generic windows-aarch64 fallback did not resolve")

        # 3. Missing-entry manifest passes through unchanged; ARM64 finds no target.
        no_arm = json.loads(json.dumps(base))
        no_arm["version"] = "99.0.1"
        channel.fetch_manifest = lambda version: no_arm
        sys.argv = ["channel.py", "99.0.1", "--channel", "stable"]
        channel.main()
        stable2 = json.loads((Path(tmp) / "stable.json").read_text(encoding="utf-8"))
        if "windows-aarch64" in stable2["platforms"] or "windows-aarch64-nsis" in stable2["platforms"]:
            failures.append("channel.py invented ARM64 keys for a manifest without them")
        if plugin_resolve(stable2, "windows", "aarch64", "nsis") is not None:
            failures.append("ARM64 app resolved a target in a manifest without ARM64 keys")
        if plugin_resolve(stable2, "windows", "x86_64", "nsis") != "windows-x86_64-nsis":
            failures.append("x64 app lost its target in the no-ARM64 manifest")

    if failures:
        print("FAIL:")
        for f in failures:
            print(" -", f)
        return 1
    print("OK: channel.py carries windows-aarch64(-nsis) through unchanged;")
    print("OK: plugin order resolves windows-aarch64-nsis for ARM64, windows-x86_64-nsis for x64;")
    print("OK: generic windows-aarch64 fallback resolves; missing-entry manifest passes through clean.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
