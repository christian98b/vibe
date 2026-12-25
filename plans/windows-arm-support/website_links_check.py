#!/usr/bin/env python3
"""Verify scripts/website_links.py changes for the Windows ARM64 download option.

1. Real v3.4.0 release assets -> mapped output must be IDENTICAL to the pre-change
   behavior (the removed "arm64-setup" blacklist pattern matched nothing).
2. Mock asset list with vibe_3.4.0_arm64-setup.exe -> must be kept and mapped to
   platform Windows / arch windows-aarch64.
Run from the repo root: uv run plans/windows-arm-support/website_links_check.py
"""
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import website_links  # noqa: E402


def old_filter_valid_assets(assets):
    old_blacklist = ["opencl", "nvidia", "older", ".rpm", "portable", "cuda", "ubuntu", "setup_", "arm64-setup"]
    return [
        asset
        for asset in assets
        if not website_links.VALID_EXTENSION_RE.search(asset.get("name", ""))
        and not any(pattern in asset.get("name", "") for pattern in old_blacklist)
    ]


def old_get_asset_info(name):
    platform_map = {
        ".deb": {"platform": "Linux", "arch": "darwin-aarch64" if "aarch64" in name else "linux-x86_64"},
        ".exe": {"platform": "Windows", "arch": "windows-x86_64" if "x64-setup" in name else "unknown"},
        ".dmg": {"platform": "MacOS", "arch": "darwin-aarch64" if "aarch64" in name else "darwin-x86_64"},
    }
    extension = next((ext for ext in platform_map if ext in name), "unknown")
    return platform_map.get(extension, {})


def old_map_assets(assets):
    out = []
    for asset in assets:
        info = old_get_asset_info(asset.get("name", ""))
        out.append({"url": asset.get("browser_download_url"), "name": asset.get("name"), **info})
    return out


def main():
    with urllib.request.urlopen("https://api.github.com/repos/thewh1teagle/vibe/releases/latest", timeout=60) as r:
        release = json.load(r)
    assets = release["assets"]
    print(f"real release {release['tag_name']}: {len(assets)} assets")

    old = old_map_assets(old_filter_valid_assets(assets))
    new = website_links.map_assets(website_links.filter_valid_assets(assets))
    assert old == new, f"REGRESSION on real assets:\nold={json.dumps(old, indent=1)}\nnew={json.dumps(new, indent=1)}"
    print("OK real assets: new pipeline output identical to old pipeline")

    mock = assets + [
        {
            "name": f"vibe_{release['tag_name'].lstrip('v')}_arm64-setup.exe",
            "browser_download_url": f"https://github.com/thewh1teagle/vibe/releases/download/{release['tag_name']}/vibe_{release['tag_name'].lstrip('v')}_arm64-setup.exe",
        },
        {
            "name": f"vibe_{release['tag_name'].lstrip('v')}_arm64-setup.exe.sig",
            "browser_download_url": "https://example.com/sig",
        },
    ]
    mapped = website_links.map_assets(website_links.filter_valid_assets(mock))
    arm = [a for a in mapped if "arm64-setup" in a["name"]]
    assert len(arm) == 1, f"expected exactly 1 arm64-setup asset, got {arm}"
    assert arm[0]["platform"] == "Windows", arm[0]
    assert arm[0]["arch"] == "windows-aarch64", arm[0]
    assert arm[0]["url"].endswith("_arm64-setup.exe"), arm[0]
    # the .sig must still be filtered out
    assert not any(a["name"].endswith(".sig") for a in mapped), "sig leaked through"
    # existing assets still mapped the same as before within the mock run
    old_mock = old_map_assets(old_filter_valid_assets(mock))
    assert [a for a in mapped if "arm64-setup" not in a["name"]] == old_mock, "existing asset mapping changed"
    print("OK mock arm64-setup.exe: kept, platform=Windows arch=windows-aarch64, .sig still filtered")
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
