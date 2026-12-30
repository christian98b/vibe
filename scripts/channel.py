#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "httpx==0.28.1",
# ]
# ///

"""Point an update channel at a release. See docs/UPDATER.md.

    uv run scripts/channel.py 3.3.0 --channel beta
    uv run scripts/channel.py 3.3.0 --channel stable

Writes website/public/updater/<channel>.json from the release's own latest.json. Commit it to
main and the website deploy publishes it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import httpx

from app_version import SEMVER

CHANNELS_DIR = Path(__file__).resolve().parent.parent / "website/public/updater"
MANIFEST_URL = "https://github.com/christian98b/vibe/releases/download/v{version}/latest.json"


# A channel version is app_version.py's SEMVER core plus an optional prerelease
# suffix, so a beta release (3.5.1-beta) can be pointed at a channel too.
VERSION = re.compile(rf"({SEMVER.pattern})(?:-([0-9A-Za-z.-]+))?")


def version_key(version: str) -> tuple:
    """Sort key for a channel version.

    The core must be X.Y.Z — the same SEMVER rule app_version.py enforces — so
    "3.3" and "abc" are rejected with a clean error instead of comparing wrong
    or dying with a traceback. An optional -suffix marks a prerelease: per
    SemVer precedence it sorts before the plain release (3.5.1-beta < 3.5.1),
    and two suffixes compare lexicographically.
    """
    match = VERSION.fullmatch(version)
    if not match:
        raise ValueError(f"invalid version {version!r}; expected X.Y.Z or X.Y.Z-suffix")
    core = tuple(int(part) for part in match.group(1).split("."))
    suffix = match.group(2)
    # The flag keeps prerelease and release keys comparable: 0 sorts before 1.
    return core + ((0, suffix) if suffix is not None else (1, ""))


def fetch_manifest(version: str) -> dict:
    response = httpx.get(MANIFEST_URL.format(version=version), follow_redirects=True, timeout=30)
    if response.status_code == 404:
        sys.exit(f"v{version} has no latest.json; did release.yml finish?")
    response.raise_for_status()
    manifest = response.json()
    if manifest.get("version") != version:
        sys.exit(f"v{version}'s latest.json says version {manifest.get('version')!r}")
    return manifest


def read_channel(channel: str) -> dict | None:
    path = CHANNELS_DIR / f"{channel}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_channel(channel: str, manifest: dict) -> None:
    CHANNELS_DIR.mkdir(parents=True, exist_ok=True)
    (CHANNELS_DIR / f"{channel}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{channel}: v{manifest['version']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", help="release version, X.Y.Z or X.Y.Z-suffix, without the v")
    parser.add_argument("--channel", choices=["stable", "beta"], required=True)
    args = parser.parse_args()

    version = args.version.removeprefix("v")
    try:
        key = version_key(version)
        current = read_channel(args.channel)
        # The updater only moves forward, so an older version here would reach no one already past it.
        if current and key < version_key(current["version"]):
            sys.exit(f"{args.channel} is on v{current['version']}; installs never go back to v{version}")

        manifest = fetch_manifest(version)
        write_channel(args.channel, manifest)

        # Beta is never behind stable: whatever stable gets, beta already has.
        beta = read_channel("beta")
        if args.channel == "stable" and (not beta or version_key(beta["version"]) < key):
            write_channel("beta", manifest)
    except ValueError as error:
        parser.error(str(error))

    print("Commit website/public/updater/ to main; the website deploy publishes it.")


if __name__ == "__main__":
    main()
