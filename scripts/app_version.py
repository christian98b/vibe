#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# ///
"""Set the app version in desktop/src-tauri/tauri.conf.json.

    uv run scripts/app_version.py 3.5.0
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "desktop/src-tauri/tauri.conf.json"
SEMVER = re.compile(r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)")
VERSION_LINE = re.compile(r'^([ \t]*"version"[ \t]*:[ \t]*")[^"]+(".*)$', re.MULTILINE)


def version_key(version: str) -> tuple[int, ...]:
	return tuple(int(part) for part in version.split("."))


def set_version(path: Path, version: str) -> tuple[str, bool]:
	"""Set the top-level version, returning the old version and whether the file changed."""
	if not SEMVER.fullmatch(version):
		raise ValueError(f"invalid version {version!r}; expected X.Y.Z")

	original = path.read_bytes().decode("utf-8")
	config = json.loads(original)
	if not isinstance(config, dict) or not isinstance(config.get("version"), str):
		raise ValueError(f"{path} has no top-level string version")
	current = config["version"]
	if not SEMVER.fullmatch(current):
		raise ValueError(f"invalid current version {current!r} in {path}")
	if version_key(version) < version_key(current):
		raise ValueError(f"refusing to downgrade {current} to {version}")

	updated, replacements = VERSION_LINE.subn(
		lambda match: f"{match.group(1)}{version}{match.group(2)}",
		original,
		count=1,
	)
	updated_config = json.loads(updated)
	expected = dict(config)
	expected["version"] = version
	if replacements != 1 or updated_config != expected:
		raise ValueError(f"could not uniquely update the top-level version in {path}")

	changed = updated != original
	if changed:
		path.write_bytes(updated.encode("utf-8"))
	return current, changed


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("version", help="new app version in X.Y.Z form")
	args = parser.parse_args()
	try:
		current, changed = set_version(CONFIG, args.version)
	except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
		parser.error(str(error))

	if changed:
		print(f"{CONFIG.relative_to(ROOT)}: {current} -> {args.version}")
	else:
		print(f"{CONFIG.relative_to(ROOT)}: already {args.version}")


if __name__ == "__main__":
	main()
