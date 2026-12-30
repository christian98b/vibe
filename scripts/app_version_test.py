# /// script
# requires-python = ">=3.12"
# ///
"""Validate scripts/app_version.py: uv run scripts/app_version_test.py."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("app_version", ROOT / "scripts/app_version.py")
assert SPEC and SPEC.loader
app_version = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(app_version)


class AppVersionTest(unittest.TestCase):
	def config(self, content: bytes) -> Path:
		directory = tempfile.TemporaryDirectory()
		self.addCleanup(directory.cleanup)
		path = Path(directory.name) / "tauri.conf.json"
		path.write_bytes(content)
		return path

	def test_updates_only_the_version_and_preserves_crlf(self) -> None:
		original = (
			b'{\r\n\t"productName": "vibe",\r\n\t"version": "3.4.0",\r\n'
			b'\t"nested": {\r\n\t\t"version": "1.2.3"\r\n\t}\r\n}\r\n'
		)
		path = self.config(original)

		current, changed = app_version.set_version(path, "3.5.0")

		self.assertEqual((current, changed), ("3.4.0", True))
		self.assertEqual(path.read_bytes(), original.replace(b'"version": "3.4.0"', b'"version": "3.5.0"', 1))
		self.assertEqual(json.loads(path.read_text())["nested"]["version"], "1.2.3")

	def test_same_version_is_a_no_op(self) -> None:
		original = b'{\n\t"version": "3.5.0"\n}\n'
		path = self.config(original)

		self.assertEqual(app_version.set_version(path, "3.5.0"), ("3.5.0", False))
		self.assertEqual(path.read_bytes(), original)

	def test_rejects_invalid_versions_without_writing(self) -> None:
		original = b'{\n\t"version": "3.4.0"\n}\n'
		for version in ("3.5", "v3.5.0", "03.5.0", "3.5.0-beta"):
			with self.subTest(version=version):
				path = self.config(original)
				with self.assertRaises(ValueError):
					app_version.set_version(path, version)
				self.assertEqual(path.read_bytes(), original)

	def test_rejects_a_downgrade_without_writing(self) -> None:
		original = b'{\n\t"version": "3.5.0"\n}\n'
		path = self.config(original)

		with self.assertRaisesRegex(ValueError, "refusing to downgrade"):
			app_version.set_version(path, "3.4.1")
		self.assertEqual(path.read_bytes(), original)

	def test_rejects_a_nested_version_when_the_top_level_already_matches(self) -> None:
		original = b'{\n\t"nested": {\n\t\t"version": "1.2.3"\n\t},\n\t"version": "3.5.0"\n}\n'
		path = self.config(original)

		with self.assertRaises(ValueError):
			app_version.set_version(path, "3.5.0")
		self.assertEqual(path.read_bytes(), original)

	def test_rejects_an_ambiguous_version_line_without_writing(self) -> None:
		original = b'{\n\t"nested": {\n\t\t"version": "1.2.3"\n\t},\n\t"version": "3.4.0"\n}\n'
		path = self.config(original)

		with self.assertRaises(ValueError):
			app_version.set_version(path, "3.5.0")
		self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
	unittest.main()
