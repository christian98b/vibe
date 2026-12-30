# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "httpx==0.28.1",
# ]
# ///
"""Validate scripts/channel.py: uv run scripts/channel_test.py."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
# channel.py imports app_version.py as a sibling module, so scripts/ must be importable.
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("channel", ROOT / "scripts/channel.py")
assert SPEC and SPEC.loader
channel = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(channel)


class VersionKeyTest(unittest.TestCase):
	def test_numeric_versions_compare_by_their_parts(self) -> None:
		self.assertLess(channel.version_key("3.3.0"), channel.version_key("3.3.1"))
		self.assertLess(channel.version_key("3.9.9"), channel.version_key("3.10.0"))
		self.assertEqual(channel.version_key("3.5.1"), channel.version_key("3.5.1"))

	def test_rejects_versions_that_are_not_x_y_z(self) -> None:
		# "3.3" used to compare older than "3.3.0"; "abc" died with a raw ValueError.
		for version in ("3.3", "abc", "", "v3.5.0", "03.5.0", "3.5.0.0", "3.5.1-"):
			with self.subTest(version=version):
				with self.assertRaises(ValueError):
					channel.version_key(version)

	def test_a_beta_suffix_sorts_before_the_plain_release(self) -> None:
		# SemVer precedence, documented on version_key: 3.5.1-beta < 3.5.1.
		self.assertLess(channel.version_key("3.5.1-beta"), channel.version_key("3.5.1"))
		self.assertLess(channel.version_key("3.5.1-beta"), channel.version_key("3.5.2"))
		self.assertLess(channel.version_key("3.5.1-alpha"), channel.version_key("3.5.1-beta"))
		self.assertEqual(channel.version_key("3.5.1-beta"), channel.version_key("3.5.1-beta"))


class MainTest(unittest.TestCase):
	def run_main(self, *argv: str) -> tuple[SystemExit, str]:
		stderr = io.StringIO()
		with mock.patch.object(sys, "argv", ["channel.py", *argv]):
			with contextlib.redirect_stderr(stderr):
				with self.assertRaises(SystemExit) as raised:
					channel.main()
		return raised.exception, stderr.getvalue()

	def test_garbage_version_fails_with_a_clean_error(self) -> None:
		raised, stderr = self.run_main("abc", "--channel", "beta")
		self.assertEqual(raised.code, 2)
		self.assertIn("invalid version 'abc'", stderr)
		self.assertNotIn("Traceback", stderr)

	def test_two_part_version_fails_with_a_clean_error(self) -> None:
		raised, stderr = self.run_main("3.3", "--channel", "beta")
		self.assertEqual(raised.code, 2)
		self.assertIn("invalid version '3.3'", stderr)
		self.assertNotIn("Traceback", stderr)

	def test_a_beta_cannot_replace_the_plain_release_on_a_channel(self) -> None:
		# The channel is on 3.5.1; pointing it at 3.5.1-beta would move it backwards.
		with mock.patch.object(channel, "read_channel", return_value={"version": "3.5.1"}):
			raised, _ = self.run_main("3.5.1-beta", "--channel", "beta")
		self.assertIn("never go back", str(raised.code))


if __name__ == "__main__":
	unittest.main()
