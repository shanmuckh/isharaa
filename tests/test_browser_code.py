"""Tests for browser code that needs no browser. They run in Node.js and are skipped without it."""

import os
import shutil
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class BrowserCode(unittest.TestCase):
    def assert_runs(self, *args):
        done = subprocess.run(["node", *args], cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_the_avatar_keeps_up_with_a_speaker(self):
        self.assert_runs("--test", "tests/pacing.test.mjs")

    def test_every_sign_can_be_made(self):
        self.assert_runs("static/text2sign/tools/validate.mjs")


if __name__ == "__main__":
    unittest.main()
