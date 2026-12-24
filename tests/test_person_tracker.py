"""Builds and runs the host tests of the person trackers (needs cmake and a C++ compiler)."""

import subprocess
import tempfile
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1] / "solutions/retail-vision/tests"


class PersonTrackerTest(unittest.TestCase):
    def test_velocity_after_missed_frames(self):
        with tempfile.TemporaryDirectory() as build:
            subprocess.run(["cmake", "-S", TESTS, "-B", build], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["cmake", "--build", build, "-j4"], check=True, stdout=subprocess.DEVNULL)
            result = subprocess.run(["ctest", "--test-dir", build, "--output-on-failure"],
                                    capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout)


if __name__ == "__main__":
    unittest.main()
