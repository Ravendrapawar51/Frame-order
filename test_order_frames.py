import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from order_frames import order_frames


class OrderFramesTest(unittest.TestCase):
    def test_orders_a_smooth_sequence_regardless_of_file_names(self):
        with tempfile.TemporaryDirectory() as directory:
            filenames = [
                "zulu.png", "alpha.png", "kilo.png", "delta.png",
                "foxtrot.png", "bravo.png", "echo.png",
            ]
            for index in (4, 1, 6, 0, 5, 2, 3):
                image = np.zeros((96, 160, 3), dtype=np.uint8)
                cv2.circle(image, (18 + index * 18, 48), 9, (255, 255, 255), -1)
                name = filenames[index]
                self.assertTrue(cv2.imwrite(str(Path(directory) / name), image))

            script = Path(__file__).with_name("order_frames.py")
            result = subprocess.run(
                [sys.executable, str(script), directory],
                capture_output=True,
                text=True,
                check=True,
            )
            actual = result.stdout.splitlines()
            self.assertEqual(set(actual), set(filenames))
            self.assertEqual(len(actual), len(filenames))
            positions = {name: index for index, name in enumerate(actual)}
            distances = [
                abs(positions[filenames[index]] - positions[filenames[index + 1]])
                for index in range(6)
            ]
            self.assertEqual(sorted(distances), [1] * 6)

    def test_rejects_a_directory_without_pngs(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "No PNG frames"):
                order_frames(directory)


if __name__ == "__main__":
    unittest.main()
