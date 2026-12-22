"""Smoke tests on a deterministic synthetic lens (no physical measurements)."""
import csv
import json
import os
from pathlib import Path
import tempfile
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import main


class LensTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = main.W.QApplication.instance() or main.W.QApplication([])
        cls.image = main.demo_photo()

    def test_demo_is_reproducible(self):
        self.assertEqual(self.image.shape, (720, 950))
        self.assertTrue(main.np.array_equal(self.image, main.demo_photo()))

    def test_all_methods_and_polarities(self):
        for method in range(3):
            for polarity in range(3):
                with self.subTest(method=method, polarity=polarity):
                    result = main.detect(self.image, method, polarity, 0, 10)
                    self.assertTrue(result.trusted_roi)
                    self.assertEqual(result.mask().shape, self.image.shape)
                    self.assertGreater(len(result.defects), 0)
                    self.assertGreaterEqual(result.damage(), 0)
                    self.assertLessEqual(result.damage(), 100)

    def test_manual_roi(self):
        result = main.detect(self.image, 0, 0, 0, 10,
                             [(230, 160), (710, 160), (710, 560), (230, 560)])
        self.assertTrue(result.trusted_roi)
        self.assertEqual(int(result.expected[0, 0]), 0)
        self.assertGreater(int(result.expected[360, 475]), 0)

    def test_image_loading_and_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lens.png"
            self.assertTrue(main.cv.imwrite(str(path), self.image))
            self.assertTrue(main.np.array_equal(main.load_photo(path), self.image))
        result = main.detect(self.image, 0, 0, 0, 10)
        obj = result.defects[0]
        self.assertGreater(obj.area, 0)
        self.assertAlmostEqual(obj.values(0.1)[3], obj.length * 0.1)
        self.assertAlmostEqual(obj.values(0.1)[5], obj.area * 0.01)

    def test_gui_and_exports(self):
        window = main.LensVision()
        window.show()
        window.demo()
        deadline = time.monotonic() + 15
        while window.job is not None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertIsNone(window.job)
        self.assertIsNotNone(window.result)
        self.assertEqual(window.table.rowCount(), len(window.result.defects))
        self.assertIn("Не годна", window.stats.text())
        window.max_damage.setValue(100)
        window.max_count.setValue(500)
        self.assertNotIn("Не годна", window.stats.text())
        for mode in range(window.mode.count()):
            window.mode.setCurrentIndex(mode)
            self.app.processEvents()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for ext in ("csv", "json", "png", "pdf"):
                path = folder / f"demo.{ext}"
                window.write_export(path, ext)
                self.assertGreater(path.stat().st_size, 0)
            report = json.loads((folder / "demo.json").read_text(encoding="utf-8"))
            self.assertEqual(len(report["defects"]), len(window.result.defects))
            with (folder / "demo.csv").open(encoding="utf-8-sig") as file:
                self.assertEqual(len(list(csv.reader(file, delimiter=";"))),
                                 len(window.result.defects) + 1)
            self.assertTrue((folder / "demo.pdf").read_bytes().startswith(b"%PDF-"))
            self.assertIsNotNone(main.cv.imread(str(folder / "demo.png")))
        window.close()


if __name__ == "__main__":
    unittest.main()
