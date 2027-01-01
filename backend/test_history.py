import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageOps, PngImagePlugin

from app import history
from app.image_metadata import strip_metadata


def photo(kind, **options):
    output = io.BytesIO()
    Image.effect_noise((64, 48), 90).convert("RGB").save(output, kind, **options)
    return output.getvalue()


def decoded(data):
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


class StoreTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / "history"
        self.store = history.HistoryStore(self.folder)

    def add(self, name="a", image=b"image"):
        return self.store.add(json.dumps({"name": name}).encode(), b"{}", image)

    def test_lists_newest_first_and_skips_damaged_runs(self):
        self.assertEqual(self.store.summaries(), [])
        first, second, third = self.add("a"), self.add("b"), self.add("c")
        (self.folder / str(second) / "summary.json").write_text("{")
        self.assertEqual(self.store.summaries(), [{"name": "c", "id": third}, {"name": "a", "id": first}])
        self.assertEqual(self.store.read(first, "image"), b"image")

    def test_runs_survive_a_restart(self):
        run = self.add()
        self.assertEqual(history.HistoryStore(self.folder).summaries()[0]["id"], run)

    def test_a_deleted_run_can_be_moved_back(self):
        run = self.add()
        self.store.delete(run)
        self.assertEqual(self.store.summaries(), [])
        os.replace(self.folder / "deleted" / str(run), self.folder / str(run))
        self.assertEqual(self.store.summaries()[0]["id"], run)

    def test_limits_count_and_size_with_deleted_runs(self):
        with mock.patch.object(history, "MAX_RUNS", 1):
            run = self.add()
            with self.assertRaises(history.HistoryFull):
                self.add()
            self.store.delete(run)
        with mock.patch.object(history, "MAX_TOTAL_BYTES", 1000):
            with self.assertRaises(history.HistoryFull):
                self.add(image=b"x" * 980)
            self.add(image=b"x" * 900)

    def test_a_failed_save_leaves_nothing_behind(self):
        with mock.patch.object(Path, "rename", side_effect=OSError), self.assertRaises(OSError):
            self.add()
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_the_public_host_keeps_it_outside_the_releases(self):
        with mock.patch.dict(os.environ, {"GEOPROBE_PUBLIC_HOST": "1", "HOME": "/home/x"}, clear=True):
            self.assertEqual(history.default_folder(), Path("/home/x/.local/share/geoprobe-host/history"))
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(history.default_folder(), Path(__file__).resolve().parents[1] / "history")


class StripMetadataTest(unittest.TestCase):
    def test_removes_metadata_and_keeps_pixels_and_orientation(self):
        exif = Image.Exif()
        exif[0x0112] = 6
        exif[0x010F] = "SecretCamera"
        exif.get_ifd(0x8825)[1] = "N"
        text = PngImagePlugin.PngInfo()
        text.add_text("Comment", "SecretCamera")
        variants = {
            "jpeg": photo("JPEG", exif=exif, comment=b"SecretCamera") + b"trailing SecretCamera",
            "progressive": photo("JPEG", exif=exif, progressive=True),
            "png": photo("PNG", exif=exif, pnginfo=text),
            "webp": photo("WEBP", exif=exif, xmp=b"SecretCamera"),
            "gif": photo("GIF", comment=b"SecretCamera"),
        }
        for name, original in variants.items():
            with self.subTest(name):
                self.assertIn(b"SecretCamera", original)
                stored = strip_metadata(original)
                self.assertNotIn(b"SecretCamera", stored)
                self.assertNotIn(0x8825, Image.open(io.BytesIO(stored)).getexif())
                self.assertEqual(decoded(stored).size, decoded(original).size)
                self.assertEqual(decoded(stored).tobytes(), decoded(original).tobytes())
                self.assertEqual(strip_metadata(stored), stored)

    def test_refuses_what_is_not_an_image(self):
        for data in (b"", b"<html>", b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n"):
            with self.assertRaises(ValueError):
                strip_metadata(data)


if __name__ == "__main__":
    unittest.main()
