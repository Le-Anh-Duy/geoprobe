import copy
import json
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F

from app import cosine_backfill, geoclip_loader, history, main
from test_history import photo


class TinyModel:
    """GeoCLIP's interface around random embeddings; no weights needed."""

    device = "cpu"

    def __init__(self, photo_embedding):
        generator = torch.Generator().manual_seed(7)
        self.embeddings = torch.randn(500, 16, generator=generator)
        self.gps_gallery = torch.stack([torch.linspace(-80, 80, 500), torch.linspace(-170, 170, 500)], dim=1)
        self.logit_scale = torch.tensor(3.681)
        self.image_encoder = mock.Mock(side_effect=lambda image: photo_embedding())
        self.image_encoder.preprocess_image = lambda image: torch.zeros(1)
        self.image_encoder.CLIP.vision_model.config = types.SimpleNamespace(image_size=224, patch_size=14)

    def location_encoder(self, gallery):
        return self.embeddings


class CosineTest(unittest.TestCase):
    def test_is_the_dot_product_and_leaves_the_ranking_alone(self):
        vector = torch.randn(1, 16, generator=torch.Generator().manual_seed(1))
        model = TinyModel(lambda: vector)
        with mock.patch.object(geoclip_loader, "_gallery_location_features", None):
            gps, prob, cosine = geoclip_loader.predict_cached(model, None, 20)

        by_hand = F.cosine_similarity(vector, model.embeddings)
        ranked = (model.logit_scale.exp() * by_hand).softmax(0).topk(20)
        torch.testing.assert_close(gps, model.gps_gallery[ranked.indices])
        torch.testing.assert_close(prob, ranked.values)
        torch.testing.assert_close(cosine, by_hand[ranked.indices])
        self.assertEqual(cosine.tolist(), sorted(cosine.tolist(), reverse=True))


def predictions(*places):
    return [{"lat": lat, "lon": lon, "prob": prob, "cosine": cosine} for lat, lon, prob, cosine in places]


RERUN = {
    "baseline": {"predictions": predictions((1.5, 2.5, 0.02, 0.21), (3.0, 4.0, 0.01, 0.19))},
    "intervention": {"predictions": predictions((3.0, 4.0, 0.03, 0.22), (1.5, 2.5, 0.01, 0.2))},
}


def without_cosine(result):
    result = copy.deepcopy(result)
    for run in result.values():
        for prediction in run["predictions"]:
            del prediction["cosine"]
    return result


class BackfillTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / "history"
        self.store = history.HistoryStore(self.folder)
        self.rerun = mock.Mock(side_effect=lambda image, state: copy.deepcopy(RERUN))

    def add(self, result=None):
        result = without_cosine(RERUN) if result is None else result
        result["baseline"]["top1_distance_km"] = 12.5
        summary = {"thumbnail": "data:image/jpeg;base64,é", "regionCount": 1, "result": result}
        state = {"regions": [{"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}], "gtLat": "1.50", "result": result}
        return self.store.add(json.dumps(summary).encode(), json.dumps(state).encode(), b"image")

    def saved(self, run, name="state.json"):
        return json.loads(self.store.read(run, name))

    def files(self):
        return {str(f.relative_to(self.folder)): f.read_bytes() for f in self.folder.rglob("*") if f.is_file()}

    def fill(self):
        cosine_backfill.fill_missing(self.store, self.rerun)

    def test_adds_the_cosine_and_changes_nothing_else(self):
        runs = [self.add(), self.add()]
        before = {run: [self.saved(run, name) for name in ("state.json", "summary.json")] for run in runs}
        self.fill()
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), [str(run) for run in runs])
        self.assertEqual([s["id"] for s in self.store.summaries()], runs[::-1])
        for run in runs:
            self.assertEqual(sorted(f.name for f in (self.folder / str(run)).iterdir()),
                             ["image", "state.json", "summary.json"])
            self.assertEqual(self.store.read(run, "image"), b"image")
            for name, old in zip(("state.json", "summary.json"), before[run]):
                new = self.saved(run, name)
                for side in ("baseline", "intervention"):
                    found = [p.pop("cosine") for p in new["result"][side]["predictions"]]
                    self.assertEqual(found, [p["cosine"] for p in RERUN[side]["predictions"]])
                self.assertEqual(new, old)

    def test_does_not_run_again_what_is_filled(self):
        self.add()
        self.add(copy.deepcopy(RERUN))
        self.fill()
        self.fill()
        self.assertEqual(self.rerun.call_count, 1)

    def test_leaves_a_run_that_comes_out_differently(self):
        swapped, moved, other_prob, shorter = (without_cosine(RERUN) for _ in range(4))
        swapped["baseline"]["predictions"].reverse()
        moved["intervention"]["predictions"][1]["lat"] = 1.6
        other_prob["intervention"]["predictions"][0]["prob"] = 0.031
        shorter["baseline"]["predictions"].pop()
        for result in (swapped, moved, other_prob, shorter):
            self.add(result)
        good = self.add()
        before = self.files()
        with self.assertLogs(cosine_backfill.log, "WARNING") as logs:
            self.fill()
        self.assertEqual(len(logs.output), 4)
        changed = {name for name, data in self.files().items() if data != before[name]}
        self.assertEqual(changed, {f"{good}/state.json", f"{good}/summary.json"})

    def test_a_damaged_run_does_not_stop_the_others(self):
        first, no_image, half_json, odd, last = (self.add() for _ in range(5))
        (self.folder / str(no_image) / "image").unlink()
        (self.folder / str(half_json) / "state.json").write_text('{"result": {"base')
        (self.folder / str(odd) / "summary.json").write_text('{"result": null}')
        before = self.files()
        with self.assertLogs(cosine_backfill.log, "WARNING") as logs:
            self.fill()
        self.assertEqual(len(logs.output), 3)
        after = self.files()
        self.assertEqual({name.split("/")[0] for name in after if after[name] != before[name]}, {str(first), str(last)})

    def test_goes_on_after_stopping_between_the_two_files(self):
        run = self.add()
        original = Path.replace

        def stop(path, target):
            if target.name == "summary.json":
                raise OSError("stopped")
            return original(path, target)

        with mock.patch.object(Path, "replace", stop), self.assertLogs(cosine_backfill.log, "WARNING"):
            self.fill()
        self.assertIn("cosine", self.saved(run)["result"]["baseline"]["predictions"][0])
        self.assertNotIn("cosine", self.saved(run, "summary.json")["result"]["baseline"]["predictions"][0])
        self.fill()
        self.assertIn("cosine", self.saved(run, "summary.json")["result"]["baseline"]["predictions"][0])
        self.assertFalse(list(self.folder.rglob("*.new")))

    def test_a_run_deleted_meanwhile_stays_deleted(self):
        run = self.add()

        def rerun(image, state):
            self.store.delete(run)
            return copy.deepcopy(RERUN)

        with self.assertLogs(cosine_backfill.log, "WARNING"):
            cosine_backfill.fill_missing(self.store, rerun)
        self.assertEqual(self.store.summaries(), [])
        self.assertEqual([p.name for p in self.folder.iterdir()], ["deleted"])


class RerunTest(unittest.TestCase):
    """`main._rerun_saved`, with an embedding that depends on the settings."""

    def setUp(self):
        self.state = types.SimpleNamespace(layer_ab={}, in_region_mask=None)
        self.seen = []

        def embedding():
            self.seen.append((self.state.layer_ab, int(self.state.in_region_mask.sum())))
            seed = 1 + sum(layer for layer in self.state.layer_ab)
            return torch.randn(1, 16, generator=torch.Generator().manual_seed(seed))

        model = TinyModel(embedding)
        for target, name, value in (
            (main, "_state", self.state),
            (main, "get_model", lambda: model),
            (geoclip_loader, "_gallery_location_features", None),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        box = {"x": 0.25, "y": 0.0, "w": 0.25, "h": 1.0}
        self.saved = {
            "regions": [box],
            "proposals": [{"index": 0, "region": {**box, "x": 0.5}}, {"index": 1, "region": {**box, "x": 0.0}}],
            "selectedProposalIndexes": [0],
            "layerConfigs": {"3": [1.5, -0.5]},
            "result": {"baseline": {"predictions": [None] * 5}, "intervention": {"predictions": [None] * 5}},
        }

    def test_uses_the_saved_settings_and_cleans_up(self):
        runs = main._rerun_saved(photo("PNG"), self.saved)
        self.assertEqual([layer_ab for layer_ab, _ in self.seen], [{}, {3: (1.5, -0.5)}])
        drawn = main.intervention.build_in_region_mask(
            [self.saved["regions"][0], self.saved["proposals"][0]["region"]], 64, 48, 16)
        self.assertEqual(self.seen[1][1], int(drawn.sum()))
        self.assertNotEqual(runs["baseline"], runs["intervention"])
        self.assertEqual(len(runs["baseline"]["predictions"]), 5)
        self.assertEqual((self.state.layer_ab, self.state.in_region_mask), ({}, None))
        self.assertFalse(main._predict_lock.locked())

    def test_refuses_a_damaged_image(self):
        with self.assertRaises(main.HTTPException):
            main._rerun_saved(photo("PNG")[:200], self.saved)

    def test_lets_a_visitor_in_between_the_two_passes(self):
        order = []
        waiting = threading.Event()

        def visitor():
            waiting.set()
            with main._predict_lock:
                order.append("visitor")

        thread = threading.Thread(target=visitor)
        run = main._run

        def first_pass(*args):
            if not order:
                thread.start()
                waiting.wait()
            order.append("pass")
            return run(*args)

        with mock.patch.object(main, "_run", first_pass):
            main._rerun_saved(photo("PNG"), self.saved)
        thread.join()
        self.assertEqual(order, ["pass", "visitor", "pass"])


if __name__ == "__main__":
    unittest.main()
