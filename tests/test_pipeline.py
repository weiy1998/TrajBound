import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from trajbound import Config, TrajBound, objective
from trajbound.__main__ import cli
from trajbound.backbone import parameter_counts
from trajbound.data import mask_array, sequences
from trajbound.loss import segmentation_loss
from trajbound.metrics import Scores, local_iou

torch.set_num_threads(min(3, torch.get_num_threads()))
CFG = Config()


class ModelChecks(unittest.TestCase):
    def test_parameters(self):
        model = TrajBound(CFG)
        self.assertEqual(
            parameter_counts(model),
            {"ra": 375268, "rd": 375268, "ad": 375200, "to_ra": 13, "to_rd": 13},
        )
        self.assertEqual(sum(parameter_counts(model).values()), 1125762)

    def test_protocols(self):
        for name in ("carrada", "carrada-rac"):
            cfg = Config.load(Path(__file__).resolve().parents[1] / "configs" / f"{name}.json")
            self.assertEqual(cfg, Config(protocol=name))
        with self.assertRaises(ValueError):
            Config(protocol="unknown")

    def test_benchmark_inputs(self):
        for option, path, missing in [
            ("--input", "window.npz", "--checkpoint"),
            ("--checkpoint", "best.pt", "--input"),
        ]:
            with (
                patch("sys.argv", ["trajbound", "benchmark", option, path]),
                redirect_stderr(io.StringIO()) as err,
            ):
                with self.assertRaises(SystemExit) as exc:
                    cli()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(missing, err.getvalue())

    def test_masks_and_dice(self):
        p = torch.tensor([[[[0.8, 0.0]], [[0.2, 0.0]], [[0.0, 0.0]], [[0.0, 1.0]]]])
        y = torch.tensor([[[0, 255]]])
        expected = -np.log(0.8) + 1 - (1.6 / 1.8 + 2.0) / 4
        self.assertAlmostEqual(segmentation_loss(p, y).item(), expected, places=5)
        self.assertAlmostEqual(segmentation_loss(p, torch.full_like(y, 255)).item(), 0.0)

    def test_metrics(self):
        y = torch.tensor([[[0, 1, 2, 3, 255]]])
        p = torch.nn.functional.one_hot(y.clamp_max(3), 4).movedim(-1, 1).float()
        metric = Scores()
        metric.update({k: {"prob": p, "base": p} for k in ("ra", "rd")}, {"ra": y, "rd": y})
        s = metric.result()
        self.assertEqual(s["mIoU"], 100.0)
        self.assertEqual(s["F-IoU"], 100.0)
        a = np.zeros((8, 8), int)
        a[:2, :2] = 1
        pred = a.copy()
        pred[2, 0] = 1
        self.assertEqual(local_iou(a > 0, pred, pred, 1, pred != a), 100)
        self.assertEqual(local_iou(a > 0, pred, pred, 1, np.zeros_like(a, bool)), 80)


class DataInputs(unittest.TestCase):
    def test_disjoint_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "splits.json"
            path.write_text('{"train":["A"],"val":["B"],"test":["C"]}')
            self.assertEqual(sequences(root)["val"], ["B"])
            path.write_text('{"train":["A"],"test":["A"]}')
            with self.assertRaises(ValueError):
                sequences(root)

    def test_mask_conflicts(self):
        with tempfile.TemporaryDirectory() as folder:
            x = np.zeros((4, 3, 2))
            x[2, 1, 0] = 1
            x[[1, 2], 2, 0] = 1
            p = Path(folder) / "mask.npy"
            np.save(p, x)
            np.testing.assert_equal(mask_array(p, (3, 2))[:, 0], [255, 2, 255])


class TimingAndLoss(unittest.TestCase):
    def test_time_csv_and_nanosecond_precision(self):
        from trajbound.data import read_times

        with tempfile.TemporaryDirectory() as td:
            seq = Path(td) / "seq"
            seq.mkdir()
            (seq / "adc_ts_seq.txt").write_text("1700000000000000000\n1700000000000000001\n")
            ts = read_times(seq, [0, 1])
            self.assertAlmostEqual(ts[1] - ts[0], 1e-9, places=14)
            (seq / "adc_times.csv").write_text("frame,seconds\n0,1.10\n1,1.20\n")
            self.assertEqual(read_times(seq, [0, 1, 2]), {0: 1.1, 1: 1.2, 2: 0.0})

    def test_outside_common_grid_never_pays_margin(self):
        out = {}
        labels = {}
        for v in ("ra", "rd"):
            H, W = CFG.grid.shapes[v]
            p = torch.full((1, 4, H, W), 0.25)
            y = torch.zeros((1, H, W), dtype=torch.long)
            margins = CFG.grid.restore(
                torch.ones((1, CFG.grid.rows, W)), torch.full((1, H, W), -2.0), v
            )
            out[v] = {"prob": p, "base": p, "margin": margins}
            labels[v] = y
        loss, terms = objective(out, labels, CFG)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(terms["ra_margin"].item() + terms["rd_margin"].item(), 0.0)
