import itertools
import unittest

import numpy as np
import torch

from trajbound import Config, Grid
from trajbound.backbone import normalize_maps
from trajbound.geometry import Trajectory, valid_lags, vertices
from trajbound.transfer import (
    ad_rank,
    compatibility,
    minimum_margin,
    statistic,
    weights,
)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.g = Grid(16, 8, 8, 2, 4, 0.25, 0.5)
        self.times = [0.1, 0.2, 0.33, 0.44, 0.5]
        t, r, a = torch.meshgrid(torch.arange(5), torch.arange(14), torch.arange(8), indexing="ij")
        self.x = (r * 7 + t * 11 + a * 3).remainder(17).double() / 4

    def compute(self, mode="shared", stamps=None):
        return Trajectory(self.x, stamps or self.times, self.g, mode).block(0, self.g.rows)

    def test_all_intersection_types(self):
        pts = np.array(vertices([1.0, 3.0], 0.25, 0.75))
        for pair in [
            (-0.5, 0.25),
            (0.5, 0.75),
            (0.0, 1 / 3),
            (0.25, 0.75),
            (-0.25, 0.25),
            (0.5, 0.5),
        ]:
            self.assertTrue(np.any(np.all(np.isclose(pts, pair), axis=1)), pair)
        pts = np.array(vertices([1.0, 4.0], 0.1, 0.6))
        self.assertTrue(np.any(np.all(np.isclose(pts, [1 / 3, 1 / 3]), axis=1)))

    def test_validity(self):
        self.assertEqual(valid_lags([1, 0, 3, 4, 5]), (1, 2))
        self.assertEqual(valid_lags([1, 2, 3, 5, 5]), ())
        self.assertEqual(valid_lags([1, 2, float("nan"), 4, 5]), (1,))
        for v in self.compute(stamps=[1, 2, 3, 4, 0]):
            self.assertEqual(v.abs().max(), 0)
        for v in self.compute():
            self.assertEqual(v[[0, -1]].abs().max(), 0)

    def test_fixed_denominator_and_velocity_sign(self):
        self.x = torch.arange(14, dtype=torch.float64)[None, :, None].expand(5, 14, 8) / 4
        _, c, _ = self.compute(stamps=[0, 0, 0, 2, 2.5])
        self.assertAlmostEqual(c[5, 0, 3].item(), -1 / 64)
        self.assertAlmostEqual(c[5, 0, 5].item(), 1 / 64)
        self.assertEqual(c[5, 0, 4].item(), 0.0)

    def test_nested_intervals(self):
        fl, fc, fh = self.compute("fixed_range")
        lower, c, h = self.compute()
        il, ic, ih = self.compute("independent")
        torch.testing.assert_close(fc, c)
        torch.testing.assert_close(ic, c)
        for u, v in zip((il, lower, fl, c, fh, h), (lower, fl, c, fh, h, ih), strict=False):
            self.assertTrue(torch.all(u <= v + 1e-12))
        self.assertTrue(torch.any(h - lower < ih - il - 1e-6))
        self.assertTrue(torch.all(lower[:, :, 4] <= 0) and torch.all(h[:, :, 4] >= 0))
        self.assertLessEqual(max(h.max(), -lower.min()), 1.0)

    def test_extrema_against_dense_interpolation(self):
        lower, c, h = self.compute()
        u = np.linspace(-0.5, 0.5, 301)
        offset, vv = np.meshgrid(u, u * 0.5)
        for r, a, d in [(5, 1, 0), (9, 0, 6), (1, 7, 1), (12, 2, 7), (7, 0, 4)]:
            v = vv + (4 - d) * 0.5
            data = np.zeros_like(offset)
            for k in range(4):
                profile = np.clip(self.x[k, :, a].numpy() / 4, 0, 1)
                dx = r + offset - (0.5 - self.times[k]) / 0.25 * v
                if dx.min() < 0 or dx.max() > 13:
                    continue
                coords = np.arange(14)
                data += (
                    np.interp(dx, coords, profile) - np.interp(r + offset, coords, profile)
                ) / 4
            self.assertAlmostEqual(c[r, a, d].item(), data[150, 150], places=10)
            self.assertLessEqual(lower[r, a, d].item(), data.min() + 1e-12)
            self.assertGreaterEqual(h[r, a, d].item(), data.max() - 1e-12)
            self.assertLess(data.min() - lower[r, a, d].item(), 0.004)
            self.assertLess(h[r, a, d].item() - data.max(), 0.004)

    def test_reversal(self):
        rev = self.compute("reversed")
        for a, b in zip(rev, self.compute(), strict=False):
            torch.testing.assert_close(a[:, :, 1:], b[:, :, 1:].flip(-1))

    def test_registration(self):
        grid = Grid()
        row = torch.arange(256)[:, None]
        self.assertEqual(grid.register(row, "ra").flatten().tolist(), list(range(252, 0, -1)))
        self.assertEqual(grid.register(row, "rd").flatten().tolist(), list(range(4, 256)))
        self.assertTrue((grid.register(row, "ad") == 255 - row).all())

    def test_iqr(self):
        x = torch.tensor([0, 1, 2, 3, 4.0]).view(1, 1, 1, -1)
        torch.testing.assert_close(normalize_maps(x), (x - 2) / 2)
        self.assertEqual(normalize_maps(torch.ones_like(x)).abs().sum(), 0)

    def test_rank_and_compatibility(self):
        x = torch.tensor([[1.0, 7.0], [1.0, 3.0], [2.0, 3.0], [4.0, 2.0]])
        j = ad_rank(x)
        torch.testing.assert_close(
            j, torch.tensor([[0.5, 1.0], [0.5, 0.75], [0.75, 0.75], [1.0, 0.25]])
        )
        torch.testing.assert_close(j, ad_rank(x * 5 + 1))
        cfg = Config()
        u = torch.arange(24).reshape(2, 4, 3).float() / 24
        v = torch.linspace(-1, 1, 12).reshape(2, 2, 3)
        w = torch.linspace(-0.5, 0.5, 24).reshape(4, 2, 3)
        score = compatibility(u, v, w, j, cfg, (True, True, True, "shared"))
        for r, a, d in itertools.product(range(2), range(4), range(2)):
            expected = (
                u[r, a].dot(v[r, d]) / cfg.tau
                + (u[r, a] + v[r, d]).dot(w[a, d]) / 2
                + 2 * j[a, d]
                - 1
            )
            torch.testing.assert_close(score[r, a, d], expected, atol=2e-6, rtol=1e-5)


class Margins(unittest.TestCase):
    def test_paper_counterexample(self):
        B = torch.tensor([[[0.5, 0.5]]], dtype=torch.double)
        S = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.double)
        g = B[:, :, 0]
        lo = torch.tensor([[[1.0, 0.5]]], dtype=torch.double)
        hi = torch.tensor([[[1.0, 9.0]]], dtype=torch.double)
        y = torch.zeros_like(g, dtype=torch.long)
        self.assertAlmostEqual(minimum_margin(B, S, g, lo, hi, y).item(), -1 / 6)
        self.assertAlmostEqual(statistic(B, S, g, lo, hi, y, 0.0).item(), -0.025)
        self.assertEqual(statistic(B, S, g, lo, lo, y, 0.0).sign().item(), -1.0)

    def test_strict_tie(self):
        B = torch.tensor([[[0.5, 0.5]]])
        w = torch.ones(1, 1, 1)
        T = statistic(B, B, B[:, :, 0], w, w, torch.zeros(1, 1, dtype=torch.long), 0.0)
        self.assertFalse((T > 0).item())

    def test_query_shifts(self):
        raw = torch.linspace(-3, 3, 42, dtype=torch.double).reshape(3, 2, 7)
        a = weights([raw - 1, raw, raw + 1])
        b = weights([raw + 999, raw + 1000, raw + 1001])
        for i, j in zip(a, b, strict=False):
            torch.testing.assert_close(i, j)

    def test_margin_and_statistic_against_corners(self):
        query_ids = torch.arange(14, dtype=torch.double).view(2, 7)
        class_ids = torch.arange(4, dtype=torch.double)
        B = torch.cos(query_ids[..., None] * 2 + class_ids).softmax(-1)
        g = (query_ids + 1) / 15
        for n in (1, 3, 5):
            j = torch.arange(n, dtype=torch.double)
            S = torch.sin(
                j[None, :, None] * 2 + class_ids + torch.arange(2)[:, None, None]
            ).softmax(-1)
            lo = (query_ids[..., None] + j + 1) / 40
            hi = lo + (n - j) / n
            y = query_ids.long() % 4
            y[:, 0] = B[:, 0].argmax(-1)
            mu = minimum_margin(B, S, g, lo, hi, y)
            T = statistic(B, S, g, lo, hi, y, 0.02)
            for r, q in itertools.product(range(2), range(7)):
                c = y[r, q]
                ks = torch.tensor(
                    list(
                        itertools.product(*zip(lo[r, q].tolist(), hi[r, q].tolist(), strict=False))
                    ),
                    dtype=torch.double,
                )
                sums = ks.sum(-1)
                p = (1 - g[r, q]) * B[r, q] + g[r, q] * (ks @ S[r]) / sums[:, None]
                gaps = p[:, c, None] - p[:, torch.arange(4) != c]
                exact = ((gaps - 0.02) * sums[:, None]).min() / hi[r, q].sum()
                self.assertAlmostEqual(T[r, q].item(), exact.item(), places=11)
                self.assertAlmostEqual(mu[r, q].item(), gaps.min().item(), places=11)
            self.assertTrue(torch.equal(mu > 0.02, T > 0))
            nominal = (hi + lo) / 2
            narrow = statistic(B, S, g, (lo + nominal) / 2, (hi + nominal) / 2, y, 0.02)
            self.assertTrue(torch.all((T <= 1e-6) | (narrow > 1e-6)))

    def test_active_gradients(self):
        B = torch.tensor([[[0.1, 0.4, 0.2, 0.3], [0.1, 0.2, 0.2, 0.5]]], dtype=torch.double)
        S = torch.tensor(
            [[[0.1, 0.5, 0.1, 0.3], [0.4, 0.1, 0.2, 0.3], [0.2, 0.1, 0.1, 0.6]]], dtype=torch.double
        )
        g = torch.tensor([[0.35, 0.7]], dtype=torch.double)
        lo = torch.tensor([[[0.2, 0.1, 0.3], [0.4, 0.1, 0.5]]], dtype=torch.double)
        hi = torch.tensor([[[1.2, 1.3, 1.4], [1.5, 1.4, 1.1]]], dtype=torch.double)
        args = [x.requires_grad_() for x in (B, S, g, lo, hi)]
        y = torch.tensor([[1, 3]])
        self.assertTrue(torch.autograd.gradcheck(lambda *p: minimum_margin(*p, y), tuple(args)))


class Decisions(unittest.TestCase):
    def test_reject_an_unstable_change_and_accept_a_stable_one(self):
        base = torch.tensor([[[0.6, 0.4, 0.0, 0.0], [0.6, 0.4, 0.0, 0.0]]], dtype=torch.double)
        src = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]], dtype=torch.double)
        lo = torch.tensor([[[0.5, 0.1], [0.9, 3.0]]], dtype=torch.double)
        hi = torch.tensor([[[5.0, 5.0], [1.1, 5.0]]], dtype=torch.double)
        gate = torch.full((1, 2), 0.8, dtype=torch.double)
        y = torch.ones((1, 2), dtype=torch.long)
        cfg = Config()
        score = statistic(base, src, gate, lo, hi, y, cfg.rho)
        self.assertEqual((score > cfg.epsilon_s).tolist(), [[False, True]])
        margin = minimum_margin(base, src, gate, lo, hi, y)
        self.assertTrue(margin[0, 0] < 0 < margin[0, 1])

    def test_reject_at_exact_threshold(self):
        b = torch.tensor([[[0.625, 0.375]]], dtype=torch.double)
        w = torch.ones(1, 1, 1, dtype=torch.double)
        y = torch.zeros(1, 1, dtype=torch.long)
        g = torch.full((1, 1), 0.5, dtype=torch.double)
        self.assertEqual(statistic(b, b, g, w, w, y, 0.25).item(), 0.0)
        self.assertEqual(minimum_margin(b, b, g, w, w, y).item(), 0.25)
