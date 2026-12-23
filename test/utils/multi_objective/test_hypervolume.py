#! /usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from itertools import product
from unittest import mock

import torch
from botorch.exceptions.errors import BotorchError, BotorchTensorDimensionError
from botorch.utils.multi_objective.box_decompositions.dominated import (
    DominatedPartitioning,
)
from botorch.utils.multi_objective.hypervolume import (
    _hypervolume_sweep,
    get_hypervolume_maximizing_subset,
    Hypervolume,
    infer_reference_point,
)
from botorch.utils.testing import BotorchTestCase

EPS = 1e-4

pareto_Y_5d = [
    [
        -0.42890000759972685,
        -0.1446377658556118,
        -0.10335085850913295,
        -0.49502106785623134,
        -0.7344368200145969,
    ],
    [
        -0.5124511265981003,
        -0.5332028064973291,
        -0.36775794432917486,
        -0.5261970836251835,
        -0.20238412378158688,
    ],
    [
        -0.5960106882406603,
        -0.32491865590163566,
        -0.5815435820797972,
        -0.08375675085018466,
        -0.44044408882261904,
    ],
    [
        -0.6135323874039154,
        -0.5658986040644925,
        -0.39684098121151284,
        -0.3798488823307603,
        -0.03960860698719982,
    ],
    [
        -0.3957157311550265,
        -0.4045394517331393,
        -0.07282417302694655,
        -0.5699496614967537,
        -0.5912790502720109,
    ],
    [
        -0.06392539039575441,
        -0.17204800894814581,
        -0.6620860391018546,
        -0.7241037454151875,
        -0.06024010111083461,
    ],
]


def _legacy_hypervolume(ref_point: torch.Tensor, Y: torch.Tensor) -> float:
    r"""The previous implementation of ``Hypervolume.compute`` [Fonseca2006]_."""
    hv = Hypervolume(ref_point)
    Y = -Y
    Y = Y[(Y <= hv._ref_point).all(dim=-1)] - hv._ref_point
    hv._initialize_multilist(Y)
    bounds = torch.full_like(hv._ref_point, float("-inf"))
    return hv._hv_recursive(
        i=hv._ref_point.shape[0] - 1, n_pareto=Y.shape[0], bounds=bounds
    )


def _grid_hypervolume(ref_point: torch.Tensor, Y: torch.Tensor) -> float:
    r"""Brute-force hypervolume over the grid spanned by the coordinates of the
    points and the reference point. A grid cell is dominated if and only if
    its upper corner is weakly dominated by one of the points. Only for small
    inputs with ``m >= 2``.
    """
    Y = Y[(Y >= ref_point).all(dim=-1)]
    if Y.shape[0] == 0:
        return 0.0
    coords = [
        torch.unique(torch.cat([ref_point[i : i + 1], Y[:, i]]))
        for i in range(Y.shape[-1])
    ]
    upper = torch.cartesian_prod(*(c[1:] for c in coords))
    volumes = torch.cartesian_prod(*(c[1:] - c[:-1] for c in coords)).prod(dim=-1)
    is_dominated = (Y.unsqueeze(0) >= upper.unsqueeze(1)).all(dim=-1).any(dim=-1)
    return volumes[is_dominated].sum().item()


def _random_points(
    n: int, m: int, ties: bool, generator: torch.Generator, **tkwargs
) -> torch.Tensor:
    r"""Points on and below the positive part of the unit sphere, some of them
    outside the box dominating the reference point ``-0.1``, with duplicates.
    With ``ties=True``, the coordinates are rounded to a coarse grid, so many
    points share coordinate values.
    """
    Y = torch.randn(n, m, generator=generator, dtype=torch.double).abs()
    Y = Y / Y.norm(dim=-1, keepdim=True)
    # scale part of the points down, so that they are dominated
    scale = torch.rand(n, 1, generator=generator, dtype=torch.double)
    Y = torch.where(scale < 0.5, Y, Y * scale)
    # move some points beyond the reference point in one objective
    beyond = torch.rand(n, generator=generator, dtype=torch.double) < 0.1
    Y[beyond, 0] = -0.2
    if ties:
        Y = (Y * 4).round() / 4
    # duplicate some points
    Y = torch.cat([Y, Y[: max(n // 5, 1)]])
    return Y.to(**tkwargs)


class TestHypervolume(BotorchTestCase):
    def test_hypervolume(self):
        tkwargs = {"device": self.device}
        for dtype in (torch.float, torch.double):
            tkwargs["dtype"] = dtype

            ref_point = torch.tensor([0.0, 0.0], **tkwargs)
            hv = Hypervolume(ref_point)

            # test ref point
            self.assertTrue(torch.equal(ref_point, hv.ref_point))
            self.assertTrue(torch.equal(-ref_point, hv._ref_point))

            # test dimension errors
            with self.assertRaises(BotorchTensorDimensionError):
                hv.compute(pareto_Y=torch.empty(2, **tkwargs))
            with self.assertRaises(BotorchTensorDimensionError):
                hv.compute(pareto_Y=torch.empty(1, 1, 2, **tkwargs))
            with self.assertRaises(BotorchTensorDimensionError):
                hv.compute(pareto_Y=torch.empty(1, 3, **tkwargs))

            # test no pareto points
            pareto_Y = (ref_point - 1).view(1, 2)
            volume = hv.compute(pareto_Y)
            self.assertEqual(volume, 0.0)

            # test 1-d
            hv = Hypervolume(ref_point[:1])
            volume = hv.compute(pareto_Y=torch.ones(1, 1, **tkwargs))
            self.assertEqual(volume, 1.0)

            # test m=2
            hv = Hypervolume(ref_point)
            pareto_Y = torch.tensor(
                [[8.5, 3.0], [8.5, 3.5], [5.0, 5.0], [9.0, 1.0], [4.0, 5.0]], **tkwargs
            )
            volume = hv.compute(pareto_Y=pareto_Y)
            self.assertTrue(abs(volume - 37.75) < EPS)

            # test nonzero reference point
            ref_point = torch.tensor([1.0, 0.5], **tkwargs)
            hv = Hypervolume(ref_point)
            volume = hv.compute(pareto_Y=pareto_Y)
            self.assertTrue(abs(volume - 28.75) < EPS)

            # test m=3
            # ref_point = torch.tensor([-1.1, -1.1, -1.1], **tkwargs)
            ref_point = torch.tensor([-2.1, -2.5, -2.3], **tkwargs)
            hv = Hypervolume(ref_point)
            pareto_Y = torch.tensor(
                [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], **tkwargs
            )
            volume = hv.compute(pareto_Y=pareto_Y)
            self.assertTrue(abs(volume - 11.075) < EPS)
            # self.assertTrue(abs(volume - 0.45980908291719647) < EPS)

            # test m=4
            ref_point = torch.tensor([-2.1, -2.5, -2.3, -2.0], **tkwargs)
            hv = Hypervolume(ref_point)
            pareto_Y = torch.tensor(
                [
                    [-1.0, 0.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 0.0],
                    [0.0, 0.0, 0.0, -1.0],
                ],
                **tkwargs,
            )
            volume = hv.compute(pareto_Y=pareto_Y)
            self.assertTrue(abs(volume - 23.15) < EPS)

            # test m=5
            # this pareto front is from DTLZ2 and covers several edge cases
            ref_point = torch.full(torch.Size([5]), -1.1, **tkwargs)
            hv = Hypervolume(ref_point)
            pareto_Y = torch.tensor(pareto_Y_5d, **tkwargs)
            volume = hv.compute(pareto_Y)
            self.assertTrue(abs(volume - 0.42127855991587) < EPS)

    def test_legacy_hypervolume_base_cases(self):
        tkwargs = {"device": self.device, "dtype": torch.double}
        ref_point = torch.zeros(1, **tkwargs)
        Y = torch.tensor([[1.0], [2.0]], **tkwargs)
        self.assertEqual(_legacy_hypervolume(ref_point, Y[:0]), 0.0)
        self.assertEqual(_legacy_hypervolume(ref_point, Y), 2.0)

    def test_hypervolume_matches_reference(self):
        generator = torch.Generator().manual_seed(0)
        # (m, n) for the comparison against the previous implementation, and
        # n for the comparison against the brute-force grid computation
        sizes = {2: (60, 12), 3: (40, 10), 4: (25, 8), 5: (12, 6), 6: (8, 5)}
        for dtype, ties in product((torch.float, torch.double), (False, True)):
            tkwargs = {"device": self.device, "dtype": dtype}
            rtol = 1e-5 if dtype == torch.float else 1e-10
            for m, (n_legacy, n_grid) in sizes.items():
                ref_point = torch.full((m,), -0.1, **tkwargs)
                hv = Hypervolume(ref_point)
                for _ in range(3):
                    Y = _random_points(n_legacy, m, ties, generator, **tkwargs)
                    volume = hv.compute(Y)
                    self.assertIsInstance(volume, float)
                    if not ties:
                        # The previous implementation can be wrong for m >= 4 when
                        # points share some coordinate values (see
                        # ``test_hypervolume_ties``), so only compare without ties.
                        expected = _legacy_hypervolume(ref_point, Y)
                        self.assertAlmostEqual(volume, expected, delta=rtol * expected)
                    # the result does not depend on the order of the points
                    perm = torch.randperm(Y.shape[0], generator=generator)
                    self.assertAlmostEqual(
                        hv.compute(Y[perm]), volume, delta=rtol * volume
                    )
                    # the grid computation is exact up to floating point errors,
                    # so compare in double precision
                    Y = _random_points(n_grid, m, ties, generator, **tkwargs)
                    expected = _grid_hypervolume(ref_point.double(), Y.double())
                    self.assertAlmostEqual(
                        hv.compute(Y), expected, delta=rtol * expected
                    )

    def test_hypervolume_matches_box_decomposition(self):
        # The acquisition functions use the box decompositions, so check that
        # both agree, including on inputs with ties and duplicates.
        generator = torch.Generator().manual_seed(0)
        sizes = {2: 60, 3: 20, 4: 10}
        for dtype, ties in product((torch.float, torch.double), (False, True)):
            tkwargs = {"device": self.device, "dtype": dtype}
            rtol = 1e-5 if dtype == torch.float else 1e-10
            for m, n in sizes.items():
                ref_point = torch.full((m,), -0.1, **tkwargs)
                Y = _random_points(n, m, ties, generator, **tkwargs)
                volume = Hypervolume(ref_point).compute(Y)
                expected = DominatedPartitioning(
                    ref_point=ref_point, Y=Y
                ).compute_hypervolume()
                self.assertAlmostEqual(
                    volume, expected.item(), delta=rtol * expected.item()
                )

    def test_hypervolume_ties(self):
        # Points that share coordinate values. The previous implementation
        # returned 30.0 and 102.0 for these.
        for dtype in (torch.float, torch.double):
            tkwargs = {"device": self.device, "dtype": dtype}
            Y = torch.tensor(
                [[3.0, 2.0, 2.0, 1.0], [3.0, 2.0, 3.0, 1.0], [3.0, 2.0, 3.0, 2.0]],
                **tkwargs,
            )
            hv = Hypervolume(torch.zeros(4, **tkwargs))
            # the last point dominates the other two
            self.assertEqual(hv.compute(Y), 36.0)
            Y = torch.tensor(
                [
                    [2.0, 2.0, 3.0, 3.0, 1.0],
                    [2.0, 2.0, 3.0, 3.0, 3.0],
                    [1.0, 3.0, 2.0, 3.0, 1.0],
                ],
                **tkwargs,
            )
            hv = Hypervolume(torch.zeros(5, **tkwargs))
            self.assertEqual(hv.compute(Y), 114.0)

    def test_hypervolume_edge_cases(self):
        for dtype, m in product((torch.float, torch.double), (1, 2, 3, 4, 5)):
            tkwargs = {"device": self.device, "dtype": dtype}
            ref_point = torch.linspace(-1.0, 0.5, m, **tkwargs)
            hv = Hypervolume(ref_point)
            # empty input
            self.assertEqual(hv.compute(torch.empty(0, m, **tkwargs)), 0.0)
            # no point dominates the reference point
            Y = ref_point + torch.tensor([[-1.0], [1.0]], **tkwargs)
            Y[1, -1] = ref_point[-1] - 1.0
            self.assertEqual(hv.compute(Y), 0.0)
            # single point, alone and with duplicates and dominated points
            point = ref_point + torch.arange(1, m + 1, **tkwargs)
            expected = float(torch.arange(1, m + 1).prod())
            self.assertEqual(hv.compute(point.unsqueeze(0)), expected)
            Y = torch.stack([point, point, (point + ref_point) / 2, point])
            self.assertEqual(hv.compute(Y), expected)
            # points on the boundary of the reference box add no volume
            boundary = point.repeat(m, 1)
            boundary[torch.arange(m), torch.arange(m)] = ref_point
            self.assertEqual(hv.compute(torch.cat([boundary, Y])), expected)
            # inputs that require gradients
            Y = Y.clone().requires_grad_(True)
            self.assertEqual(hv.compute(Y), expected)

    def test_hypervolume_infinite(self):
        inf = float("inf")
        for dtype in (torch.float, torch.double):
            tkwargs = {"device": self.device, "dtype": dtype}
            # zero-height strips next to an infinite point add no volume
            hv = Hypervolume(torch.zeros(2, **tkwargs))
            Y = torch.tensor([[2.0, inf], [1.0, 1.0]], **tkwargs)
            self.assertEqual(hv.compute(Y[:1]), inf)
            self.assertEqual(hv.compute(Y), inf)
            Y = torch.tensor([[inf, 2.0], [inf, 1.0], [1.0, 3.0]], **tkwargs)
            self.assertEqual(hv.compute(Y), inf)
            for m in (1, 2, 3, 4, 5):
                ref_point = torch.linspace(-1.0, 0.5, m, **tkwargs)
                hv = Hypervolume(ref_point)
                Y = ref_point + torch.tensor([[1.0], [2.0], [0.5]], **tkwargs)
                Y[0, -1] += 1.0
                expected = hv.compute(Y)
                self.assertLess(expected, inf)
                for i in range(m):
                    point = ref_point + 1.0
                    point[i] = inf
                    Y_inf = torch.cat([Y, point.unsqueeze(0), Y])
                    self.assertEqual(hv.compute(Y_inf), inf)
                    if m > 1:
                        # an infinite point on the boundary of the reference box
                        # has zero volume
                        point[i - 1] = ref_point[i - 1]
                        Y_inf = torch.cat([Y, point.unsqueeze(0), Y])
                        self.assertAlmostEqual(
                            hv.compute(Y_inf), expected, delta=1e-6 * expected
                        )

    def test_hypervolume_overflow(self):
        tkwargs = {"device": self.device, "dtype": torch.double}
        hv = Hypervolume(torch.zeros(4, **tkwargs))
        Y = torch.tensor(
            [[1e104, 1e104, 1e104, 1.0], [2e104, 1e104, 1e104, 0.5]], **tkwargs
        )
        self.assertEqual(hv.compute(Y), float("inf"))

        # The slice volumes still overflow, but the total volume fits in a float.
        Y[:, -1] *= 1e-12
        self.assertAlmostEqual(hv.compute(Y) / 1.5e300, 1.0, places=14)

    def test_hypervolume_keeps_slice_front(self):
        # The front of each slice is kept between slices and updated with the
        # new point, rather than recomputed from scratch for every slice. On
        # these inputs, recomputing it calls ``_hypervolume_sweep`` about 1.2
        # million times.
        n, m = 40, 8
        tkwargs = {"device": self.device, "dtype": torch.double}
        hv = Hypervolume(torch.zeros(m, **tkwargs))
        i = torch.arange(n, **tkwargs)
        a, b = (i + 1) / n, (n - i) / n
        inputs = [
            # the first objective increases, all the others decrease
            torch.stack([a] + [b] * (m - 1), dim=-1),
            # the last objective decreases, all the others increase
            torch.stack([b] + [a] * (m - 2) + [b], dim=-1),
        ]
        for Y in inputs:
            with mock.patch(
                "botorch.utils.multi_objective.hypervolume._hypervolume_sweep",
                wraps=_hypervolume_sweep,
            ) as mock_sweep:
                volume = hv.compute(Y)
            self.assertLessEqual(mock_sweep.call_count, n * n)
            expected = _legacy_hypervolume(hv.ref_point, Y)
            self.assertAlmostEqual(volume, expected, delta=1e-12 * expected)
        # closed form for the first input
        expected = sum((b ** (m - 1)).tolist()) / n
        self.assertAlmostEqual(hv.compute(inputs[0]), expected, delta=1e-12 * expected)


class TestGetReferencePoint(BotorchTestCase):
    def test_singleton_max_ref_point(self) -> None:
        for dtype in (torch.float, torch.double):
            tkwargs = {"device": self.device, "dtype": dtype}
            Y = torch.tensor([[10.0, 1.0, -1.0]], **tkwargs)
            max_ref_point = torch.tensor([2.0, 3.0, float("nan")], **tkwargs)
            expected = torch.tensor([1.0, 0.9, -1.1], **tkwargs)
            # Only the first objective exceeds its bound. Test with and without
            # an additional objective that has no bound.
            for m, scale_max_ref_point in product((2, 3), (False, True)):
                ref_point = infer_reference_point(
                    pareto_Y=Y[:, :m],
                    max_ref_point=max_ref_point[:m],
                    scale_max_ref_point=scale_max_ref_point,
                )
                self.assertAllClose(ref_point, expected[:m])

    def test_infer_reference_point(self):
        tkwargs = {"device": self.device}
        for dtype in (torch.float, torch.double):
            tkwargs["dtype"] = dtype
            Y = torch.tensor(
                [
                    [-13.9599, -24.0326],
                    [-19.6755, -11.4721],
                    [-18.7742, -11.9193],
                    [-16.6614, -12.3283],
                    [-17.7663, -11.9941],
                    [-17.4367, -12.2948],
                    [-19.4244, -11.9158],
                    [-14.0806, -22.0004],
                ],
                **tkwargs,
            )

            # test empty pareto_Y and no max_ref_point
            with self.assertRaises(BotorchError):
                infer_reference_point(pareto_Y=Y[:0])

            # test max_ref_point does not change when there exists a better Y point
            max_ref_point = Y.min(dim=0).values
            ref_point = infer_reference_point(max_ref_point=max_ref_point, pareto_Y=Y)
            self.assertTrue(torch.equal(max_ref_point, ref_point))
            # test scale_max_ref_point
            ref_point = infer_reference_point(
                max_ref_point=max_ref_point, pareto_Y=Y, scale_max_ref_point=True
            )
            better_than_ref = (Y > max_ref_point).all(dim=-1)
            Y_better_than_ref = Y[better_than_ref]
            ideal_better_than_ref = Y_better_than_ref.max(dim=0).values
            self.assertTrue(
                torch.equal(
                    max_ref_point - 0.1 * (ideal_better_than_ref - max_ref_point),
                    ref_point,
                )
            )
            # test case when there does not exist a better Y point
            max_ref_point = torch.tensor([-2.2, -2.3], **tkwargs)
            ref_point = infer_reference_point(max_ref_point=max_ref_point, pareto_Y=Y)
            self.assertTrue((ref_point < Y).all(dim=-1).any())
            nadir = Y.min(dim=0).values
            ideal = Y.max(dim=0).values
            expected_ref_point = nadir - 0.1 * (ideal - nadir)
            self.assertAllClose(ref_point, expected_ref_point)
            # test with scale
            expected_ref_point = nadir - 0.2 * (ideal - nadir)
            ref_point = infer_reference_point(
                max_ref_point=max_ref_point, pareto_Y=Y, scale=0.2
            )
            self.assertAllClose(ref_point, expected_ref_point)

            # test case when one objective is better than max_ref_point, and
            # one objective is worse
            max_ref_point = torch.tensor([-2.2, -12.1], **tkwargs)
            expected_ref_point = nadir - 0.1 * (ideal - nadir)
            expected_ref_point = torch.min(expected_ref_point, max_ref_point)
            ref_point = infer_reference_point(max_ref_point=max_ref_point, pareto_Y=Y)
            self.assertTrue(torch.equal(expected_ref_point, ref_point))
            # test case when one objective is better than max_ref_point, and
            # one objective is worse with scale_max_ref_point
            ref_point = infer_reference_point(
                max_ref_point=max_ref_point, pareto_Y=Y, scale_max_ref_point=True
            )
            nadir2 = torch.min(nadir, max_ref_point)
            expected_ref_point = nadir2 - 0.1 * (ideal - nadir2)
            self.assertTrue(torch.equal(expected_ref_point, ref_point))

            # test case when size of pareto_Y is 0
            ref_point = infer_reference_point(
                max_ref_point=max_ref_point, pareto_Y=Y[:0]
            )
            self.assertTrue(torch.equal(max_ref_point, ref_point))
            # test case when size of pareto_Y is 0 with scale_max_ref_point
            ref_point = infer_reference_point(
                max_ref_point=max_ref_point,
                pareto_Y=Y[:0],
                scale_max_ref_point=True,
                scale=0.2,
            )
            self.assertTrue(
                torch.equal(max_ref_point - 0.2 * max_ref_point.abs(), ref_point)
            )
            # test case when size of pareto_Y is 1
            ref_point = infer_reference_point(
                max_ref_point=max_ref_point, pareto_Y=Y[:1]
            )
            expected_ref_point = Y[0] - 0.1 * Y[0].abs()
            self.assertTrue(torch.equal(expected_ref_point, ref_point))
            # test case when size of pareto_Y is 1 with scale parameter
            ref_point = infer_reference_point(
                max_ref_point=max_ref_point, pareto_Y=Y[:1], scale=0.2
            )
            expected_ref_point = Y[0] - 0.2 * Y[0].abs()
            self.assertTrue(torch.equal(expected_ref_point, ref_point))

            # test no max_ref_point specified
            expected_ref_point = nadir - 0.2 * (ideal - nadir)
            ref_point = infer_reference_point(pareto_Y=Y, scale=0.2)
            self.assertAllClose(ref_point, expected_ref_point)
            ref_point = infer_reference_point(pareto_Y=Y)
            expected_ref_point = nadir - 0.1 * (ideal - nadir)
            self.assertAllClose(ref_point, expected_ref_point)

            # Test all NaN max_ref_point.
            ref_point = infer_reference_point(
                pareto_Y=Y,
                max_ref_point=torch.tensor([float("nan"), float("nan")], **tkwargs),
            )
            self.assertAllClose(ref_point, expected_ref_point)
            # Test partial NaN, partial worse than nadir.
            expected_ref_point = nadir.clone()
            expected_ref_point[1] = -1e5
            ref_point = infer_reference_point(
                pareto_Y=Y,
                max_ref_point=torch.tensor([float("nan"), -1e5], **tkwargs),
                scale=0.0,
            )
            self.assertAllClose(ref_point, expected_ref_point)
            # Test partial NaN, partial better than nadir.
            expected_ref_point = nadir
            ref_point = infer_reference_point(
                pareto_Y=Y,
                max_ref_point=torch.tensor([float("nan"), 1e5], **tkwargs),
                scale=0.0,
            )
            self.assertAllClose(ref_point, expected_ref_point)
            # Test partial NaN, partial worse than nadir with scale_max_ref_point.
            expected_ref_point[1] = -1e5
            expected_ref_point = expected_ref_point - 0.2 * (ideal - expected_ref_point)
            ref_point = infer_reference_point(
                pareto_Y=Y,
                max_ref_point=torch.tensor([float("nan"), -1e5], **tkwargs),
                scale=0.2,
                scale_max_ref_point=True,
            )
            self.assertAllClose(ref_point, expected_ref_point)
            # Test with single point in Pareto_Y, worse than ref point.
            ref_point = infer_reference_point(
                pareto_Y=Y[:1],
                max_ref_point=torch.tensor([float("nan"), 1e5], **tkwargs),
            )
            expected_ref_point = Y[0] - 0.1 * Y[0].abs()
            self.assertTrue(torch.equal(expected_ref_point, ref_point))
            # Test with single point in Pareto_Y, better than ref point.
            ref_point = infer_reference_point(
                pareto_Y=Y[:1],
                max_ref_point=torch.tensor([float("nan"), -1e5], **tkwargs),
                scale_max_ref_point=True,
            )
            expected_ref_point[1] = -1e5 - 0.1 * Y[0, 1].abs()
            self.assertTrue(torch.equal(expected_ref_point, ref_point))
            # Empty pareto_Y with nan ref point.
            with self.assertRaisesRegex(BotorchError, "ref point includes NaN"):
                ref_point = infer_reference_point(
                    pareto_Y=Y[:0],
                    max_ref_point=torch.tensor([float("nan"), -1e5], **tkwargs),
                )


class TestGetHypervolumeMaximizingSubset(BotorchTestCase):
    def test_get_hypervolume_maximizing_subset(self) -> None:
        # test invalid shapes
        ref_point = torch.torch.zeros(2)
        for invalid_y in (torch.zeros(2), torch.zeros(1, 1, 2)):
            with self.assertRaisesRegex(
                NotImplementedError,
                r"Only two dimensions are supported \(no additional\) batch dims.",
            ):
                get_hypervolume_maximizing_subset(n=1, Y=invalid_y, ref_point=ref_point)
            # test n > Y.shape[0]
            with self.assertRaisesRegex(
                ValueError,
                r"Y has fewer points \(1\) than the requested subset size \(2\).",
            ):
                get_hypervolume_maximizing_subset(
                    n=2, Y=torch.zeros(1, 2), ref_point=ref_point
                )
        for dtype in (torch.float, torch.double):
            Y = torch.tensor(
                [
                    [-13.9599, -24.0326],
                    [-19.6755, -11.4721],
                    [-18.7742, -11.9193],
                    [-16.6614, -12.3283],
                    [-17.7663, -11.9941],
                    [-17.4367, -12.2948],
                    [-19.4244, -11.9158],
                    [-14.0806, -22.0004],
                ],
                dtype=dtype,
                device=self.device,
            )
            ref_point = torch.tensor([-20.0, -20.0], dtype=dtype, device=self.device)

            Y_subset, idcs = get_hypervolume_maximizing_subset(
                n=3, Y=Y, ref_point=ref_point
            )
            self.assertTrue(torch.equal(Y_subset, Y[idcs]))
            self.assertTrue(
                torch.equal(
                    idcs, torch.tensor([3, 4, 1], dtype=torch.long, device=self.device)
                )
            )
            # test without ``n`` pareto optimal points
            Y = torch.tensor(
                [[-5.0, -5.0], [-10.0, -10.0]],
                dtype=dtype,
                device=self.device,
            )
            Y_subset, idcs = get_hypervolume_maximizing_subset(
                n=2, Y=Y, ref_point=ref_point
            )
            self.assertTrue(torch.equal(Y_subset, Y))
            self.assertTrue(
                torch.equal(
                    idcs, torch.tensor([0, 1], dtype=torch.long, device=self.device)
                )
            )
