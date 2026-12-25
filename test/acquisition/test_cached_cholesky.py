#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import warnings
from functools import partial
from unittest import mock

import torch
from botorch.acquisition.cached_cholesky import (
    CachedCholeskyMCSamplerMixin,
    supports_cache_root,
)
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.acquisition.monte_carlo import MCAcquisitionFunction
from botorch.acquisition.multi_objective.logei import (
    qLogNoisyExpectedHypervolumeImprovement,
)
from botorch.acquisition.objective import (
    GenericMCObjective,
    LinearMCObjective,
    MCAcquisitionObjective,
)
from botorch.exceptions.warnings import BotorchWarning
from botorch.models import SingleTaskGP, SingleTaskVariationalGP
from botorch.models.deterministic import GenericDeterministicModel
from botorch.models.empirical_gps import (
    MultiOutputEmpiricalOneDimensionalGP,
    MultiTaskEmpiricalOneDimensionalGP,
)
from botorch.models.fully_bayesian import FullyBayesianLinearSingleTaskGP
from botorch.models.higher_order_gp import HigherOrderGP
from botorch.models.latent_kronecker_gp import LatentKroneckerGP
from botorch.models.model import Model, ModelList
from botorch.models.model_list_gp_regression import ModelListGP
from botorch.models.multitask import KroneckerMultiTaskGP, MultiTaskGP
from botorch.models.transforms.outcome import ChainedOutcomeTransform, Log, Standardize
from botorch.sampling.normal import IIDNormalSampler, MCSampler
from botorch.utils.low_rank import extract_batch_covar
from botorch.utils.testing import BotorchTestCase, MockModel, MockPosterior
from linear_operator.utils.errors import NanError, NotPSDError

CHOLESKY_PATH = "linear_operator.operators._linear_operator.psd_safe_cholesky"
EXTRACT_BATCH_COVAR_PATH = "botorch.acquisition.cached_cholesky.extract_batch_covar"


class DummyCachedCholeskyAcqf(MCAcquisitionFunction, CachedCholeskyMCSamplerMixin):
    def __init__(
        self,
        model: Model,
        objective: MCAcquisitionObjective | None = None,
        sampler: MCSampler | None = None,
        cache_root: bool | None = None,
    ):
        """A dummy cached cholesky acquisition function."""
        MCAcquisitionFunction.__init__(self, model=model, objective=objective)
        CachedCholeskyMCSamplerMixin.__init__(
            self, model=model, sampler=sampler, cache_root=cache_root
        )

    def forward(self, X):
        return X


class TestCachedCholeskyMCSamplerMixin(BotorchTestCase):
    def test_init(self):
        mean = torch.zeros(1, 1)
        variance = torch.ones(1, 1)
        mm = MockModel(MockPosterior(mean=mean, variance=variance))
        # basic test w/ invalid model.
        sampler = IIDNormalSampler(sample_shape=torch.Size([1]))

        # Test None default with unsupported model - should disable caching
        acqf = DummyCachedCholeskyAcqf(model=mm, sampler=sampler)
        self.assertFalse(acqf._cache_root)
        # Test explicit True with unsupported model - should warn and disable
        with self.assertWarnsRegex(RuntimeWarning, "cache_root"):
            acqf = DummyCachedCholeskyAcqf(model=mm, sampler=sampler, cache_root=True)
        self.assertFalse(acqf._cache_root)  # gets turned to False
        # Unsupported outcome transform.
        stgp = SingleTaskGP(
            torch.zeros(1, 1), torch.zeros(1, 1), outcome_transform=Log()
        )
        with self.assertWarnsRegex(RuntimeWarning, "cache_root"):
            acqf = DummyCachedCholeskyAcqf(model=stgp, cache_root=True)
        self.assertFalse(acqf._cache_root)
        # ModelList is not supported.
        model_list = ModelList(SingleTaskGP(torch.zeros(1, 1), torch.zeros(1, 1)))
        with self.assertWarnsRegex(RuntimeWarning, "cache_root"):
            acqf = DummyCachedCholeskyAcqf(model=model_list, cache_root=True)
        self.assertFalse(acqf._cache_root)

        # basic test w/ supported model.
        stgp = SingleTaskGP(torch.zeros(1, 1), torch.zeros(1, 1))
        # Test None default with supported model - should auto-enable caching
        acqf = DummyCachedCholeskyAcqf(model=stgp, sampler=sampler)
        self.assertTrue(acqf._cache_root)
        self.assertEqual(acqf.sampler, sampler)
        # Test explicit True with supported model
        acqf = DummyCachedCholeskyAcqf(model=stgp, sampler=sampler, cache_root=True)
        self.assertTrue(acqf._cache_root)
        self.assertEqual(acqf.sampler, sampler)

        # test the base_samples are set to None
        self.assertIsNone(acqf.sampler.base_samples)
        # test model that uses matheron's rule and sampler.batch_range != (0, -1)
        hogp = HigherOrderGP(torch.zeros(1, 1), torch.zeros(1, 1, 1)).eval()
        with self.assertWarnsRegex(RuntimeWarning, "cache_root"):
            acqf = DummyCachedCholeskyAcqf(model=hogp, sampler=sampler, cache_root=True)
        self.assertFalse(acqf._cache_root)

        # test deterministic model
        model = GenericDeterministicModel(f=lambda X: X)
        with self.assertWarnsRegex(RuntimeWarning, "cache_root"):
            acqf = DummyCachedCholeskyAcqf(
                model=model, sampler=sampler, cache_root=True
            )
        self.assertFalse(acqf._cache_root)

    def test_cache_root_decomposition(self):
        tkwargs = {"device": self.device}
        for dtype in (torch.float, torch.double):
            with self.subTest(dtype=dtype):
                tkwargs["dtype"] = dtype
                # test mt-mvn
                train_x = torch.rand(2, 1, **tkwargs)
                train_y = torch.rand(2, 2, **tkwargs)
                test_x = torch.rand(2, 1, **tkwargs)
                model = SingleTaskGP(train_x, train_y)
                sampler = IIDNormalSampler(sample_shape=torch.Size([1]))
                with torch.no_grad():
                    posterior = model.posterior(test_x)
                acqf = DummyCachedCholeskyAcqf(
                    model=model,
                    sampler=sampler,
                    objective=GenericMCObjective(lambda Y, _: Y[..., 0]),
                )
                baseline_L = torch.eye(2, **tkwargs)
                with mock.patch(
                    EXTRACT_BATCH_COVAR_PATH, wraps=extract_batch_covar
                ) as mock_extract_batch_covar:
                    with mock.patch(
                        CHOLESKY_PATH, return_value=baseline_L
                    ) as mock_cholesky:
                        baseline_L_acqf = acqf._compute_root_decomposition(
                            posterior=posterior
                        )
                        mock_extract_batch_covar.assert_called_once_with(
                            posterior.distribution
                        )
                        mock_cholesky.assert_called_once()
                # test mvn
                model = SingleTaskGP(train_x, train_y[:, :1])
                with torch.no_grad():
                    posterior = model.posterior(test_x)
                with mock.patch(EXTRACT_BATCH_COVAR_PATH) as mock_extract_batch_covar:
                    with mock.patch(
                        CHOLESKY_PATH, return_value=baseline_L
                    ) as mock_cholesky:
                        baseline_L_acqf = acqf._compute_root_decomposition(
                            posterior=posterior
                        )
                        mock_extract_batch_covar.assert_not_called()
                        mock_cholesky.assert_called_once()
                self.assertTrue(torch.equal(baseline_L_acqf, baseline_L))

    def test_supports_cache_root_opt_out(self):
        """Test that models can opt out of cache_root via _supports_cache_root.

        Models with low-rank kernels (e.g., SphericalLinearSingleTaskGP using
        LinearPredictionStrategy) are incompatible with cache_root because
        base_samples are generated for rank r < n. These models set
        _supports_cache_root = False so that cache_root is automatically
        disabled.
        """
        tkwargs = {"device": self.device}
        for dtype in (torch.float, torch.double):
            with self.subTest(dtype=dtype):
                tkwargs["dtype"] = dtype

                # Standard models support cache_root by default
                stgp = SingleTaskGP(
                    torch.zeros(2, 1, **tkwargs), torch.zeros(2, 1, **tkwargs)
                )
                self.assertTrue(supports_cache_root(stgp))

                # Models with _supports_cache_root = False do not
                stgp._supports_cache_root = False
                self.assertFalse(supports_cache_root(stgp))

                # This propagates through ModelListGP
                stgp2 = SingleTaskGP(
                    torch.zeros(2, 1, **tkwargs), torch.zeros(2, 1, **tkwargs)
                )
                stgp2._supports_cache_root = False
                model_list = ModelListGP(stgp2)
                self.assertFalse(supports_cache_root(model_list))

                # CachedCholeskyMCSamplerMixin respects the opt-out
                sampler = IIDNormalSampler(sample_shape=torch.Size([2]))
                acqf = DummyCachedCholeskyAcqf(
                    model=stgp,
                    sampler=sampler,
                )
                self.assertFalse(acqf._cache_root)

                # Explicitly passing cache_root=True warns and gets disabled
                with self.assertWarnsRegex(RuntimeWarning, "cache_root"):
                    acqf = DummyCachedCholeskyAcqf(
                        model=stgp,
                        sampler=sampler,
                        cache_root=True,
                    )
                self.assertFalse(acqf._cache_root)

    def test_unsupported_models_have_supports_cache_root_false(self):
        """Test that MultiTaskGP, KroneckerMultiTaskGP, HigherOrderGP,
        MultiTaskEmpiricalOneDimensionalGP, MultiOutputEmpiricalOneDimensionalGP,
        and LatentKroneckerGP set _supports_cache_root = False as a class
        attribute."""
        # Check the class attribute directly
        self.assertFalse(MultiTaskGP._supports_cache_root)
        self.assertFalse(KroneckerMultiTaskGP._supports_cache_root)
        self.assertFalse(HigherOrderGP._supports_cache_root)
        self.assertFalse(MultiTaskEmpiricalOneDimensionalGP._supports_cache_root)
        self.assertFalse(MultiOutputEmpiricalOneDimensionalGP._supports_cache_root)
        self.assertFalse(LatentKroneckerGP._supports_cache_root)

        # Check that instances also have the attribute set to False
        tkwargs = {"device": self.device, "dtype": torch.double}

        # MultiTaskGP
        train_X = torch.cat(
            [torch.rand(5, 1, **tkwargs), torch.zeros(5, 1, **tkwargs)], dim=-1
        )
        train_Y = torch.rand(5, 1, **tkwargs)
        mtgp = MultiTaskGP(train_X, train_Y, task_feature=-1)
        self.assertFalse(mtgp._supports_cache_root)
        self.assertFalse(supports_cache_root(mtgp))

        # KroneckerMultiTaskGP
        train_X = torch.rand(5, 2, **tkwargs)
        train_Y = torch.rand(5, 2, **tkwargs)
        kmtgp = KroneckerMultiTaskGP(train_X, train_Y)
        self.assertFalse(kmtgp._supports_cache_root)
        self.assertFalse(supports_cache_root(kmtgp))

        # HigherOrderGP
        train_X = torch.rand(5, 2, **tkwargs)
        train_Y = torch.rand(5, 1, 1, **tkwargs)
        hogp = HigherOrderGP(train_X, train_Y)
        self.assertFalse(hogp._supports_cache_root)
        self.assertFalse(supports_cache_root(hogp))

    def test_noisy_improvement_with_default_cache_root(self):
        tkwargs = {"device": self.device, "dtype": torch.double}
        X = torch.linspace(0, 1, 8, **tkwargs).unsqueeze(-1)
        curves = torch.rand(10, 8, 2, **tkwargs)
        long_X = torch.cat([X, torch.arange(8, **tkwargs).view(-1, 1) % 2], dim=-1)
        linear_gp, chained_gp, standardized_gp = (
            FullyBayesianLinearSingleTaskGP(
                X, torch.rand(8, 1, **tkwargs), outcome_transform=transform
            )
            for transform in (
                None,
                ChainedOutcomeTransform(),
                ChainedOutcomeTransform(standardize=Standardize(m=1)),
            )
        )
        for model in (linear_gp, chained_gp, standardized_gp):
            model.load_mcmc_samples(
                model.pyro_model.get_dummy_mcmc_samples(num_mcmc_samples=3, **tkwargs)
            )
        variational_gp = SingleTaskVariationalGP(X, torch.rand(8, 1, **tkwargs))
        multioutput_variational_gp = SingleTaskVariationalGP(
            X, torch.rand(8, 2, **tkwargs), num_outputs=2
        )
        models = [
            MultiTaskEmpiricalOneDimensionalGP(
                train_X=long_X,
                train_Y=torch.rand(8, 1, **tkwargs),
                task_feature=-1,
                historical_Xs=[X, X],
                historical_Ys=list(curves.permute(2, 0, 1)),
            ),
            MultiOutputEmpiricalOneDimensionalGP(
                train_X=X,
                train_Y=torch.rand(8, 2, **tkwargs),
                historical_X=X,
                historical_Y=curves,
            ),
            LatentKroneckerGP(X, X[:1], torch.rand(8, 1, **tkwargs)),
            LatentKroneckerGP(X, X[:2], torch.rand(8, 2, **tkwargs)),
            variational_gp,
            multioutput_variational_gp,
            linear_gp,
            chained_gp,
            standardized_gp,
        ]
        test_X = torch.rand(3, 2, 1, **tkwargs)
        sampler = partial(IIDNormalSampler, sample_shape=torch.Size([4]), seed=0)
        for model in models:
            model.eval()
            num_outputs = model.num_outputs
            acqfs = [
                partial(
                    qLogNoisyExpectedImprovement,
                    objective=LinearMCObjective(torch.ones(num_outputs, **tkwargs)),
                )
            ]
            if num_outputs > 1:
                acqfs.append(
                    partial(
                        qLogNoisyExpectedHypervolumeImprovement,
                        ref_point=[0.0] * num_outputs,
                    )
                )
            for acqf in acqfs:
                with self.subTest(model=type(model).__name__, acqf=acqf.func.__name__):
                    kwargs = {"model": model, "X_baseline": X, "prune_baseline": False}
                    value = acqf(**kwargs, sampler=sampler())(test_X)
                    self.assertEqual(value.shape, torch.Size([3]))
                    self.assertTrue(value.isfinite().all())
        # Models whose cached path works keep using it.
        self.assertTrue(supports_cache_root(variational_gp))
        self.assertTrue(supports_cache_root(standardized_gp))
        self.assertFalse(supports_cache_root(multioutput_variational_gp))
        self.assertFalse(supports_cache_root(linear_gp))
        self.assertFalse(supports_cache_root(chained_gp))

    def test_get_f_X_samples(self):
        sample_cached_cholesky_path = (
            "botorch.acquisition.cached_cholesky.sample_cached_cholesky"
        )
        tkwargs = {"device": self.device}
        for dtype in (torch.float, torch.double):
            with self.subTest(dtype=dtype):
                tkwargs["dtype"] = dtype
                mean = torch.zeros(5, 1, **tkwargs)
                variance = torch.ones(5, 1, **tkwargs)
                mm = MockModel(
                    MockPosterior(
                        mean=mean,
                        variance=variance,
                        samples=torch.rand(5, 1, **tkwargs),
                    )
                )
                # basic test
                sampler = IIDNormalSampler(sample_shape=torch.Size([1]))

                with self.assertWarnsRegex(RuntimeWarning, "cache_root"):
                    acqf = DummyCachedCholeskyAcqf(
                        model=mm, sampler=sampler, cache_root=True
                    )
                self.assertFalse(acqf._cache_root)
                acqf._cache_root = True
                q = 3
                baseline_L = torch.eye(5 - q, **tkwargs)
                acqf._baseline_L = baseline_L
                posterior = mm.posterior(torch.rand(5, 1, **tkwargs))
                # basic test
                rv = torch.rand(1, 5, 1, **tkwargs)
                with mock.patch(
                    sample_cached_cholesky_path, return_value=rv
                ) as mock_sample_cached_cholesky:
                    samples = acqf._get_f_X_samples(posterior=posterior, q_in=q)
                    mock_sample_cached_cholesky.assert_called_once_with(
                        posterior=posterior,
                        baseline_L=acqf._baseline_L,
                        q=q,
                        base_samples=acqf.sampler.base_samples,
                        sample_shape=acqf.sampler.sample_shape,
                    )
                self.assertTrue(torch.equal(rv, samples))

                # test fall back when sampling from cached cholesky fails
                for error_cls in (NanError, NotPSDError):
                    base_samples = torch.rand(1, 5, 1, **tkwargs)
                    acqf.sampler.base_samples = base_samples
                    acqf._baseline_L = baseline_L
                    with (
                        mock.patch(
                            sample_cached_cholesky_path,
                            side_effect=error_cls,
                        ) as mock_sample_cached_cholesky,
                        warnings.catch_warnings(record=True) as ws,
                    ):
                        samples = acqf._get_f_X_samples(posterior=posterior, q_in=q)
                    mock_sample_cached_cholesky.assert_called_once_with(
                        posterior=posterior,
                        baseline_L=acqf._baseline_L,
                        q=q,
                        base_samples=base_samples,
                        sample_shape=acqf.sampler.sample_shape,
                    )
                    self.assertTrue(issubclass(ws[0].category, BotorchWarning))
                    self.assertTrue(samples.shape, torch.Size([1, q, 1]))
                # test HOGP
                hogp = HigherOrderGP(torch.zeros(2, 1), torch.zeros(2, 1, 1)).eval()
                acqf = DummyCachedCholeskyAcqf(
                    model=hogp, sampler=sampler, cache_root=True
                )
                mock_samples = torch.rand(5, 1, 1, **tkwargs)
                posterior = MockPosterior(
                    mean=mean, variance=variance, samples=mock_samples
                )
                samples = acqf._get_f_X_samples(posterior=posterior, q_in=q)
                self.assertTrue(torch.equal(samples, mock_samples[2:].unsqueeze(0)))
