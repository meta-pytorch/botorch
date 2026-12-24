#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
from botorch import settings
from botorch.acquisition.acquisition import (
    AcquisitionFunction,
    MCSamplerMixin,
    MultiModelAcquisitionFunction,
    OneShotAcquisitionFunction,
)
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.acquisition.multi_objective.logei import (
    qLogNoisyExpectedHypervolumeImprovement,
)
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.model import ModelDict
from botorch.sampling.normal import IIDNormalSampler
from botorch.sampling.stochastic_samplers import StochasticSampler
from botorch.utils.testing import BotorchTestCase, MockModel, MockPosterior


class DummyMCAcqf(AcquisitionFunction, MCSamplerMixin):
    def __init__(self, model, sampler):
        r"""Dummy acqf for testing MCSamplerMixin."""
        super().__init__(model)
        MCSamplerMixin.__init__(self, sampler)

    def forward(self, X):
        raise NotImplementedError


class DummyMultiModelAcqf(MultiModelAcquisitionFunction):
    def forward(self, X):
        raise NotImplementedError


class TestAcquisitionFunction(BotorchTestCase):
    def test_abstract_raises(self):
        with self.assertRaises(TypeError):
            AcquisitionFunction()


class TestOneShotAcquisitionFunction(BotorchTestCase):
    def test_abstract_raises(self):
        with self.assertRaises(TypeError):
            OneShotAcquisitionFunction()


class TestMCSamplerMixin(BotorchTestCase):
    def test_mc_sampler_mixin(self):
        mm = MockModel(MockPosterior(samples=torch.rand(1, 2)))
        acqf = DummyMCAcqf(model=mm, sampler=None)
        self.assertIsNone(acqf.sampler)
        samples = acqf.get_posterior_samples(mm._posterior)
        self.assertEqual(samples.shape, torch.Size([512, 1, 2]))
        self.assertIsInstance(acqf.sampler, StochasticSampler)
        sampler = IIDNormalSampler(sample_shape=torch.Size([2]))
        acqf.sampler = sampler
        self.assertIs(acqf.sampler, sampler)

    def test_default_sample_shape_setting(self):
        mm = MockModel(MockPosterior(samples=torch.rand(1, 2)))
        acqf_before = DummyMCAcqf(model=mm, sampler=None)
        sampler = IIDNormalSampler(sample_shape=torch.Size([2]))
        with settings.default_sample_shape([3, 4]):
            acqf = DummyMCAcqf(model=mm, sampler=None)
            acqf_with_sampler = DummyMCAcqf(model=mm, sampler=sampler)
            self.assertEqual(acqf_before.sample_shape, torch.Size([512]))
        # The value is read at construction, so it is used outside of the context.
        self.assertEqual(acqf.sample_shape, torch.Size([3, 4]))
        samples = acqf.get_posterior_samples(mm._posterior)
        self.assertEqual(samples.shape, torch.Size([3, 4, 1, 2]))
        self.assertEqual(acqf.sampler.sample_shape, torch.Size([3, 4]))
        self.assertEqual(acqf_with_sampler.sample_shape, torch.Size([2]))
        # The class default is not modified.
        self.assertEqual(
            DummyMCAcqf(model=mm, sampler=None).sample_shape, torch.Size([512])
        )

    def test_default_sample_shape_setting_with_noisy_acqfs(self):
        # These acquisition functions sample from the posterior in the constructor.
        X = torch.rand(4, 2, dtype=torch.double)
        soo_model = SingleTaskGP(X, X.sum(dim=-1, keepdim=True))
        moo_model = SingleTaskGP(X, X)
        with settings.default_sample_shape(torch.Size([5])):
            acqfs = [
                qLogNoisyExpectedImprovement(soo_model, X_baseline=X),
                qLogNoisyExpectedHypervolumeImprovement(
                    moo_model, ref_point=[0.0, 0.0], X_baseline=X
                ),
            ]
        for acqf in acqfs:
            self.assertEqual(acqf.sampler.sample_shape, torch.Size([5]))
            self.assertEqual(acqf(X[:1]).shape, torch.Size([1]))


class TestMultiModelAcquisitionFunction(BotorchTestCase):
    def test_multi_model_acquisition_function(self):
        model_dict = ModelDict(
            m1=MockModel(MockPosterior()),
            m2=MockModel(MockPosterior()),
        )
        with self.assertRaises(TypeError):
            MultiModelAcquisitionFunction(model_dict=model_dict)
        acqf = DummyMultiModelAcqf(model_dict=model_dict)
        self.assertIs(acqf.model_dict, model_dict)
