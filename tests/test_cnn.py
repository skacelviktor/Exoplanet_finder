"""Tests for exoplanet_finder.model.cnn (run on the CPU)."""

import pytest
import torch
from torch import nn

from exoplanet_finder.model.cnn import (
    CONV_DROPOUT,
    DENSE_DROPOUT,
    N_CHANNELS,
    N_EXTRA,
    ExoplanetCNN,
)

N_BINS = 100


def batch(size, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x_seq = torch.randn(size, N_CHANNELS, N_BINS, generator=generator)
    x_extra = torch.randn(size, N_EXTRA, generator=generator)
    return x_seq, x_extra


@pytest.fixture
def model():
    torch.manual_seed(0)
    return ExoplanetCNN()


@pytest.mark.parametrize("size", [1, 7, 32])
def test_returns_one_logit_per_koi(model, size):
    # Arrange
    model.eval()

    # Act
    out = model(*batch(size))

    # Assert
    assert out.shape == (size,)


def test_has_tens_of_thousands_of_weights(model):
    # The planned architecture has about 50,000.
    n_weights = sum(p.numel() for p in model.parameters())
    assert 40_000 < n_weights < 70_000


def test_extra_inputs_reach_the_classifier(model):
    # Arrange
    model.eval()
    x_seq, x_extra = batch(4)

    # Act
    with torch.no_grad():
        before = model(x_seq, x_extra)
        after = model(x_seq, x_extra + 1.0)

    # Assert
    assert not torch.allclose(before, after)


def test_every_weight_gets_a_gradient(model):
    # Arrange
    model.train()
    x_seq, x_extra = batch(8)

    # Act
    model(x_seq, x_extra).sum().backward()

    # Assert: nothing is disconnected from the output.
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.abs().sum() > 0, name


def test_evaluation_mode_is_repeatable_and_training_mode_uses_dropout(model):
    # Arrange
    x_seq, x_extra = batch(16)

    # Act
    model.eval()
    with torch.no_grad():
        eval_1, eval_2 = model(x_seq, x_extra), model(x_seq, x_extra)
    model.train()
    with torch.no_grad():
        train_1, train_2 = model(x_seq, x_extra), model(x_seq, x_extra)

    # Assert
    assert torch.equal(eval_1, eval_2)
    assert not torch.allclose(train_1, train_2)


def test_each_batchnorm_in_the_conv_blocks_is_followed_by_channel_dropout(model):
    # Arrange
    layers = list(model.conv)

    # Act: the layer right after each BatchNorm.
    after_batchnorm = [nxt for layer, nxt in zip(layers, layers[1:]) if isinstance(layer, nn.BatchNorm1d)]

    # Assert
    assert CONV_DROPOUT == pytest.approx(0.2)
    assert len(after_batchnorm) == 4
    for layer in after_batchnorm:
        assert isinstance(layer, nn.Dropout1d)
        assert layer.p == pytest.approx(CONV_DROPOUT)


def test_dropout_rates_come_from_the_arguments_and_add_no_weights():
    # Act
    model = ExoplanetCNN(conv_dropout=0.1, dense_dropout=0.4)

    # Assert
    channel_rates = [m.p for m in model.modules() if isinstance(m, nn.Dropout1d)]
    dense_rates = [m.p for m in model.modules() if isinstance(m, nn.Dropout)]
    assert channel_rates == [pytest.approx(0.1)] * 4
    assert dense_rates == [pytest.approx(0.4)] * 2
    assert DENSE_DROPOUT == pytest.approx(0.3)
    n_weights = sum(p.numel() for p in model.parameters())
    assert n_weights == sum(p.numel() for p in ExoplanetCNN().parameters())


def test_rates_of_zero_leave_no_randomness_in_training_mode():
    # Arrange
    torch.manual_seed(0)
    model = ExoplanetCNN(conv_dropout=0.0, dense_dropout=0.0).train()
    x_seq, x_extra = batch(16)

    # Act
    with torch.no_grad():
        first, second = model(x_seq, x_extra), model(x_seq, x_extra)

    # Assert
    assert torch.equal(first, second)


@pytest.mark.parametrize("value", [0.0, 20.0, -20.0])
def test_outputs_stay_finite_for_extreme_inputs(model, value):
    # Arrange
    model.eval()
    x_seq = torch.full((2, N_CHANNELS, N_BINS), value)
    x_extra = torch.full((2, N_EXTRA), value)

    # Act
    with torch.no_grad():
        out = model(x_seq, x_extra)

    # Assert
    assert torch.isfinite(out).all()
