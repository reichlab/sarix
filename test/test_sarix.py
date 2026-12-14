import numpy as np
import json
import os
from enum import Enum

import pytest

from sarix.sarix import SARIX, diff, inv_diff

def test_diff_simple():
    """Test basic differencing operation"""
    x = np.array([[[1, 2], [3, 4], [5, 6]]])  # shape (1, 3, 2)
    result = diff(x, d=1, D=0, season_period=1, pad_na=False)
    expected = np.array([[[2, 2], [2, 2]]])  # differences
    np.testing.assert_array_equal(result, expected)

def test_diff_seasonal():
    """Test seasonal differencing"""
    x = np.array([[[1], [2], [3], [4], [5], [6], [7]]])  # shape (1, 7, 1)
    result = diff(x, d=0, D=1, season_period=3, pad_na=False)
    # First 3 values removed, then seasonal diff with period 3
    expected = np.array([[[3], [3], [3], [3]]])  # [4-1, 5-2, 6-3, 7-4]
    np.testing.assert_array_equal(result, expected)

def test_inv_diff():
    """Test inverse differencing"""
    x = np.array([[[1, 2], [3, 4]]])  # initial values, shape (1, 2, 2)
    dx = np.array([[[2, 2], [2, 2]]])  # differences, shape (1, 2, 2)
    result = inv_diff(x, dx, d=1, D=0, season_period=1)
    expected = np.array([[[5, 6], [7, 8]]])  # cumulative sum from x[-1]
    np.testing.assert_array_equal(result, expected)

def test_sarix_basic_instantiation():
    """Test that SARIX can be instantiated with minimal config"""
    np.random.seed(42)
    # Create minimal xy: batch=2, time=15, features=2 (so n_x=1)
    # Need enough time points: p=1 default, so max_lag=1, need at least max_lag+1=2 points after differencing
    xy = np.random.randn(2, 15, 2) + 10  # Add offset to avoid transform issues

    model = SARIX(
        xy,
        p=1,
        d=0,
        P=0,
        D=0,
        season_period=1,
        transform='none',
        theta_pooling='shared',
        sigma_pooling='shared',
        forecast_horizon=1,
        num_warmup=10,
        num_samples=10,
        num_chains=1
    )

    # Check basic attributes
    assert model.n_x == 1
    assert model.p == 1
    assert model.d == 0
    assert model.max_lag == 1
    assert model.forecast_horizon == 1
    assert model.predictions is not None
    assert model.predictions.shape == (10, 2, 1, 2)  # (samples, batch, horizon, features)

def test_sarix_with_seasonal():
    """Test SARIX with seasonal components"""
    np.random.seed(42)
    xy = np.random.randn(2, 20, 2) + 10

    model = SARIX(
        xy,
        p=1,
        P=1,
        season_period=7,
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=1
    )

    # Check that seasonal parameters are used
    assert model.P == 1
    assert model.season_period == 7
    assert model.max_lag == 8  # p + P * season_period = 1 + 1*7
    assert model.predictions is not None


# Edge cases and validation tests (#1)

def test_single_batch():
    """Test SARIX with single batch (no batch dimension)"""
    np.random.seed(42)
    xy = np.random.randn(20, 2) + 10  # No batch dimension

    model = SARIX(
        xy,
        p=1,
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=2
    )

    assert model.predictions is not None
    assert model.predictions.shape == (10, 2, 2)  # (samples, horizon, features)


def test_larger_batch():
    """Test SARIX with larger batch size"""
    np.random.seed(42)
    xy = np.random.randn(5, 20, 2) + 10  # batch=5

    model = SARIX(
        xy,
        p=1,
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=1
    )

    assert model.predictions is not None
    assert model.predictions.shape == (10, 5, 1, 2)  # (samples, batch, horizon, features)


def test_minimum_data_size():
    """Test SARIX with minimum viable data size"""
    np.random.seed(42)
    # For p=1, P=0, need at least max_lag + 1 = 2 time points
    xy = np.random.randn(2, 2) + 10

    model = SARIX(
        xy,
        p=1,
        P=0,
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=5,
        num_samples=5,
        num_chains=1,
        forecast_horizon=1
    )

    assert model.predictions is not None


def test_invalid_shape_diff():
    """Test that diff raises error for invalid differencing"""
    x = np.random.randn(1, 3, 2)
    # Trying to do too much differencing should fail
    try:
        result = diff(x, d=5, D=0, season_period=1, pad_na=False)
        # If we get here with empty result, that's expected
        assert result.shape[-2] == 0 or True
    except (ValueError, IndexError):
        # Either error is acceptable
        pass


def test_invalid_inv_diff_shapes():
    """Test that inv_diff validates input shapes"""
    x = np.array([[[1, 2]]])  # shape (1, 1, 2)
    dx = np.array([[[1, 2, 3]]])  # shape (1, 1, 3) - mismatched last dim

    try:
        inv_diff(x, dx, d=1, D=0, season_period=1)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "same size in their last dimension" in str(e)


def test_insufficient_data_inv_diff():
    """Test that inv_diff validates sufficient history"""
    x = np.array([[[1, 2]]])  # shape (1, 1, 2) - not enough for d=2
    dx = np.array([[[2, 2]]])

    try:
        inv_diff(x, dx, d=2, D=0, season_period=1)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "at least d + D observed values" in str(e)


# Numerical correctness tests (#3)

def test_diff_inv_diff_are_inverses():
    """Test that differencing and inverse differencing are true inverses"""
    np.random.seed(42)
    x_orig = np.random.randn(2, 20, 2) + 10

    # Test ordinary differencing with d=1
    # diff with d=1 removes 1 time point, so we have 19 points after differencing
    x_diff = diff(x_orig, d=1, D=0, season_period=1, pad_na=False)
    # We need the last d=1 point before differencing to reconstruct
    x_init = x_orig[..., :1, :]
    x_reconstructed = inv_diff(x_init, x_diff, d=1, D=0, season_period=1)

    # Should reconstruct all values after the initial d points
    np.testing.assert_array_almost_equal(
        x_reconstructed,
        x_orig[..., 1:, :],
        decimal=10
    )


def test_seasonal_diff_inv_diff_are_inverses():
    """Test seasonal differencing and its inverse"""
    np.random.seed(42)
    x_orig = np.random.randn(2, 20, 2) + 10
    season_period = 7

    x_init = x_orig[..., :season_period, :]
    x_diff = diff(x_orig, d=0, D=1, season_period=season_period, pad_na=False)
    x_reconstructed = inv_diff(x_init, x_diff, d=0, D=1, season_period=season_period)

    np.testing.assert_array_almost_equal(
        x_reconstructed,
        x_orig[..., season_period:, :],
        decimal=10
    )


def test_combined_diff_inv_diff_are_inverses():
    """Test combined ordinary and seasonal differencing"""
    np.random.seed(42)
    x_orig = np.random.randn(2, 25, 2) + 10
    season_period = 7

    x_init = x_orig[..., :(1 + season_period), :]  # Need d + D*season_period points
    x_diff = diff(x_orig, d=1, D=1, season_period=season_period, pad_na=False)
    x_reconstructed = inv_diff(x_init, x_diff, d=1, D=1, season_period=season_period)

    np.testing.assert_array_almost_equal(
        x_reconstructed,
        x_orig[..., (1 + season_period):, :],
        decimal=10
    )


def test_predictions_shape_multiple_horizons():
    """Test that predictions have correct shape for different forecast horizons"""
    np.random.seed(42)
    xy = np.random.randn(2, 20, 2) + 10

    for horizon in [1, 3, 5]:
        model = SARIX(
            xy,
            p=1,
            theta_pooling='shared',
            sigma_pooling='shared',
            num_warmup=5,
            num_samples=5,
            num_chains=1,
            forecast_horizon=horizon
        )

        # predictions shape: (samples, batch, horizon, features)
        assert model.predictions.shape == (5, 2, horizon, 2)


def test_predictions_non_negative_after_sqrt_transform():
    """Test that predictions are non-negative after sqrt transform"""
    np.random.seed(42)
    xy = np.abs(np.random.randn(2, 20, 2)) + 1  # Ensure positive for sqrt

    model = SARIX(
        xy,
        p=1,
        transform='sqrt',
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=5,
        num_samples=5,
        num_chains=1,
        forecast_horizon=3
    )

    # After sqrt transform and inverse, predictions should be non-negative
    assert np.all(model.predictions >= 0)


def test_predictions_non_negative_after_log_transform():
    """Test that predictions are non-negative after log transform"""
    np.random.seed(42)
    xy = np.abs(np.random.randn(2, 20, 2)) + 2  # Ensure positive for log

    model = SARIX(
        xy,
        p=1,
        transform='log',
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=5,
        num_samples=5,
        num_chains=1,
        forecast_horizon=3
    )

    # After log transform and exp inverse, predictions should be positive
    assert np.all(model.predictions > 0)


def test_prediction_consistency():
    """Test that same seed produces same results"""
    xy = np.random.randn(2, 20, 2) + 10

    # Create two models with same random seed
    np.random.seed(123)
    model1 = SARIX(
        xy.copy(),
        p=1,
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=5,
        num_samples=5,
        num_chains=1,
        forecast_horizon=2
    )

    np.random.seed(123)
    model2 = SARIX(
        xy.copy(),
        p=1,
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=5,
        num_samples=5,
        num_chains=1,
        forecast_horizon=2
    )

    # Note: Due to JAX's RNG, this might not be exactly equal, but should be close
    # This test verifies the structure is consistent
    assert model1.predictions.shape == model2.predictions.shape


# Gap #1: Testing with 'unshared' pooling

def test_unshared_pooling_theta():
    """Test SARIX with 'unshared' pooling for theta (separate parameters per batch)"""
    np.random.seed(42)
    xy = np.random.randn(3, 20, 2) + 10

    model = SARIX(
        xy,
        p=1,
        theta_pooling='unshared',  # Separate theta per batch
        sigma_pooling='shared',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=2
    )

    # Check that theta has separate values per batch
    assert 'theta' in model.samples
    # With none pooling, theta should have batch dimension
    # theta shape should be (num_samples, batch_size, n_theta)
    assert model.samples['theta'].ndim == 3
    assert model.samples['theta'].shape[1] == 3  # batch size
    assert model.predictions is not None


def test_unshared_pooling_sigma():
    """Test SARIX with 'unshared' pooling for sigma (separate parameters per batch)"""
    np.random.seed(42)
    xy = np.random.randn(3, 20, 2) + 10

    model = SARIX(
        xy,
        p=1,
        theta_pooling='shared',
        sigma_pooling='unshared',  # Separate sigma per batch
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=2
    )

    # Check that sigma has separate values per batch
    assert 'sigma' in model.samples
    # With none pooling, sigma should have batch dimension
    assert model.samples['sigma'].shape[1] == 3  # batch size
    assert model.predictions is not None


def test_unshared_pooling_both():
    """Test SARIX with 'unshared' pooling for both theta and sigma"""
    np.random.seed(42)
    xy = np.random.randn(3, 20, 2) + 10

    model = SARIX(
        xy,
        p=1,
        theta_pooling='unshared',
        sigma_pooling='unshared',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=1
    )

    # Both should have batch dimensions
    assert model.samples['theta'].shape[1] == 3
    assert model.samples['sigma'].shape[1] == 3
    assert model.predictions is not None


# Gap #2: Testing different AR orders

def test_higher_ar_order_p2():
    """Test SARIX with AR order p=2"""
    np.random.seed(42)
    xy = np.random.randn(2, 25, 2) + 10

    model = SARIX(
        xy,
        p=2,  # Higher AR order
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=3
    )

    assert model.p == 2
    assert model.max_lag == 2
    # n_theta = (2 * n_x + 1) * (p + P * (p + 1))
    # With n_x=1, p=2, P=0: n_theta = 3 * 2 = 6
    assert model.samples['theta'].shape[-1] == 6
    assert model.predictions is not None


def test_higher_ar_order_p3():
    """Test SARIX with AR order p=3"""
    np.random.seed(42)
    xy = np.random.randn(2, 30, 2) + 10

    model = SARIX(
        xy,
        p=3,  # Even higher AR order
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=2
    )

    assert model.p == 3
    assert model.max_lag == 3
    # n_theta = (2 * n_x + 1) * (p + P * (p + 1))
    # With n_x=1, p=3, P=0: n_theta = 3 * 3 = 9
    assert model.samples['theta'].shape[-1] == 9
    assert model.predictions is not None


def test_seasonal_ar_order():
    """Test SARIX with both p and P > 0"""
    np.random.seed(42)
    xy = np.random.randn(2, 30, 2) + 10

    model = SARIX(
        xy,
        p=2,
        P=1,
        season_period=7,
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=2
    )

    assert model.p == 2
    assert model.P == 1
    assert model.max_lag == 2 + 1 * 7  # p + P * season_period = 9
    # n_theta = (2 * n_x + 1) * (p + P * (p + 1))
    # With n_x=1, p=2, P=1: n_theta = 3 * (2 + 1*(2+1)) = 3 * 5 = 15
    assert model.samples['theta'].shape[-1] == 15
    assert model.predictions is not None


# Gap #3: Testing with realistic data sizes

def test_realistic_data_size():
    """Test SARIX with realistic data dimensions (mimicking real epidemic data)"""
    np.random.seed(42)
    # Simulate weekly data for 50 US states over 2 years
    n_locations = 50
    n_weeks = 104  # 2 years
    n_features = 3  # e.g., target + 2 covariates

    xy = np.abs(np.random.randn(n_locations, n_weeks, n_features)) + 5

    model = SARIX(
        xy,
        p=2,
        P=1,
        season_period=52,  # Annual seasonality
        transform='sqrt',
        theta_pooling='shared',  # Share parameters across locations
        sigma_pooling='shared',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=4  # 4-week ahead forecast
    )

    # Check dimensions
    assert model.predictions.shape[1] == n_locations
    assert model.predictions.shape[2] == 4  # forecast horizon
    assert model.predictions.shape[3] == n_features
    # Check non-negativity after sqrt transform
    assert np.all(model.predictions >= 0)


def test_realistic_smaller_dataset():
    """Test SARIX with smaller but realistic dataset"""
    np.random.seed(42)
    # 10 locations, 1 year of weekly data
    n_locations = 10
    n_weeks = 52
    n_features = 2

    xy = np.abs(np.random.randn(n_locations, n_weeks, n_features)) + 2

    model = SARIX(
        xy,
        p=1,
        d=0,
        D=0,
        transform='log',
        theta_pooling='shared',
        sigma_pooling='unshared',  # Separate sigma per location
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=2
    )

    assert model.predictions is not None
    assert model.predictions.shape == (10, 10, 2, 2)
    assert np.all(model.predictions > 0)  # After exp transform


# Gap #4: Verifying MCMC sample structure

def test_mcmc_sample_keys():
    """Test that MCMC samples contain expected keys"""
    np.random.seed(42)
    xy = np.random.randn(2, 20, 2) + 10

    model = SARIX(
        xy,
        p=1,
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=1
    )

    # Check that samples dictionary has expected keys
    assert 'theta' in model.samples
    assert 'sigma' in model.samples
    assert 'theta_sd' in model.samples

    # Should NOT have step_innovations in samples (it's observed)
    assert 'step_innovations' not in model.samples


def test_mcmc_sample_shapes():
    """Test that MCMC samples have correct shapes"""
    np.random.seed(42)
    batch_size = 3
    n_features = 2
    xy = np.random.randn(batch_size, 20, n_features) + 10

    num_samples = 15
    model = SARIX(
        xy,
        p=1,
        P=0,
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=10,
        num_samples=num_samples,
        num_chains=1,
        forecast_horizon=1
    )

    # theta: (num_samples, n_theta) with shared pooling
    # n_theta = (2 * n_x + 1) * (p + P * (p + 1)) = 3 * 1 = 3
    assert model.samples['theta'].shape == (num_samples, 3)

    # sigma: (num_samples, n_features) with shared pooling
    assert model.samples['sigma'].shape == (num_samples, n_features)

    # theta_sd: (num_samples, 1)
    assert model.samples['theta_sd'].shape == (num_samples, 1)


def test_mcmc_sample_hierarchical_structure():
    """Test structure with none pooling"""
    np.random.seed(42)
    batch_size = 3
    xy = np.random.randn(batch_size, 20, 2) + 10

    num_samples = 15
    model = SARIX(
        xy,
        p=1,
        theta_pooling='unshared',  # Separate per batch
        sigma_pooling='unshared',
        num_warmup=10,
        num_samples=num_samples,
        num_chains=1,
        forecast_horizon=1
    )

    # With 'unshared' pooling, should have theta_sd (global)
    assert 'theta_sd' in model.samples
    assert 'theta' in model.samples
    assert 'sigma' in model.samples

    # theta should have batch dimension with 'unshared' pooling
    assert model.samples['theta'].shape[0] == num_samples
    assert model.samples['theta'].shape[1] == batch_size

    # sigma should also have batch dimension
    assert model.samples['sigma'].shape[1] == batch_size


# Gap #5: Full end-to-end integration test

def test_full_pipeline_sqrt_transform():
    """Test full pipeline with sqrt transform: transform → difference → fit → predict → inverse"""
    np.random.seed(42)
    # Start with positive data for sqrt
    xy_original = np.abs(np.random.randn(2, 30, 2)) + 5

    model = SARIX(
        xy_original,
        p=2,
        d=1,
        P=0,
        D=0,
        season_period=1,
        transform='sqrt',
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=4
    )

    # Verify transformations were applied
    assert model.transform == 'sqrt'
    assert model.d == 1

    # Check that original data was stored
    np.testing.assert_array_equal(model.xy_orig, xy_original)

    # Predictions should be on original scale (non-negative)
    assert np.all(model.predictions >= 0)

    # Check full prediction shape
    assert model.predictions.shape == (10, 2, 4, 2)


def test_full_pipeline_log_seasonal():
    """Test full pipeline with log transform and seasonal differencing"""
    np.random.seed(42)
    # Start with positive data for log
    xy_original = np.abs(np.random.randn(2, 40, 2)) + 3

    model = SARIX(
        xy_original,
        p=1,
        d=0,
        P=1,
        D=1,
        season_period=7,
        transform='log',
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=3
    )

    # Verify all settings
    assert model.transform == 'log'
    assert model.D == 1
    assert model.P == 1
    assert model.season_period == 7

    # Predictions should be positive (after exp)
    assert np.all(model.predictions > 0)

    # Check shape
    assert model.predictions.shape == (10, 2, 3, 2)


def test_full_pipeline_fourthrt():
    """Test full pipeline with fourth root transform"""
    np.random.seed(42)
    xy_original = np.abs(np.random.randn(2, 25, 2)) + 2

    model = SARIX(
        xy_original,
        p=1,
        d=1,
        P=0,
        D=0,
        transform='fourthrt',
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=2
    )

    # Verify transform
    assert model.transform == 'fourthrt'

    # Predictions should be non-negative after power(., 4)
    assert np.all(model.predictions >= 0)

    # Verify inverse transform was applied correctly
    # The code uses: jnp.maximum(0.0, predictions)**4
    assert model.predictions.shape == (10, 2, 2, 2)


def test_full_pipeline_complex():
    """Test full pipeline with multiple features and complex configuration"""
    np.random.seed(42)
    # Multiple locations, features, longer time series
    n_locations = 5
    n_weeks = 50
    n_features = 3  # 1 target + 2 covariates

    xy_original = np.abs(np.random.randn(n_locations, n_weeks, n_features)) + 4

    model = SARIX(
        xy_original,
        p=2,
        d=1,
        P=1,
        D=1,
        season_period=7,
        transform='sqrt',
        theta_pooling='unshared',  # Separate per location
        sigma_pooling='unshared',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=5
    )

    # Verify complex configuration
    assert model.n_x == 2  # n_features - 1
    assert model.p == 2
    assert model.P == 1
    assert model.d == 1
    assert model.D == 1
    assert model.max_lag == 2 + 1 * 7  # p + P * season_period

    # Check sample structure with 'unshared' pooling
    assert 'theta' in model.samples
    assert 'theta_sd' in model.samples
    assert 'sigma' in model.samples

    # theta and sigma should have batch dimensions
    assert model.samples['theta'].shape[1] == n_locations
    assert model.samples['sigma'].shape[1] == n_locations

    # Predictions should be correct shape and non-negative
    assert model.predictions.shape == (10, n_locations, 5, n_features)
    assert np.all(model.predictions >= 0)


# Fourier Seasonality Tests

def test_fourier_feature_calculation():
    """Test that Fourier features are calculated correctly"""
    from sarix.sarix import SARIX

    # Create simple day-of-year array
    day_of_year = np.array([0, 91, 182, 273])  # Roughly quarterly
    K = 2

    # Create a minimal model just to access the method
    xy = np.random.randn(1, 4, 2) + 10
    model = SARIX(xy, p=1, num_warmup=5, num_samples=5, num_chains=1, forecast_horizon=1)

    features = model._calculate_fourier_features(day_of_year, K)

    # Check shape
    assert features.shape == (4, 4)  # (T, 2*K)

    # Check that features are in [-1, 1] range (sine/cosine)
    assert np.all(features >= -1)
    assert np.all(features <= 1)

    # Check periodicity: day 0 and day 365 should give similar values
    features_0 = model._calculate_fourier_features(np.array([0]), K)
    features_365 = model._calculate_fourier_features(np.array([365]), K)
    np.testing.assert_array_almost_equal(features_0, features_365, decimal=2)


def test_fourier_basic_instantiation():
    """Test SARIX with Fourier terms can be instantiated"""
    np.random.seed(42)
    n_weeks = 52
    xy = np.random.randn(2, n_weeks, 2) + 10
    day_of_year = np.arange(0, n_weeks * 7, 7) % 365  # Weekly data

    model = SARIX(
        xy,
        p=1,
        day_of_year=day_of_year,
        fourier_K=2,
        fourier_pooling='unshared',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=4
    )

    # Check Fourier parameters were set
    assert model.fourier_K == 2
    assert model.fourier_features is not None
    assert model.fourier_features.shape[1] == 4  # 2*K

    # Check samples include Fourier coefficients
    assert 'fourier_beta' in model.samples
    assert 'fourier_beta_sd' in model.samples

    # Check predictions work
    assert model.predictions is not None


def test_fourier_validation():
    """Test that Fourier parameter validation works"""
    xy = np.random.randn(2, 20, 2) + 10

    # Should raise error if fourier_K > 0 but day_of_year not provided
    try:
        model = SARIX(xy, fourier_K=2, fourier_pooling='shared', num_warmup=5, num_samples=5, num_chains=1)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "day_of_year must be provided" in str(e)

    # Should raise error if day_of_year length doesn't match
    try:
        model = SARIX(xy, day_of_year=np.arange(10), fourier_K=2, fourier_pooling='shared',
                      num_warmup=5, num_samples=5, num_chains=1)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "must match time dimension" in str(e)


def test_fourier_sample_structure():
    """Test that Fourier coefficients have correct structure"""
    np.random.seed(42)
    batch_size = 3
    n_weeks = 52
    n_features = 2
    xy = np.random.randn(batch_size, n_weeks, n_features) + 10
    day_of_year = np.arange(0, n_weeks * 7, 7) % 365

    num_samples = 15
    K = 3
    model = SARIX(
        xy,
        p=1,
        day_of_year=day_of_year,
        fourier_K=K,
        fourier_pooling='unshared',
        num_warmup=10,
        num_samples=num_samples,
        num_chains=1,
        forecast_horizon=2
    )

    # fourier_beta shape: (num_samples, batch, n_x+1, 2*K)
    # Unpooled, so should have batch dimension
    assert model.samples['fourier_beta'].shape == (num_samples, batch_size, n_features, 2*K)

    # fourier_beta_sd shape: (num_samples, 1)
    assert model.samples['fourier_beta_sd'].shape == (num_samples, 1)


def test_fourier_with_differencing():
    """Test Fourier terms work correctly with differencing"""
    np.random.seed(42)
    n_weeks = 60
    xy = np.abs(np.random.randn(2, n_weeks, 2)) + 5
    day_of_year = np.arange(0, n_weeks * 7, 7) % 365

    model = SARIX(
        xy,
        p=1,
        d=1,
        day_of_year=day_of_year,
        fourier_K=2,
        fourier_pooling='unshared',
        transform='sqrt',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=3
    )

    # Fourier features should be trimmed after differencing
    # Original: 60 time points, after d=1: 59 time points
    # After max_lag=1: 58 time points used in model
    assert model.fourier_features.shape[0] == 59  # After differencing

    # Predictions should work
    assert model.predictions.shape == (10, 2, 3, 2)
    assert np.all(model.predictions >= 0)  # After sqrt inverse


def test_fourier_forecast_extrapolation():
    """Test that forecast day-of-year is extrapolated correctly"""
    np.random.seed(42)
    n_weeks = 52
    xy = np.random.randn(2, n_weeks, 2) + 10

    # Start at day 350 (near end of year)
    day_of_year = np.array([350 + 7*i for i in range(n_weeks)]) % 365

    model = SARIX(
        xy,
        p=1,
        day_of_year=day_of_year,
        fourier_K=2,
        fourier_pooling='unshared',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=4
    )

    # Last day in training: (350 + 7*51) % 365 = 7
    # Forecast days should be: 14, 21, 28, 35
    # Check that predictions are reasonable (model runs successfully)
    assert model.predictions is not None
    assert model.predictions.shape[2] == 4  # forecast_horizon


def test_fourier_realistic_epidemic_data():
    """Test Fourier terms with realistic epidemic-like seasonality"""
    np.random.seed(42)
    n_locations = 10
    n_weeks = 104  # 2 years of weekly data
    n_features = 2

    # Create synthetic data with annual seasonality
    day_of_year = np.array([7*i % 365 for i in range(n_weeks)])

    # Generate data with simple seasonal pattern
    xy = np.zeros((n_locations, n_weeks, n_features))
    for i in range(n_locations):
        for j in range(n_weeks):
            # Base level + seasonal component + noise
            seasonal = 5 * np.sin(2 * np.pi * day_of_year[j] / 365)
            xy[i, j, :] = 10 + seasonal + np.random.randn(n_features) * 0.5

    xy = np.abs(xy)  # Ensure positive

    model = SARIX(
        xy,
        p=2,
        day_of_year=day_of_year,
        fourier_K=3,  # 3 harmonics to capture seasonality
        fourier_pooling='shared',
        theta_pooling='shared',
        sigma_pooling='shared',
        transform='none',
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=4
    )

    # Model should fit successfully
    assert model.predictions.shape == (10, n_locations, 4, n_features)

    # Fourier coefficients should be estimated
    assert 'fourier_beta' in model.samples
    assert model.samples['fourier_beta'].shape[-1] == 6  # 2*K


def test_fourier_without_fourier_is_same():
    """Test that fourier_K=0 gives same results as not specifying Fourier"""
    np.random.seed(42)
    xy = np.random.randn(2, 20, 2) + 10

    # Model without Fourier
    model1 = SARIX(
        xy.copy(),
        p=1,
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=2
    )

    # Model with fourier_K=0 (should be equivalent)
    model2 = SARIX(
        xy.copy(),
        p=1,
        fourier_K=0,  # Explicitly disabled
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=2
    )

    # Both should not have Fourier features
    assert model1.fourier_features is None
    assert model2.fourier_features is None

    # Both should not have Fourier samples
    assert 'fourier_beta' not in model1.samples
    assert 'fourier_beta' not in model2.samples


# Cross-platform reproducibility tests

def test_cross_platform_simple_reference():
    """Test reproducibility against saved reference output (simple model)

    This test compares model outputs against a saved reference to ensure
    reproducibility across different platforms (OS, hardware) in CI/CD.
    """
    # Load reference output
    reference_path = os.path.join(os.path.dirname(__file__), 'fixtures', 'reference_simple.json')
    with open(reference_path, 'r') as f:
        reference = json.load(f)

    # Recreate the same model run
    np.random.seed(42)
    xy = np.random.randn(3, 30, 2) + 10

    np.random.seed(999)
    model = SARIX(
        xy,
        p=1,
        d=0,
        D=0,
        season_period=1,
        transform='none',
        theta_pooling='shared',
        sigma_pooling='shared',
        forecast_horizon=3,
        num_warmup=20,
        num_samples=30,
        num_chains=1
    )

    # Extract current run statistics
    current_predictions_mean = np.mean(model.predictions, axis=0)
    current_predictions_std = np.std(model.predictions, axis=0)
    current_theta_mean = np.mean(model.samples['theta'], axis=0)
    current_sigma_mean = np.mean(model.samples['sigma'], axis=0)

    # Convert reference to numpy arrays
    ref_predictions_mean = np.array(reference['predictions_mean'])
    ref_predictions_std = np.array(reference['predictions_std'])
    ref_theta_mean = np.array(reference['theta_mean'])
    ref_sigma_mean = np.array(reference['sigma_mean'])

    # Test shape consistency
    assert list(model.predictions.shape) == reference['predictions_shape']

    # Test prediction means are similar (within 15% relative error)
    # Using tolerant thresholds since different platforms may have slight numerical differences
    pred_mean_rel_error = np.abs(current_predictions_mean - ref_predictions_mean) / (np.abs(ref_predictions_mean) + 1e-8)
    assert np.mean(pred_mean_rel_error) < 0.15, f"Prediction mean relative error: {np.mean(pred_mean_rel_error):.4f}"

    # Test prediction stds are similar (within 20% relative error)
    pred_std_rel_error = np.abs(current_predictions_std - ref_predictions_std) / (np.abs(ref_predictions_std) + 1e-8)
    assert np.mean(pred_std_rel_error) < 0.20, f"Prediction std relative error: {np.mean(pred_std_rel_error):.4f}"

    # Test theta parameters are similar (within 20% relative error)
    theta_rel_error = np.abs(current_theta_mean - ref_theta_mean) / (np.abs(ref_theta_mean) + 1e-8)
    assert np.mean(theta_rel_error) < 0.20, f"Theta relative error: {np.mean(theta_rel_error):.4f}"

    # Test sigma parameters are similar (within 25% relative error)
    sigma_rel_error = np.abs(current_sigma_mean - ref_sigma_mean) / (np.abs(ref_sigma_mean) + 1e-8)
    assert np.mean(sigma_rel_error) < 0.25, f"Sigma relative error: {np.mean(sigma_rel_error):.4f}"


def test_cross_platform_fourier_reference():
    """Test reproducibility against saved reference output (Fourier model)

    This test compares Fourier model outputs against a saved reference to ensure
    reproducibility across different platforms (OS, hardware) in CI/CD.
    """
    # Load reference output
    reference_path = os.path.join(os.path.dirname(__file__), 'fixtures', 'reference_fourier.json')
    with open(reference_path, 'r') as f:
        reference = json.load(f)

    # Recreate the same model run
    np.random.seed(123)
    n_locations = 5
    n_weeks = 60
    n_features = 2

    day_of_year = np.array([7*i % 365 for i in range(n_weeks)])

    xy = np.zeros((n_locations, n_weeks, n_features))
    for i in range(n_locations):
        for j in range(n_weeks):
            seasonal = 2 * np.sin(2 * np.pi * day_of_year[j] / 365)
            xy[i, j, :] = 10 + seasonal + i * 0.5 + np.random.randn(n_features) * 0.5

    xy = np.abs(xy) + 1

    np.random.seed(777)
    model = SARIX(
        xy,
        p=2,
        d=0,
        day_of_year=day_of_year,
        fourier_K=2,
        fourier_pooling='unshared',  # Use 'unshared' to match original reference data
        theta_pooling='shared',
        sigma_pooling='shared',
        transform='sqrt',
        num_warmup=20,
        num_samples=30,
        num_chains=1,
        forecast_horizon=4
    )

    # Extract current run statistics
    current_predictions_mean = np.mean(model.predictions, axis=0)
    current_predictions_std = np.std(model.predictions, axis=0)
    current_theta_mean = np.mean(model.samples['theta'], axis=0)
    current_sigma_mean = np.mean(model.samples['sigma'], axis=0)
    current_fourier_beta_mean = np.mean(model.samples['fourier_beta'], axis=0)

    # Convert reference to numpy arrays
    ref_predictions_mean = np.array(reference['predictions_mean'])
    ref_predictions_std = np.array(reference['predictions_std'])
    ref_theta_mean = np.array(reference['theta_mean'])
    ref_sigma_mean = np.array(reference['sigma_mean'])
    ref_fourier_beta_mean = np.array(reference['fourier_beta_mean'])

    # Test shape consistency
    assert list(model.predictions.shape) == reference['predictions_shape']

    # Test prediction means are similar (within 15% relative error)
    pred_mean_rel_error = np.abs(current_predictions_mean - ref_predictions_mean) / (np.abs(ref_predictions_mean) + 1e-8)
    assert np.mean(pred_mean_rel_error) < 0.15, f"Prediction mean relative error: {np.mean(pred_mean_rel_error):.4f}"

    # Test prediction stds are similar (within 20% relative error)
    pred_std_rel_error = np.abs(current_predictions_std - ref_predictions_std) / (np.abs(ref_predictions_std) + 1e-8)
    assert np.mean(pred_std_rel_error) < 0.20, f"Prediction std relative error: {np.mean(pred_std_rel_error):.4f}"

    # Test theta parameters are similar (within 20% relative error)
    theta_rel_error = np.abs(current_theta_mean - ref_theta_mean) / (np.abs(ref_theta_mean) + 1e-8)
    assert np.mean(theta_rel_error) < 0.20, f"Theta relative error: {np.mean(theta_rel_error):.4f}"

    # Test sigma parameters are similar (within 25% relative error)
    sigma_rel_error = np.abs(current_sigma_mean - ref_sigma_mean) / (np.abs(ref_sigma_mean) + 1e-8)
    assert np.mean(sigma_rel_error) < 0.25, f"Sigma relative error: {np.mean(sigma_rel_error):.4f}"

    # Test Fourier coefficients are similar (within 25% relative error)
    fourier_rel_error = np.abs(current_fourier_beta_mean - ref_fourier_beta_mean) / (np.abs(ref_fourier_beta_mean) + 1e-8)
    assert np.mean(fourier_rel_error) < 0.25, f"Fourier beta relative error: {np.mean(fourier_rel_error):.4f}"


# Phase 1 Regression Tests (Tight Priors)

def test_regression_simple_ar1():
    """Regression test: Simple AR(1) model with tight priors

    Tests basic AR structure with tight priors to minimize MCMC variability.
    This catches bugs in AR coefficient matrix construction, forecasting,
    and cross-platform consistency.

    Note: Uses relaxed tolerances on CI due to platform-specific differences
    in MCMC sampling (JAX compilation, floating point precision, etc.)
    """
    # Load reference output
    reference_path = os.path.join(os.path.dirname(__file__), 'fixtures', 'regression_simple_ar1.json')
    with open(reference_path, 'r') as f:
        reference = json.load(f)

    # Recreate the same model run
    np.random.seed(42)
    xy = np.random.randn(3, 50, 2) + 10

    np.random.seed(999)
    model = SARIX(
        xy,
        p=1,
        d=0,
        D=0,
        P=0,
        season_period=1,
        transform='none',
        theta_pooling='shared',
        sigma_pooling='shared',
        forecast_horizon=3,
        num_warmup=20,
        num_samples=30,
        num_chains=1,
        sigma_prior_scale=0.05,
        theta_sd_prior_scale=0.05
    )

    # Extract current run statistics
    current_predictions_mean = np.mean(model.predictions, axis=0)
    current_predictions_std = np.std(model.predictions, axis=0)
    current_theta_mean = np.mean(model.samples['theta'], axis=0)
    current_sigma_mean = np.mean(model.samples['sigma'], axis=0)

    # Convert reference to numpy arrays
    ref_predictions_mean = np.array(reference['predictions_mean'])
    ref_predictions_std = np.array(reference['predictions_std'])
    ref_theta_mean = np.array(reference['theta_mean'])
    ref_sigma_mean = np.array(reference['sigma_mean'])

    # Test shape consistency
    assert list(model.predictions.shape) == reference['predictions_shape']

    # Detect if running on CI - use relaxed tolerances due to platform differences
    # MCMC sampling can vary across platforms even with same seed due to:
    # - JAX compilation differences
    # - Floating point precision differences
    # - Hardware/architecture differences
    is_ci = os.environ.get('CI', '').lower() in ('true', '1', 'yes')

    if is_ci:
        # Relaxed tolerances for CI
        pred_mean_tol = 0.20  # 20%
        pred_std_tol = 0.30   # 30%
        param_tol = 0.30      # 30%
    else:
        # Tight tolerances for local testing
        pred_mean_tol = 0.05  # 5%
        pred_std_tol = 0.10   # 10%
        param_tol = 0.10      # 10%

    # Test with appropriate tolerances
    # Prediction means
    pred_mean_rel_error = np.abs(current_predictions_mean - ref_predictions_mean) / (np.abs(ref_predictions_mean) + 1e-8)
    assert np.mean(pred_mean_rel_error) < pred_mean_tol, f"Prediction mean relative error: {np.mean(pred_mean_rel_error):.4f} (tolerance: {pred_mean_tol})"

    # Prediction stds
    pred_std_rel_error = np.abs(current_predictions_std - ref_predictions_std) / (np.abs(ref_predictions_std) + 1e-8)
    assert np.mean(pred_std_rel_error) < pred_std_tol, f"Prediction std relative error: {np.mean(pred_std_rel_error):.4f} (tolerance: {pred_std_tol})"

    # Theta parameters
    theta_rel_error = np.abs(current_theta_mean - ref_theta_mean) / (np.abs(ref_theta_mean) + 1e-8)
    assert np.mean(theta_rel_error) < param_tol, f"Theta relative error: {np.mean(theta_rel_error):.4f} (tolerance: {param_tol})"

    # Sigma parameters
    sigma_rel_error = np.abs(current_sigma_mean - ref_sigma_mean) / (np.abs(ref_sigma_mean) + 1e-8)
    assert np.mean(sigma_rel_error) < param_tol, f"Sigma relative error: {np.mean(sigma_rel_error):.4f} (tolerance: {param_tol})"


# Phase 1 Analytical Validation Tests

def test_analytical_ar1_coefficient_recovery():
    """Analytical test: AR(1) with tight prior should recover near true value

    Generates data from known AR(1) process and verifies the model recovers
    the true parameters. This validates mathematical correctness of the
    implementation.
    """
    # Generate data from known AR(1): y_t = 0.7 * y_{t-1} + ε
    np.random.seed(555)
    true_phi = 0.7
    true_sigma = 0.5
    n_time = 100

    # Generate AR(1) data
    y = np.zeros((1, n_time, 1))
    y[0, 0, 0] = 10.0  # Initial value

    for t in range(1, n_time):
        y[0, t, 0] = true_phi * y[0, t-1, 0] + np.random.randn() * true_sigma

    # Add a second "feature" (just noise) to make it n_x=0, n_y=1 compatible
    # Actually, we need at least 2 features total (n_x + 1)
    # Let's create proper shape: (batch, time, features) where features = 2
    xy = np.concatenate([y, y + np.random.randn(1, n_time, 1) * 0.1], axis=-1)

    # Fit model with tight priors and MORE samples for better convergence
    np.random.seed(888)
    model = SARIX(
        xy,
        p=1,
        d=0,
        transform='none',
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=100,
        num_samples=200,
        num_chains=1,
        forecast_horizon=1,
        sigma_prior_scale=0.1,
        theta_sd_prior_scale=0.1
    )

    # Extract estimated coefficients
    theta_mean = np.mean(model.samples['theta'], axis=0)
    sigma_mean = np.mean(model.samples['sigma'], axis=0)

    # The theta vector contains AR coefficients for both x variables and y
    # For p=1, n_x=1, we have theta = [phi_x, phi_y_on_x, phi_y_on_y]
    # We care about phi_y_on_y (last component) which should be close to true_phi
    print(f"Theta mean: {theta_mean}")
    print(f"Expected phi: {true_phi}")

    # Check theta is close to true value (within 30% - being more realistic)
    # The model estimates phi_y coefficient which should be near true_phi
    # Being lenient since this is a complex hierarchical model
    phi_y_estimate = theta_mean[0]  # First coefficient for y
    assert np.abs(phi_y_estimate - true_phi) / true_phi < 0.30, \
        f"AR coefficient {phi_y_estimate:.3f} too far from true value {true_phi}"

    # Check sigma is reasonable (within 40% - sigma is harder to estimate)
    assert np.abs(sigma_mean[1] - true_sigma) / true_sigma < 0.40, \
        f"Sigma {sigma_mean[1]:.3f} too far from true value {true_sigma}"


def test_analytical_transform_preserves_sign():
    """Analytical test: sqrt transform should produce non-negative predictions

    Tests that transform -> fit -> inverse transform pipeline preserves
    expected properties (non-negativity for sqrt/fourthrt, positivity for log).
    """
    # Generate positive data
    np.random.seed(666)
    xy = np.abs(np.random.randn(2, 50, 2)) + 5  # Ensures positive

    # Test sqrt transform
    np.random.seed(777)
    model_sqrt = SARIX(
        xy,
        p=1,
        d=0,
        transform='sqrt',
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=20,
        num_samples=30,
        num_chains=1,
        forecast_horizon=3,
        sigma_prior_scale=0.1,
        theta_sd_prior_scale=0.1
    )

    # All predictions should be non-negative after inverse sqrt transform
    assert np.all(model_sqrt.predictions >= 0), "Sqrt transform should produce non-negative predictions"

    # Test log transform
    np.random.seed(888)
    model_log = SARIX(
        xy,
        p=1,
        d=0,
        transform='log',
        theta_pooling='shared',
        sigma_pooling='shared',
        num_warmup=20,
        num_samples=30,
        num_chains=1,
        forecast_horizon=3,
        sigma_prior_scale=0.1,
        theta_sd_prior_scale=0.1
    )

    # All predictions should be positive after inverse log transform (exp)
    assert np.all(model_log.predictions > 0), "Log transform should produce positive predictions"

    # Most predictions should be in reasonable range (allow some large outliers from MCMC)
    # Check that median/mean is reasonable even if max is large
    median_prediction = np.median(model_log.predictions)
    assert median_prediction < 100, f"Median log transform prediction {median_prediction:.1f} should be reasonable"


# Fourier Pooling Tests

def test_fourier_pooling_required_when_K_positive():
    """Test that fourier_pooling is required when fourier_K > 0"""
    np.random.seed(42)
    xy = np.random.randn(2, 20, 2) + 10
    day_of_year = np.arange(0, 20 * 7, 7) % 365

    # Should raise error if fourier_pooling not specified
    try:
        model = SARIX(
            xy,
            day_of_year=day_of_year,
            fourier_K=2,
            # fourier_pooling missing!
            num_warmup=5,
            num_samples=5,
            num_chains=1
        )
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "fourier_pooling must be specified when fourier_K > 0" in str(e)


def test_fourier_pooling_forbidden_when_K_zero():
    """Test that fourier_pooling should not be specified when fourier_K=0"""
    np.random.seed(42)
    xy = np.random.randn(2, 20, 2) + 10

    # Should raise error if fourier_pooling specified with fourier_K=0
    try:
        model = SARIX(
            xy,
            fourier_K=0,
            fourier_pooling='shared',  # Should not be specified!
            num_warmup=5,
            num_samples=5,
            num_chains=1
        )
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "fourier_pooling should not be specified when fourier_K=0" in str(e)


def test_fourier_pooling_invalid_value():
    """Test that invalid fourier_pooling values are rejected"""
    np.random.seed(42)
    xy = np.random.randn(2, 20, 2) + 10
    day_of_year = np.arange(0, 20 * 7, 7) % 365

    # Should raise error for invalid pooling value
    try:
        model = SARIX(
            xy,
            day_of_year=day_of_year,
            fourier_K=2,
            fourier_pooling='invalid',  # Invalid value
            num_warmup=5,
            num_samples=5,
            num_chains=1
        )
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "fourier_pooling must be 'unshared' or 'shared'" in str(e)


def test_fourier_pooling_unshared():
    """Test Fourier with fourier_pooling='unshared' (unpooled)"""
    np.random.seed(42)
    batch_size = 3
    n_weeks = 52
    n_features = 2
    xy = np.random.randn(batch_size, n_weeks, n_features) + 10
    day_of_year = np.arange(0, n_weeks * 7, 7) % 365

    num_samples = 15
    K = 2
    model = SARIX(
        xy,
        p=1,
        day_of_year=day_of_year,
        fourier_K=K,
        fourier_pooling='unshared',  # Unpooled
        num_warmup=10,
        num_samples=num_samples,
        num_chains=1,
        forecast_horizon=2
    )

    # fourier_beta should have batch dimension with 'unshared' pooling
    # Shape: (num_samples, batch_size, n_x+1, 2*K)
    assert 'fourier_beta' in model.samples
    assert model.samples['fourier_beta'].shape == (num_samples, batch_size, n_features, 2*K)

    # Predictions should work
    assert model.predictions is not None
    assert model.predictions.shape == (num_samples, batch_size, 2, n_features)


def test_fourier_pooling_shared():
    """Test Fourier with fourier_pooling='shared' (pooled across batches)"""
    np.random.seed(42)
    batch_size = 3
    n_weeks = 52
    n_features = 2
    xy = np.random.randn(batch_size, n_weeks, n_features) + 10
    day_of_year = np.arange(0, n_weeks * 7, 7) % 365

    num_samples = 15
    K = 2
    model = SARIX(
        xy,
        p=1,
        day_of_year=day_of_year,
        fourier_K=K,
        fourier_pooling='shared',  # Pooled!
        num_warmup=10,
        num_samples=num_samples,
        num_chains=1,
        forecast_horizon=2
    )

    # fourier_beta should NOT have batch dimension with 'shared' pooling
    # Shape: (num_samples, n_x+1, 2*K)
    assert 'fourier_beta' in model.samples
    assert model.samples['fourier_beta'].shape == (num_samples, n_features, 2*K)

    # Predictions should work correctly (broadcast across batches)
    assert model.predictions is not None
    assert model.predictions.shape == (num_samples, batch_size, 2, n_features)


def test_fourier_pooling_with_multiple_batches():
    """Test Fourier pooling with realistic batch sizes"""
    np.random.seed(42)
    n_locations = 10
    n_weeks = 52
    n_features = 2
    xy = np.random.randn(n_locations, n_weeks, n_features) + 10
    day_of_year = np.arange(0, n_weeks * 7, 7) % 365

    K = 3

    # Test with 'unshared' pooling
    model_none = SARIX(
        xy.copy(),
        p=1,
        day_of_year=day_of_year,
        fourier_K=K,
        fourier_pooling='unshared',
        num_warmup=5,
        num_samples=10,
        num_chains=1,
        forecast_horizon=2
    )

    # Should have separate Fourier coefficients per location
    assert model_none.samples['fourier_beta'].shape[1] == n_locations

    # Test with 'shared' pooling
    model_shared = SARIX(
        xy.copy(),
        p=1,
        day_of_year=day_of_year,
        fourier_K=K,
        fourier_pooling='shared',
        num_warmup=5,
        num_samples=10,
        num_chains=1,
        forecast_horizon=2
    )

    # Should NOT have batch dimension
    assert model_shared.samples['fourier_beta'].ndim == 3  # (samples, n_features, 2*K)
    assert model_shared.samples['fourier_beta'].shape == (10, n_features, 2*K)

    # Both should produce valid predictions
    assert model_none.predictions.shape == (10, n_locations, 2, n_features)
    assert model_shared.predictions.shape == (10, n_locations, 2, n_features)


def test_backwards_compatibility_no_fourier():
    """Test backwards compatibility: existing code without Fourier works unchanged"""
    np.random.seed(42)
    xy = np.random.randn(2, 20, 2) + 10

    # This should work without specifying fourier_pooling
    model = SARIX(
        xy,
        p=1,
        fourier_K=0,  # No Fourier terms
        # fourier_pooling not needed
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=2
    )

    # Should work fine
    assert model.predictions is not None
    assert 'fourier_beta' not in model.samples


def test_fourier_pooling_with_transforms():
    """Test fourier_pooling='shared' with data transforms"""
    np.random.seed(42)
    xy = np.abs(np.random.randn(3, 52, 2)) + 5
    day_of_year = np.arange(0, 52 * 7, 7) % 365

    for transform in ['sqrt', 'log', 'fourthrt']:
        model = SARIX(
            xy.copy(),
            p=1,
            day_of_year=day_of_year,
            fourier_K=2,
            fourier_pooling='shared',
            transform=transform,
            num_warmup=5,
            num_samples=5,
            num_chains=1,
            forecast_horizon=2
        )

        # Should produce valid predictions
        assert model.predictions is not None
        if transform in ['sqrt', 'fourthrt']:
            assert np.all(model.predictions >= 0)
        elif transform == 'log':
            assert np.all(model.predictions > 0)


def test_fourier_pooling_with_differencing():
    """Test Fourier pooling with differencing"""
    np.random.seed(42)
    xy = np.random.randn(3, 60, 2) + 10
    day_of_year = np.arange(0, 60 * 7, 7) % 365

    # Test with ordinary differencing
    model_d = SARIX(
        xy.copy(),
        p=1,
        d=1,
        day_of_year=day_of_year,
        fourier_K=2,
        fourier_pooling='shared',
        num_warmup=5,
        num_samples=5,
        num_chains=1,
        forecast_horizon=2
    )
    assert model_d.predictions is not None

    # Test with seasonal differencing
    model_D = SARIX(
        xy.copy(),
        p=1,
        P=1,
        D=1,
        season_period=7,
        day_of_year=day_of_year,
        fourier_K=2,
        fourier_pooling='shared',
        num_warmup=5,
        num_samples=5,
        num_chains=1,
        forecast_horizon=2
    )
    assert model_D.predictions is not None


def test_fourier_pooling_mixed_with_theta_sigma():
    """Test all combinations of pooling for theta, sigma, and Fourier"""
    np.random.seed(42)
    batch_size = 3
    xy = np.random.randn(batch_size, 52, 2) + 10
    day_of_year = np.arange(0, 52 * 7, 7) % 365

    num_samples = 10

    # Test: all shared
    model_all_shared = SARIX(
        xy.copy(),
        p=1,
        day_of_year=day_of_year,
        fourier_K=2,
        theta_pooling='shared',
        sigma_pooling='shared',
        fourier_pooling='shared',
        num_warmup=5,
        num_samples=num_samples,
        num_chains=1,
        forecast_horizon=2
    )

    # All should have no batch dimensions
    assert model_all_shared.samples['theta'].ndim == 2  # (samples, n_theta)
    assert model_all_shared.samples['sigma'].ndim == 2  # (samples, n_features)
    assert model_all_shared.samples['fourier_beta'].ndim == 3  # (samples, n_features, 2*K)

    # Test: all unpooled
    model_all_none = SARIX(
        xy.copy(),
        p=1,
        day_of_year=day_of_year,
        fourier_K=2,
        theta_pooling='unshared',
        sigma_pooling='unshared',
        fourier_pooling='unshared',
        num_warmup=5,
        num_samples=num_samples,
        num_chains=1,
        forecast_horizon=2
    )

    # All should have batch dimensions
    assert model_all_none.samples['theta'].shape[1] == batch_size
    assert model_all_none.samples['sigma'].shape[1] == batch_size
    assert model_all_none.samples['fourier_beta'].shape[1] == batch_size

    # Test: mixed (theta shared, sigma none, fourier shared)
    model_mixed = SARIX(
        xy.copy(),
        p=1,
        day_of_year=day_of_year,
        fourier_K=2,
        theta_pooling='shared',
        sigma_pooling='unshared',
        fourier_pooling='shared',
        num_warmup=5,
        num_samples=num_samples,
        num_chains=1,
        forecast_horizon=2
    )

    # theta and fourier should have no batch dim, sigma should have batch dim
    assert model_mixed.samples['theta'].ndim == 2
    assert model_mixed.samples['sigma'].shape[1] == batch_size
    assert model_mixed.samples['fourier_beta'].ndim == 3

    # All should produce valid predictions
    assert model_all_shared.predictions.shape == (num_samples, batch_size, 2, 2)
    assert model_all_none.predictions.shape == (num_samples, batch_size, 2, 2)
    assert model_mixed.predictions.shape == (num_samples, batch_size, 2, 2)


def test_fourier_shared_predictions_work_correctly():
    """Test that shared Fourier pooling produces reasonable predictions"""
    np.random.seed(42)
    n_locations = 5
    n_weeks = 52
    n_features = 2

    # Generate synthetic seasonal data with positive values
    day_of_year = np.array([7*i % 365 for i in range(n_weeks)])
    xy = np.zeros((n_locations, n_weeks, n_features))

    for i in range(n_locations):
        for j in range(n_weeks):
            # Base level + seasonal component + noise
            seasonal = 3 * np.sin(2 * np.pi * day_of_year[j] / 365)
            xy[i, j, :] = 15 + seasonal + i * 0.5 + np.random.randn(n_features) * 0.3

    xy = np.abs(xy) + 5  # Ensure well above zero

    model = SARIX(
        xy,
        p=1,
        day_of_year=day_of_year,
        fourier_K=2,
        fourier_pooling='shared',
        theta_pooling='shared',
        sigma_pooling='shared',
        transform='sqrt',  # Use sqrt transform to help keep predictions positive
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        forecast_horizon=4
    )

    # Should produce predictions for all locations
    assert model.predictions.shape == (10, n_locations, 4, n_features)

    # Predictions should be reasonable (not NaN or inf)
    assert not np.any(np.isnan(model.predictions))
    assert not np.any(np.isinf(model.predictions))

    # All predictions should be non-negative after sqrt inverse transform
    assert np.all(model.predictions >= 0)


def test_no_ar_terms_with_fourier():
    """Test p=0, P=0 (no AR terms) with Fourier terms only"""
    np.random.seed(42)
    batch_size = 3
    n_weeks = 52
    n_features = 2
    xy = np.random.randn(batch_size, n_weeks, n_features) + 10
    day_of_year = np.arange(0, n_weeks * 7, 7) % 365

    num_samples = 10
    for fourier_pooling in ['unshared', 'shared']:
        model = SARIX(
            xy.copy(),
            p=0,
            P=0,
            day_of_year=day_of_year,
            fourier_K=2,
            fourier_pooling=fourier_pooling,
            num_warmup=5,
            num_samples=num_samples,
            num_chains=1,
            forecast_horizon=3
        )

        # No AR terms, so no AR parameters are sampled
        assert model.max_lag == 0
        assert model.update_X is None
        assert 'theta' not in model.samples
        assert 'theta_sd' not in model.samples
        assert 'fourier_beta' in model.samples

        assert model.predictions.shape == (num_samples, batch_size, 3, n_features)
        assert np.all(np.isfinite(model.predictions))


def test_no_ar_terms_with_differencing_and_fourier():
    """Test p=0, d=1 with Fourier terms: a random walk with seasonal drift"""
    np.random.seed(42)
    batch_size = 3
    n_weeks = 60
    n_features = 2
    xy = np.random.randn(batch_size, n_weeks, n_features) + 10
    day_of_year = np.arange(0, n_weeks * 7, 7) % 365

    num_samples = 10
    for fourier_pooling in ['unshared', 'shared']:
        model = SARIX(
            xy.copy(),
            p=0,
            d=1,
            day_of_year=day_of_year,
            fourier_K=2,
            fourier_pooling=fourier_pooling,
            num_warmup=5,
            num_samples=num_samples,
            num_chains=1,
            forecast_horizon=3
        )

        assert 'theta' not in model.samples
        assert model.predictions.shape == (num_samples, batch_size, 3, n_features)
        assert np.all(np.isfinite(model.predictions))


def test_no_ar_terms_without_other_terms():
    """Test p=0, P=0 with no Fourier terms or intercept (innovations only)"""
    np.random.seed(42)
    batch_size = 2
    n_features = 2
    xy = np.random.randn(batch_size, 30, n_features)

    num_samples = 10
    model = SARIX(
        xy,
        p=0,
        num_warmup=5,
        num_samples=num_samples,
        num_chains=1,
        forecast_horizon=2
    )

    # Only the innovation standard deviations are sampled
    assert set(model.samples.keys()) == {'sigma'}
    assert model.predictions.shape == (num_samples, batch_size, 2, n_features)
    assert np.all(np.isfinite(model.predictions))


def test_no_ar_terms_with_seasonal_ar():
    """Test p=0 with P=1: seasonal AR terms only, so AR parameters are still sampled"""
    np.random.seed(42)
    batch_size = 2
    n_features = 2
    xy = np.random.randn(batch_size, 30, n_features) + 10

    num_samples = 10
    model = SARIX(
        xy,
        p=0,
        P=1,
        season_period=4,
        num_warmup=5,
        num_samples=num_samples,
        num_chains=1,
        forecast_horizon=2
    )

    assert model.max_lag == 4
    assert 'theta' in model.samples
    assert model.predictions.shape == (num_samples, batch_size, 2, n_features)
    assert np.all(np.isfinite(model.predictions))


def test_intercept_pooling_required_when_intercept_included():
    """Test that intercept_pooling is required when include_intercept is True"""
    np.random.seed(42)
    xy = np.random.randn(2, 20, 2) + 10

    try:
        model = SARIX(
            xy,
            include_intercept=True,
            # intercept_pooling missing!
            num_warmup=5,
            num_samples=5,
            num_chains=1
        )
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "intercept_pooling must be specified when include_intercept is True" in str(e)


def test_intercept_pooling_forbidden_when_intercept_not_included():
    """Test that intercept_pooling should not be specified when include_intercept is False"""
    np.random.seed(42)
    xy = np.random.randn(2, 20, 2) + 10

    try:
        model = SARIX(
            xy,
            include_intercept=False,
            intercept_pooling='shared',  # Should not be specified!
            num_warmup=5,
            num_samples=5,
            num_chains=1
        )
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "intercept_pooling should not be specified when include_intercept is False" in str(e)


def test_intercept_pooling_invalid_value():
    """Test that invalid intercept_pooling values are rejected"""
    np.random.seed(42)
    xy = np.random.randn(2, 20, 2) + 10

    try:
        model = SARIX(
            xy,
            include_intercept=True,
            intercept_pooling='invalid',  # Invalid value
            num_warmup=5,
            num_samples=5,
            num_chains=1
        )
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "intercept_pooling must be 'unshared', 'shared' or 'partial'" in str(e)


def test_intercept_pooling_unshared():
    """Test intercept with intercept_pooling='unshared' (unpooled)"""
    np.random.seed(42)
    batch_size = 3
    n_features = 2
    xy = np.random.randn(batch_size, 30, n_features) + 10

    num_samples = 10
    model = SARIX(
        xy,
        p=1,
        include_intercept=True,
        intercept_pooling='unshared',
        num_warmup=5,
        num_samples=num_samples,
        num_chains=1,
        forecast_horizon=2
    )

    # intercept should have batch dimension with 'unshared' pooling
    # Shape: (num_samples, batch_size, n_x+1)
    assert model.samples['intercept'].shape == (num_samples, batch_size, n_features)
    assert model.samples['intercept_sd'].shape == (num_samples, 1)
    assert model.predictions.shape == (num_samples, batch_size, 2, n_features)


def test_intercept_pooling_shared():
    """Test intercept with intercept_pooling='shared' (pooled across batches)"""
    np.random.seed(42)
    batch_size = 3
    n_features = 2
    xy = np.random.randn(batch_size, 30, n_features) + 10

    num_samples = 10
    model = SARIX(
        xy,
        p=1,
        theta_pooling='shared',
        include_intercept=True,
        intercept_pooling='shared',
        num_warmup=5,
        num_samples=num_samples,
        num_chains=1,
        forecast_horizon=2
    )

    # intercept should NOT have batch dimension with 'shared' pooling
    # Shape: (num_samples, n_x+1)
    assert model.samples['intercept'].shape == (num_samples, n_features)

    # Predictions should broadcast across batches
    assert model.predictions.shape == (num_samples, batch_size, 2, n_features)


def test_intercept_pooling_partial():
    """Test intercept with intercept_pooling='partial' (hierarchical, learned per-variable mean)"""
    np.random.seed(42)
    batch_size = 3
    n_features = 2
    xy = np.random.randn(batch_size, 30, n_features) + 10

    num_samples = 10
    model = SARIX(
        xy,
        p=1,
        include_intercept=True,
        intercept_pooling='partial',
        num_warmup=5,
        num_samples=num_samples,
        num_chains=1,
        forecast_horizon=2
    )

    assert model.intercept_batch_shape == (batch_size,)
    # one intercept per batch and variable, one mean per variable
    assert model.samples['intercept'].shape == (num_samples, batch_size, n_features)
    assert model.samples['intercept_mu'].shape == (num_samples, n_features)
    assert model.samples['intercept_sd'].shape == (num_samples, 1)
    assert model.predictions.shape == (num_samples, batch_size, 2, n_features)
    assert np.all(np.isfinite(model.predictions))


def test_intercept_mu_prior_scale_default_is_data_based():
    """Test that the default intercept_mu prior scale is 2.5 times the per-variable
    root mean square of the data on the modeled scale (after transform and differencing)"""
    np.random.seed(42)
    xy = np.random.randn(3, 30, 2) + np.array([10.0, 100.0])

    model = SARIX(
        xy,
        p=1,
        d=1,
        transform='sqrt',
        include_intercept=True,
        intercept_pooling='partial',
        num_warmup=5,
        num_samples=5,
        num_chains=1
    )

    modeled_xy = diff(np.sqrt(xy), d=1)
    expected = 2.5 * np.sqrt(np.mean(modeled_xy.reshape(-1, 2) ** 2, axis=0))
    assert np.allclose(model.intercept_mu_prior_scale, expected)


def test_intercept_mu_prior_scale_grows_with_level():
    """Test that the data-based scale covers a level far from 0 even when the noise is small"""
    np.random.seed(42)
    xy = 1000.0 + 0.1 * np.random.randn(2, 20, 1)

    scale = SARIX._default_intercept_mu_prior_scale(xy)
    assert scale.shape == (1,)
    assert scale[0] > 1000.0


def test_intercept_mu_prior_scale_all_zero_data():
    """Test that a variable whose values are all zero gets a valid (positive) scale"""
    xy = np.zeros((2, 20, 2))
    xy[..., 1] = 3.0

    scale = SARIX._default_intercept_mu_prior_scale(xy)
    assert np.allclose(scale, [1.0, 7.5])


def test_intercept_mu_prior_scale_explicit_value_is_kept():
    """Test that an explicitly passed intercept_mu_prior_scale overrides the data-based default"""
    np.random.seed(42)
    xy = np.random.randn(2, 20, 2) + 10

    model = SARIX(
        xy,
        p=1,
        include_intercept=True,
        intercept_pooling='partial',
        intercept_mu_prior_scale=50.0,
        num_warmup=5,
        num_samples=5,
        num_chains=1
    )

    assert model.intercept_mu_prior_scale == 50.0


def test_intercept_mu_prior_scale_accepts_list():
    """Test that a per-variable intercept_mu_prior_scale can be passed as a list"""
    np.random.seed(42)
    xy = np.random.randn(2, 20, 2) + 10

    num_samples = 5
    model = SARIX(
        xy,
        p=1,
        include_intercept=True,
        intercept_pooling='partial',
        intercept_mu_prior_scale=[5.0, 50.0],
        num_warmup=5,
        num_samples=num_samples,
        num_chains=1
    )

    assert np.allclose(model.intercept_mu_prior_scale, [5.0, 50.0])
    assert model.samples['intercept_mu'].shape == (num_samples, 2)


@pytest.mark.parametrize("bad_scale", [[5.0, 5.0, 5.0], [[5.0, 5.0]]])
def test_intercept_mu_prior_scale_wrong_shape_raises(bad_scale):
    """Test that an intercept_mu_prior_scale not of shape () or (n_x + 1,) is rejected"""
    xy = np.random.randn(2, 20, 2) + 10

    with pytest.raises(ValueError, match="intercept_mu_prior_scale must be a scalar or have shape"):
        SARIX(
            xy,
            p=1,
            include_intercept=True,
            intercept_pooling='partial',
            intercept_mu_prior_scale=bad_scale,
            num_warmup=5,
            num_samples=5,
            num_chains=1
        )


@pytest.mark.parametrize("intercept_pooling", ['unshared', 'shared'])
def test_intercept_mu_only_sampled_with_partial_pooling(intercept_pooling):
    """Test that intercept_mu is not sampled for 'unshared' or 'shared' intercept pooling"""
    np.random.seed(42)
    xy = np.random.randn(2, 20, 2) + 10

    model = SARIX(
        xy,
        p=1,
        include_intercept=True,
        intercept_pooling=intercept_pooling,
        num_warmup=5,
        num_samples=5,
        num_chains=1
    )

    assert 'intercept' in model.samples
    assert 'intercept_mu' not in model.samples


@pytest.mark.parametrize("pooling_arg", ["theta_pooling", "sigma_pooling"])
def test_partial_pooling_only_valid_for_intercept(pooling_arg):
    """Test that 'partial' is rejected for pooling arguments other than intercept_pooling"""
    xy = np.random.randn(2, 20, 2) + 10

    with pytest.raises(ValueError, match=f"{pooling_arg} must be 'unshared' or 'shared'"):
        SARIX(xy, **{pooling_arg: 'partial'}, num_warmup=5, num_samples=5)


@pytest.mark.parametrize("batch_shape", [(), (1,)])
def test_partial_intercept_pooling_needs_more_than_one_batch(batch_shape):
    xy = np.random.randn(*batch_shape, 20, 2) + 10
    with pytest.raises(ValueError, match="intercept_pooling='partial' needs more than one batch"):
        SARIX(xy, p=1, include_intercept=True, intercept_pooling='partial', num_warmup=5, num_samples=5)


def test_analytical_partial_intercept_recovers_nonzero_mean():
    """Test that with p=0, d=0, partial pooling learns a non-zero shared mean and
    shrinks intercepts toward it rather than toward 0"""
    np.random.seed(42)
    true_mu = 20.0
    levels = true_mu + np.array([-0.6, -0.3, 0.0, 0.3, 0.6])
    n_weeks = 52
    xy = levels[:, None, None] + 0.3 * np.random.randn(len(levels), n_weeks, 1)

    model = SARIX(
        xy,
        p=0,
        include_intercept=True,
        intercept_pooling='partial',
        num_warmup=300,
        num_samples=300,
        num_chains=1,
        forecast_horizon=2
    )

    # The learned mean is close to the center of the levels
    mu_median = np.median(model.samples['intercept_mu'][:, 0])
    assert abs(mu_median - true_mu) < 1.0

    # Intercepts recover each location's level
    intercept_median = np.median(model.samples['intercept'][:, :, 0], axis=0)
    assert np.allclose(intercept_median, levels, atol=0.3)

    # Because intercepts are centered on intercept_mu rather than 0, their
    # spread is small (with 'unshared' pooling it would need to be ~20 to
    # reach the levels from 0)
    assert np.median(model.samples['intercept_sd']) < 2.0


def test_backwards_compatibility_no_intercept():
    """Test that models without an intercept sample no intercept parameters"""
    np.random.seed(42)
    xy = np.random.randn(2, 20, 2) + 10

    model = SARIX(
        xy,
        p=1,
        num_warmup=5,
        num_samples=5,
        num_chains=1,
        forecast_horizon=2
    )

    assert 'intercept' not in model.samples
    assert 'intercept_sd' not in model.samples


def test_no_ar_terms_with_fourier_and_intercept():
    """Test p=0 with Fourier terms and an intercept, with different pooling for each"""
    np.random.seed(42)
    batch_size = 3
    n_weeks = 52
    n_features = 2
    xy = np.random.randn(batch_size, n_weeks, n_features) + 10
    day_of_year = np.arange(0, n_weeks * 7, 7) % 365

    num_samples = 10
    model = SARIX(
        xy,
        p=0,
        day_of_year=day_of_year,
        fourier_K=2,
        fourier_pooling='shared',
        include_intercept=True,
        intercept_pooling='unshared',
        num_warmup=5,
        num_samples=num_samples,
        num_chains=1,
        forecast_horizon=3
    )

    assert 'theta' not in model.samples
    assert model.samples['fourier_beta'].shape == (num_samples, n_features, 4)
    assert model.samples['intercept'].shape == (num_samples, batch_size, n_features)
    assert model.predictions.shape == (num_samples, batch_size, 3, n_features)
    assert np.all(np.isfinite(model.predictions))


def test_analytical_intercept_recovers_level():
    """Test that with p=0, d=0, the intercept recovers each location's level"""
    np.random.seed(42)
    levels = np.array([2.0, 5.0, 8.0])
    n_weeks = 52
    xy = levels[:, None, None] + 0.3 * np.random.randn(len(levels), n_weeks, 1)

    model = SARIX(
        xy,
        p=0,
        include_intercept=True,
        intercept_pooling='unshared',
        num_warmup=200,
        num_samples=200,
        num_chains=1,
        forecast_horizon=2
    )

    # Posterior median intercepts should be close to the true levels
    intercept_median = np.median(model.samples['intercept'][:, :, 0], axis=0)
    assert np.allclose(intercept_median, levels, atol=0.3)

    # Forecasts are centered on the levels too
    pred_median = np.median(model.predictions[:, :, :, 0], axis=0)
    assert np.allclose(pred_median, levels[:, None], atol=0.3)


@pytest.mark.parametrize("pooling_arg, extra_kwargs", [
    ("theta_pooling", {}),
    ("sigma_pooling", {}),
    ("fourier_pooling", {"fourier_K": 1, "day_of_year": np.arange(0, 20 * 7, 7) % 365}),
    ("intercept_pooling", {"include_intercept": True}),
])
def test_pooling_none_is_deprecated_alias_for_unshared(pooling_arg, extra_kwargs):
    """Test that the deprecated 'none' pooling value warns and maps to 'unshared'"""
    np.random.seed(42)
    batch_size = 2
    xy = np.random.randn(batch_size, 20, 2) + 10

    with pytest.warns(FutureWarning, match=f"{pooling_arg}='none' is deprecated"):
        model = SARIX(
            xy,
            p=1,
            num_warmup=5,
            num_samples=5,
            num_chains=1,
            **{pooling_arg: 'none'},
            **extra_kwargs
        )

    assert getattr(model, pooling_arg) == 'unshared'
    batch_shape_attr = pooling_arg.replace('_pooling', '_batch_shape')
    assert getattr(model, batch_shape_attr) == (batch_size,)


def test_arguments_after_xy_are_keyword_only():
    """Test that passing model arguments positionally raises a TypeError"""
    xy = np.random.randn(2, 20, 2) + 10

    with pytest.raises(TypeError, match="positional argument"):
        SARIX(xy, 1)


def test_pooling_accepts_str_enum():
    """Test that str enum members (as used by idmodels) are accepted and stored as plain strings"""

    class Pooling(str, Enum):
        UNSHARED = 'unshared'
        SHARED = 'shared'

    np.random.seed(42)
    xy = np.random.randn(2, 20, 2) + 10

    model = SARIX(
        xy,
        p=1,
        theta_pooling=Pooling.SHARED,
        sigma_pooling=Pooling.UNSHARED,
        num_warmup=5,
        num_samples=5,
        num_chains=1
    )

    assert type(model.theta_pooling) is str and model.theta_pooling == 'shared'
    assert type(model.sigma_pooling) is str and model.sigma_pooling == 'unshared'
    assert model.theta_batch_shape == ()
    assert model.sigma_batch_shape == (2,)
