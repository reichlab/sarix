"""Tests for t-distributed innovations (innovation_dist='t')."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from numpyro import handlers
from numpyro.infer import Predictive

from sarix.sarix import SARIX, _log_df_excess_moments, _standardized_t_scale

FAST = dict(num_warmup=20, num_samples=20, num_chains=1)


def ar1_data(B=2, T=60, phi=0.7, sd=0.1, seed=0):
    rng = np.random.default_rng(seed)
    z = np.zeros((B, T))
    for t in range(1, T):
        z[:, t] = phi * z[:, t - 1] + sd * rng.standard_t(3, size=B)
    return z[..., None] + 5.0


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(innovation_dist='cauchy'), "innovation_dist must be 'normal' or 't'"),
        (dict(innovation_dist='t'), "innovation_df_pooling must be specified"),
        (dict(innovation_df_pooling='shared'), "innovation_df_pooling should not be specified"),
        (dict(innovation_dist='t', innovation_df_pooling='bogus'), "must be 'unshared', 'shared' or 'partial'"),
        (dict(innovation_dist='t', innovation_df_pooling='shared', innovation_df_prior_scale=0.0),
         "innovation_df_prior_scale must be a positive, finite scalar"),
        (dict(innovation_dist='t', innovation_df_pooling='shared', innovation_df_prior_scale=float('nan')),
         "innovation_df_prior_scale must be a positive, finite scalar"),
        (dict(innovation_dist='t', innovation_df_pooling='shared', innovation_df_prior_scale=None),
         "innovation_df_prior_scale must be a positive, finite scalar"),
        (dict(innovation_dist='t', innovation_df_pooling='shared', innovation_df_prior_scale=[10.0]),
         "innovation_df_prior_scale must be a positive, finite scalar"),
        (dict(innovation_dist='t', innovation_df_pooling='unshared', innovation_df_prior_scale=np.array([1., 10.])),
         "innovation_df_prior_scale must be a positive, finite scalar"),
    ],
)
def test_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        SARIX(ar1_data(T=30), p=1, **FAST, **kwargs)


def test_unused_prior_scale_is_not_validated():
    """With normal innovations, innovation_df_prior_scale is unused."""
    SARIX(ar1_data(T=30), p=1, innovation_df_prior_scale=None, **FAST)


@pytest.mark.parametrize(
    "innovation_dist, match",
    [("t", "must be 'unshared', 'shared' or 'partial'"), ("normal", "should not be specified")],
)
def test_df_pooling_rejects_deprecated_none_alias(innovation_dist, match):
    """innovation_df_pooling is new, so 'none' is an error, not a deprecated alias with a FutureWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        with pytest.raises(ValueError, match=match):
            SARIX(ar1_data(T=30), p=1, innovation_dist=innovation_dist, innovation_df_pooling='none', **FAST)


def _trace(m, values):
    return handlers.trace(handlers.seed(handlers.substitute(m.model, data=values), 0)).get_trace(m.xy)


@pytest.mark.parametrize("pooling", ["unshared", "shared"])
def test_likelihood_is_standardized_student_t(pooling):
    """The innovations' log density is a sum of t log densities with sd sigma and each batch's df."""
    xy = ar1_data(B=3, T=30)
    m = SARIX(xy, p=1, theta_pooling='shared', sigma_pooling='unshared', innovation_dist='t',
              innovation_df_pooling=pooling, **FAST)
    theta, sigma = 0.6, jnp.array([[0.1], [0.2], [0.3]])
    df = jnp.array([2.5, 5.0, 30.0]) if pooling == 'unshared' else jnp.array(4.0)
    tr = _trace(m, {"theta_sd": jnp.ones(1), "theta": jnp.array([theta]), "sigma": sigma,
                    "innovation_df_excess": df - 2})
    np.testing.assert_allclose(tr["innovation_df"]["value"], df, rtol=1e-6)
    site = tr["step_innovations"]
    actual = site["fn"].log_prob(site["value"]).sum()

    innov = xy[:, 1:, 0] - theta * xy[:, :-1, 0]
    df_b = jnp.broadcast_to(df, (3,))[:, None]
    expected = dist.StudentT(df_b, 0.0, sigma * jnp.sqrt((df_b - 2) / df_b)).log_prob(innov).sum()
    np.testing.assert_allclose(actual, expected, rtol=1e-5)

    # prior on df: log(df - 2) ~ Normal(m, s)
    loc, scale = _log_df_excess_moments(10.0)
    site = tr["innovation_df_excess"]
    np.testing.assert_allclose(site["fn"].log_prob(site["value"]).sum(),
                               dist.LogNormal(loc, scale).log_prob(df - 2).sum(), rtol=1e-5)


@pytest.mark.parametrize("pooling", ["unshared", "shared", "partial"])
def test_prior_predictive_has_same_df_marginal(pooling):
    """Predictive samples the prior, and each batch's log(df - 2) is Normal(m, s) under every pooling option."""
    m = SARIX(ar1_data(B=2, T=30), p=1, theta_pooling='shared', innovation_dist='t',
              innovation_df_pooling=pooling, **FAST)
    n = 20000
    samples = Predictive(m.model, num_samples=n)(jax.random.PRNGKey(0), m.xy)
    assert samples["innovation_df"].shape == (n,) + m.innovation_df_batch_shape
    log_excess = np.log(samples["innovation_df_excess"])
    loc, scale = m.innovation_df_log_prior
    np.testing.assert_allclose(log_excess.mean(axis=0), loc, atol=0.05)
    np.testing.assert_allclose(log_excess.std(axis=0), scale, rtol=0.03)


@pytest.mark.parametrize("pooling", ["unshared", "partial"])
def test_likelihood_finite_when_df_rounds_to_2(pooling):
    """df - 2 = exp(-20) is lost when df is formed in float32, but the likelihood stays finite."""
    m = SARIX(ar1_data(B=2, T=30), p=1, theta_pooling='shared', innovation_dist='t',
              innovation_df_pooling=pooling, **FAST)
    excess = jnp.full((2,), jnp.exp(-20.0))
    values = {"theta_sd": jnp.ones(1), "theta": jnp.array([0.6]), "sigma": jnp.full((2, 1), 0.1)}
    if pooling == 'partial':
        # rho = 1: log(df - 2) = m + s * common = -20
        loc, scale = m.innovation_df_log_prior
        values.update(innovation_df_rho=1.0, innovation_df_common=(-20.0 - loc) / scale,
                      innovation_df_decentered=jnp.zeros(2))
    else:
        values["innovation_df_excess"] = excess
    tr = _trace(m, values)
    assert (tr["innovation_df"]["value"] == 2.0).all()
    np.testing.assert_allclose(tr["innovation_df_excess"]["value"], excess, rtol=1e-5)
    site = tr["step_innovations"]
    assert np.isfinite(site["fn"].log_prob(site["value"]).sum())


@pytest.mark.parametrize("rho", [0.0, 0.36, 1.0])
def test_partial_pooling_df(rho):
    """log(df - 2) = m + s * (sqrt(rho) * common + sqrt(1 - rho) * decentered); rho = 1 gives a common df."""
    m = SARIX(ar1_data(B=3, T=30), p=1, theta_pooling='shared', innovation_dist='t',
              innovation_df_pooling='partial', **FAST)
    loc, scale = m.innovation_df_log_prior
    decentered = np.array([-1.0, 0.0, 2.0])
    tr = _trace(m, {"innovation_df_rho": rho, "innovation_df_common": 0.5,
                    "innovation_df_decentered": jnp.array(decentered)})
    excess = np.exp(loc + scale * (np.sqrt(rho) * 0.5 + np.sqrt(1 - rho) * decentered))
    np.testing.assert_allclose(tr["innovation_df_excess"]["value"], excess, rtol=1e-5)
    np.testing.assert_allclose(tr["innovation_df"]["value"], 2.0 + excess, rtol=1e-6)
    assert m.samples["innovation_df"].shape == (FAST["num_samples"], 3)
    assert (m.samples["innovation_df"] > 2).all()


def test_standardized_t_scale_gives_sd_sigma():
    """Draws from the t with the standardized scale have sd sigma for each variable, with each batch's df
    shared by its variables. df is kept above 4 so the sample sd has finite variance."""
    sigma = jnp.array([[1.0, 2.0, 0.5], [0.1, 0.2, 0.05]])
    df_excess = jnp.array([4.0, 28.0])
    d = dist.StudentT((2.0 + df_excess)[..., None], 0.0, _standardized_t_scale(sigma, df_excess))
    x = np.asarray(d.sample(jax.random.PRNGKey(0), (500_000,)), dtype=np.float64)
    np.testing.assert_allclose(x.std(axis=0), sigma, rtol=0.03)


def _two_variable_data(B=2, T=30):
    """ar1_data with a second, independent AR(1) series as a covariate."""
    return np.concatenate([ar1_data(B=B, T=T, seed=0), ar1_data(B=B, T=T, seed=1)], axis=-1)


@pytest.mark.parametrize("innovation_dist", ["normal", "t"])
def test_likelihood_independent_across_variables(innovation_dist):
    """The innovations' log density is a sum of univariate log densities over the variables, with each batch's
    df shared by its variables. A multivariate t would not factor this way."""
    t_args = dict(innovation_df_pooling='unshared') if innovation_dist == 't' else {}
    m = SARIX(_two_variable_data(), p=1, theta_pooling='shared', sigma_pooling='unshared',
              innovation_dist=innovation_dist, **t_args, **FAST)
    sigma = jnp.array([[0.1, 0.3], [0.2, 0.05]])
    values = {"theta_sd": jnp.ones(1), "theta": jnp.full(m.samples["theta"].shape[1:], 0.2), "sigma": sigma}
    df = jnp.array([2.5, 6.0])
    if innovation_dist == 't':
        values["innovation_df_excess"] = df - 2
    site = _trace(m, values)["step_innovations"]
    innov = site["value"]
    assert site["fn"].event_shape == (2,)
    sd = sigma[:, None, :]
    if innovation_dist == 'normal':
        expected = dist.Normal(0.0, sd).log_prob(innov).sum()
    else:
        df_b = df[:, None, None]
        expected = dist.StudentT(df_b, 0.0, sd * jnp.sqrt((df_b - 2) / df_b)).log_prob(innov).sum()
    np.testing.assert_allclose(site["fn"].log_prob(innov).sum(), expected, rtol=1e-5)


def test_predict_shock_magnitudes_independent_across_variables():
    """In forecasts, a large shock to one variable does not make a large shock to the other more likely.
    Under a multivariate t with df = 3, P(|x2| > 3 sd given |x1| > 3 sd) is about 0.25; independently it is
    about 0.014."""
    m = SARIX(_two_variable_data(B=1), p=1, theta_pooling='shared', innovation_dist='t',
              innovation_df_pooling='shared', forecast_horizon=1, **FAST)
    n = 200_000
    m.samples = {"theta_sd": jnp.ones((n, 1)), "theta": jnp.zeros((n,) + m.samples["theta"].shape[1:]),
                 "sigma": jnp.ones((n,) + m.samples["sigma"].shape[1:]),
                 "innovation_df_excess": jnp.full((n,), 1.0)}
    pred = m.predict(jax.random.PRNGKey(0))[:, 0, 0, :]
    assert pred.shape == (n, 2)
    big1, big2 = np.abs(pred[:, 0]) > 3, np.abs(pred[:, 1]) > 3
    assert big1.sum() > 1000
    assert big2[big1].mean() < 2 * big2.mean() + 0.01


@pytest.mark.parametrize("prior_scale", [1.0, 10.0, 100.0])
def test_log_df_excess_moments(prior_scale):
    """Moments of log(df - 2) under the truncated Gamma prior match Monte Carlo."""
    rng = np.random.default_rng(0)
    df = rng.gamma(2.0, prior_scale, 2_000_000)
    u = np.log(df[df > 2] - 2)
    np.testing.assert_allclose(_log_df_excess_moments(prior_scale), (u.mean(), u.std()), atol=0.005)


@pytest.mark.parametrize("pooling", ["unshared", "shared", "partial"])
def test_predict_uses_each_batch_df_and_sigma_is_sd(pooling):
    """Forecast innovations have sd sigma, with heavier tails for a batch with small df."""
    m = SARIX(ar1_data(B=2, T=30), p=1, theta_pooling='shared', sigma_pooling='unshared', innovation_dist='t',
              innovation_df_pooling=pooling, forecast_horizon=1, **FAST)
    n = 20000
    df = jnp.tile(jnp.array([2.5, 1e6]), (n, 1)) if pooling != 'shared' else jnp.full((n,), 3.0)
    m.samples = {"theta_sd": jnp.ones((n, 1)), "theta": jnp.zeros((n, 1)), "sigma": jnp.ones((n, 2, 1)),
                 "innovation_df_excess": df - 2}
    pred = m.predict(jax.random.PRNGKey(0))[..., 0, 0]
    assert pred.shape == (n, 2)
    # standardized: the interquartile range is narrower than the normal's 1.349 when df is small
    iqr = np.subtract(*np.percentile(pred, [75, 25], axis=0))
    if pooling == 'shared':
        np.testing.assert_allclose(iqr[0], iqr[1], rtol=0.05)
        assert iqr[0] < 1.2
    else:
        assert iqr[0] < 0.9
        np.testing.assert_allclose(iqr[1], 1.349, rtol=0.05)


@pytest.mark.parametrize("pooling", ["unshared", "shared", "partial"])
def test_fit_with_fourier_and_calendar_effects(pooling):
    B, T, h = 3, 60, 3
    lab = np.zeros((T + h, 1), dtype=int)
    lab[np.arange(5, T + h, 13), 0] = 1
    m = SARIX(ar1_data(B=B, T=T), p=2, theta_pooling='shared', sigma_pooling='unshared', innovation_dist='t',
              innovation_df_pooling=pooling, fourier_K=2, fourier_pooling='shared',
              day_of_year=(np.arange(T) * 7) % 365 + 1, calendar_labels=lab, calendar_pooling='shared',
              forecast_horizon=h, **FAST)
    df_shape = () if pooling == 'shared' else (B,)
    assert m.samples["innovation_df"].shape == (FAST["num_samples"],) + df_shape
    np.testing.assert_allclose(m.samples["innovation_df"], 2.0 + m.samples["innovation_df_excess"], rtol=1e-6)
    assert m.predictions.shape == (FAST["num_samples"], B, h, 1)
    assert np.isfinite(m.predictions).all()


@pytest.mark.parametrize("pooling", ["unshared", "shared"])
def test_unbatched_fit(pooling):
    m = SARIX(ar1_data(B=1, T=40)[0], p=1, innovation_dist='t', innovation_df_pooling=pooling, forecast_horizon=2,
              **FAST)
    assert m.samples["innovation_df"].shape == (FAST["num_samples"],)
    assert m.predictions.shape == (FAST["num_samples"], 2, 1)


@pytest.mark.parametrize("batch_shape", [(), (1,)])
def test_partial_df_pooling_needs_more_than_one_batch(batch_shape):
    xy = ar1_data(B=1, T=40).reshape(*batch_shape, 40, 1)
    with pytest.raises(ValueError, match="innovation_df_pooling='partial' needs more than one batch"):
        SARIX(xy, p=1, innovation_dist='t', innovation_df_pooling='partial', **FAST)
