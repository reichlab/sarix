# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Level-dependent innovation scale**: new `sigma_level` parameter. With `sigma_level=True`, each variable's
  innovation standard deviation at time t is `sigma * softplus(a + b * (w[t-1] - c)) / softplus(a)`, where `w` is
  the variable on the modeled scale (with calendar effects divided out, if any) and `c = sigma_level_center` (a new
  attribute) is the mean of its observed values on the modeled scale. `b` is `sigma_level_coef` and `a` is `sigma_level_offset`, one per variable and shared across
  batches. Forecasts use the previous simulated value. `predict` warns about forecast paths that are non-finite on
  the modeled scale, and fitting also warns about paths that are finite on the modeled scale but overflow when the
  transformation is undone (for example with `transform='log'`). Works with normal and t innovations. Requires
  `d=0`, `D=0` and at least one AR lag. See the class docstring for the details.
  - New `sigma_level_pooling` parameter (`'unshared'`, `'shared'` or `'partial'`), required with `sigma_level=True`.
    The deprecated alias `'none'` is not accepted.
  - New prior scales: `sigma_level_prior_scale` for the coefficients (by default set from the data: 1 / sd of each
    variable about `sigma_level_center`, on the modeled scale) and `sigma_level_offset_prior_scale` (default 2.0)
    for the offset. Each batch's coefficient has the same Normal(0, `sigma_level_prior_scale`) prior under every
    pooling option. `'partial'` splits its variance into a part common to all batches and a part for each batch,
    with the common share `sigma_level_rho` ~ Uniform(0, 1) learned (0 is `'unshared'`, 1 is `'shared'`).
- **t-distributed innovations**: new `innovation_dist` parameter (`'normal'`, the default, or `'t'`). With
  `'t'`, innovations are Student's t with `innovation_df` > 2 degrees of freedom, standardized so that `sigma`
  remains the innovation standard deviation. Innovations are independent across variables; each batch's
  `innovation_df` is shared by all its variables. `innovation_df` - 2 has a log-normal prior, so the
  variance is finite. Its log-mean and log-sd match those of the Juárez and Steel (2010) prior,
  Gamma(shape 2, scale `innovation_df_prior_scale`) truncated to `innovation_df` > 2 (default scale 10)
  - New `innovation_df_pooling` parameter (`'unshared'`, `'shared'` or `'partial'`), required with
    `innovation_dist='t'`. Each batch's df has the same prior under every option. `'partial'` splits the
    variance of log(`innovation_df` - 2) into a part common to all batches and a part for each batch, with
    the common share `innovation_df_rho` ~ Uniform(0, 1) learned (0 is `'unshared'`, 1 is `'shared'`)
  - The samples hold `innovation_df` and `innovation_df_excess` (`innovation_df` - 2). The model works with
    `innovation_df_excess`, so the likelihood stays finite when `innovation_df` is very close to 2 in float32
- **Calendar effects** (e.g. holidays): new `calendar_labels` parameter, an integer array laid out like `xy`
  over the data and forecast time points (0 = no effect, 1..K = a multiplicative effect). Each variable with
  a non-zero label gets its own effects (listed in the new `calendar_variables` attribute); a trailing label
  axis of length 1 gives effects to every variable, covariates included. The likelihood includes the Jacobian of
  the adjustment, and forecasts at labelled time points include the effects. See the class docstring.
  - New `calendar_pooling` parameter (`'unshared'`, `'shared'` or `'partial'`), required with
    `calendar_labels`. Effects are separate for each batch under `'unshared'` and `'partial'`; `'partial'`
    shrinks them toward a learned common effect `calendar_effect_mu` (non-centered parameterization)
  - New `calendar_effect_sd_prior_scale` and `calendar_effect_mu_prior_scale` parameters
  - Warns when an effect's label never occurs at a data time point (e.g. occurs only in the forecast horizon),
    so that the effect is drawn from the prior, and when a variable with effects and power > 0 takes values
    below `-input_center`, which cannot come from a positive quantity on the original scale
- **Input scale description**: new `input_power` and `input_center` parameters (only with
  `transform='none'`) declare that `xy` was power-transformed (power 0 = log) and centered before being
  passed to SARIX. They are used only by calendar effects, which then act as multipliers on the original
  scale (with power 0, as additive shifts on the scale of `xy`)
- **Divergence count**: the number of divergent MCMC transitions is stored in the new `num_divergences` attribute
- **Models with no autoregressive terms**: SARIX now supports `p=0` and `P=0`, where the predictive mean
  comes only from the intercept and/or Fourier terms. `theta` and `theta_sd` are not sampled in this case.
- **Optional intercept**: New `include_intercept` parameter adds an intercept for each variable
  - New `intercept_pooling` parameter (`'unshared'`, `'shared'` or `'partial'`), required when `include_intercept=True`
    and must be `None` otherwise
  - New `intercept_sd_prior_scale` parameter for the HalfCauchy prior on the intercept standard deviation
  - `intercept_pooling='partial'` gives each batch its own intercept with a hierarchical prior
    `intercept ~ Normal(intercept_mu, intercept_sd)`, where `intercept_mu` is a learned mean per variable
    with prior `Normal(0, intercept_mu_prior_scale)`. Intercepts are then shrunk toward a shared, possibly
    non-zero mean rather than toward 0
  - New `intercept_mu_prior_scale` parameter. By default (`None`) it is set from the data: for each
    variable, 2.5 times the root mean square of its values on the modeled scale. A scalar or a
    per-variable array can be passed instead
  - The intercept is applied on the modeled scale (after transformation and differencing), so it is a
    level with `d=0` and a drift with `d=1`

### Changed
- **Breaking**: All `SARIX` constructor arguments after `xy` are now keyword-only, and they are
  reordered into groups: data (`day_of_year`), model structure, pooling, prior scales, and
  forecasting/MCMC settings. Code that passes these arguments by name is unaffected; code that
  passes them by position now raises a `TypeError`.
- An unknown `transform` value now raises a `ValueError` instead of being treated as `'none'`.

### Deprecated
- The `'none'` option for `theta_pooling`, `sigma_pooling`, `fourier_pooling` and `intercept_pooling`
  is renamed to `'unshared'`, to avoid confusion with Python's `None` (which `fourier_pooling` and
  `intercept_pooling` use to mean "not applicable"). `'none'` is still accepted for now as an alias for
  `'unshared'` but emits a `FutureWarning`, and will be removed in a future release. The defaults of
  `theta_pooling` and `sigma_pooling` are now `'unshared'` (same behavior as before).

## [0.2.0] - 2025-10-15

### Added
- **Fourier seasonality support**: Added flexible Fourier-based seasonal patterns to the SARIX model
  - New `fourier_K` parameter to control the number of harmonic pairs
  - New `day_of_year` parameter for specifying temporal information
  - Fourier features are calculated before differencing to capture seasonal patterns in levels
  - Automatic extrapolation of day-of-year values for forecast periods
  - Location-specific (unpooled) Fourier coefficients with hierarchical priors
- Comprehensive test suite with regression and analytical validation tests (src/sarix/sarix.py:1-702)
- Cross-platform reference fixtures for reproducible testing
- GitHub Actions CI workflow for automated testing on pull requests
- Prior scale parameters for better model customization:
  - `sigma_prior_scale`: Controls innovation variance prior
  - `theta_sd_prior_scale`: Controls AR coefficient variance prior
  - `fourier_beta_sd_prior_scale`: Controls Fourier coefficient variance prior

### Changed
- **Breaking**: Renamed package from `sarixfourier` to `sarix`
- **Breaking**: Renamed main module from `sarix_fourier.py` to `sarix.py`
- Migrated from `setup.py` to modern `pyproject.toml` configuration
- Updated package version from 0.0.1 to 0.2.0
- Updated package description to reflect Fourier seasonality support
- Minimum Python version now 3.11+

### Improved
- Cleaned up repository structure
- Added UV package manager support via `uv.lock`
- Enhanced model flexibility with configurable prior scales
- Better documentation of Fourier seasonality features in docstrings

### Removed
- Old `sarixfourier` module structure
- Legacy `setup.py` configuration file
- Dependency on covidcast package (removed in earlier version)

## [0.0.1] - 2024-01-01 (approximate)

### Added
- Initial implementation of SARIX (Seasonal AutoRegressive Integrated with eXogenous variables) model
- Support for autoregressive (AR) terms with parameter `p`
- Support for ordinary differencing with parameter `d`
- Support for seasonal AR terms with parameter `P`
- Support for seasonal differencing with parameter `D`
- Data transformations: sqrt, fourthrt, log
- Parameter pooling options (none, shared) for both AR coefficients and innovation variances
- MCMC inference using NumPyro and JAX
- Batch processing for multiple time series
- Multi-step ahead forecasting
- Utility functions `diff()` and `inv_diff()` for differencing operations

[0.2.0]: https://github.com/reichlab/sarix/compare/v0.0.1...v0.2.0
[0.0.1]: https://github.com/reichlab/sarix/releases/tag/v0.0.1
