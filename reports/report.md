# Stellar Temperature Estimation Report

## Aim
Estimate stellar effective temperatures from Gaia BP/G/RP photometry using scaled black-body fits, then compare those temperatures with Gaia DR3 `teff_gspphot`.

## Method
The primary model integrates a Planck spectrum through Gaia passband response curves. A secondary pivot-wavelength model is also fitted to show how much the result changes when each broad passband is represented by a single wavelength.

## Key Metrics
|                                |         value |
|:-------------------------------|--------------:|
| N stars                        |   50          |
| Mean black-body T [K]          | 6303.67       |
| Median black-body T [K]        | 5333.91       |
| Mean Gaia T [K]                | 5865.75       |
| Median Gaia T [K]              | 5208.9        |
| Mean delta_T [K]               |  437.921      |
| MAE delta_T [K]                |  438.272      |
| RMSE delta_T [K]               |  657.364      |
| Median |delta_T| [K]           |  146.726      |
| Pearson r                      |    0.993166   |
| Spearman r                     |    0.996158   |
| Median MC T uncertainty [K]    |  101.564      |
| Median reduced chi2            |    0.0192004  |
| Median fractional fit residual |    0.00159897 |
| Likely bad fits                |    9          |
| Fits at temperature boundary   |    0          |
| Extinction-corrected stars     |   50          |

## Fitting Mode Comparison
| mode                |   n |   bias_mean_delta_k |   mae_k |   rmse_k |   median_abs_error_k |   pearson_r |   spearman_r |
|:--------------------|----:|--------------------:|--------:|---------:|---------------------:|------------:|-------------:|
| passband_integrated |  50 |             437.921 | 438.272 |  657.364 |             146.726  |    0.993166 |     0.996158 |
| pivot_wavelength    |  50 |             284.138 | 284.41  |  449.549 |              90.0626 |    0.997372 |     0.996158 |

## Colour Group Summary
| colour_group   |   n |   mean_bp_rp |   mean_delta_k |    mae_k |   median_abs_error_k |   median_reduced_chi2 |   likely_bad_fits |
|:---------------|----:|-------------:|---------------:|---------:|---------------------:|----------------------:|------------------:|
| hot/blue       |  11 |     0.337377 |      1261      | 1261     |             1194.26  |            0.0055536  |                 9 |
| solar-like     |  11 |     0.661274 |       510.542  |  510.542 |              490.433 |            0.00325197 |                 0 |
| cool/red       |  28 |     1.20474  |        86.0389 |   86.667 |               80.425 |            0.0419011  |                 0 |

## Plot Interpretation
- `01_example_star_blackbody_fit.png`: Shows one star's Gaia BP/G/RP flux points against the fitted Planck curve.
- `02_gaia_vs_blackbody_temperature.png`: Compares fitted temperatures against Gaia DR3 GSP-Phot temperatures; points near the 1:1 line agree best.
- `03_temperature_residual_histogram.png`: Shows the distribution of temperature errors relative to Gaia.
- `04_research_diagnostic_grid.png`: Summarises colour, brightness, and residual trends across the sample.
- `05_fit_quality_diagnostics.png`: Checks uncertainty, reduced chi-square, and possible photometric contamination.
- `06_best_and_worst_fit_examples.png`: Contrasts the best examples with the largest residual examples.
- `07_publication_residual_panels.png`: Publication-style residual and error-bar panels for final discussion.

## Limitations
Real stellar spectra are not perfect black bodies. Absorption lines, metallicity, surface gravity, binaries, extinction uncertainties, and Gaia's broad BP/G/RP passbands all introduce structure that a simple Planck curve cannot model exactly.

## Outputs
Detailed CSV tables and figures are saved in `plots/`; provenance is saved in `reports/data_provenance.json`.
