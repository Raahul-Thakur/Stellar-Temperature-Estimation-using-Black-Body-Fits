# Stellar Temperature Estimation using Black Body Fits

## Aim

This project estimates stellar effective temperatures from Gaia BP/G/RP photometry by fitting scaled black-body spectra, then compares the fitted temperatures with Gaia DR3 `teff_gspphot` values.

## Dataset

The default dataset is a quality-filtered Gaia DR3 sample from `gaiadr3.gaia_source`. The script can also run in a SIMBAD named-star mode, resolving a fixed list of bright stars and fetching their nearest Gaia DR3 photometric matches.

The Gaia archive query requires:

- BP, G, and RP magnitudes and fluxes.
- BP, G, and RP flux errors.
- Gaia DR3 `teff_gspphot`.
- High signal-to-noise photometry.
- `phot_proc_mode = 0`.
- Non-duplicated sources.

Raw Gaia/SIMBAD query results are cached in `data/cache/` so repeated runs can use the same data without querying the archive again.

## Method

The script converts Gaia Vega magnitudes to AB flux densities, then to approximate `F_lambda` values at the Gaia BP/G/RP pivot wavelengths. It fits a scaled Planck function:

```text
B_lambda(lambda, T) = (2 h c^2 / lambda^5) / (exp(h c / (lambda k_B T)) - 1)
```

The scale factor absorbs the unknown stellar radius and distance:

```text
F_model(lambda) = scale * B_lambda(lambda, T)
```

Two fitting modes are compared:

- `passband_integrated`: integrates the Planck spectrum through the Gaia BP/G/RP response curves.
- `pivot_wavelength`: evaluates the Planck spectrum only at each band's pivot wavelength.

The passband-integrated model is the primary result because Gaia BP/G/RP are broad filters, not monochromatic measurements.

## Extinction Correction

By default, the code applies a simple band-specific extinction correction using Gaia `ag_gspphot` scaled by approximate Gaia coefficients:

```text
A_BP = A_G * R_BP / R_G
A_RP = A_G * R_RP / R_G
```

The default coefficients are:

```text
R_BP = 3.374
R_G  = 2.740
R_RP = 2.035
```

This is still an approximation because Gaia extinction coefficients depend on source colour, extinction, and the stellar spectrum.

## Running

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the default Gaia sample:

```powershell
python STEBBF.py
```

Useful options:

```powershell
python STEBBF.py --sample-size 100 --bp-rp-min 0.2 --bp-rp-max 1.5
python STEBBF.py --source simbad
python STEBBF.py --no-extinction
python STEBBF.py --mc-samples 500
python STEBBF.py --refresh-cache
python STEBBF.py --resolve-names
```

## Outputs

The script writes figures and CSV tables into `plots/`, and run metadata into `reports/`.

Main tables:

- `plots/stellar_temperature_fit_results.csv`: full fitted dataset with diagnostics.
- `plots/final_report_table.csv`: compact table for reporting.
- `plots/summary_statistics.csv`: global performance metrics.
- `plots/fitting_mode_comparison.csv`: passband-integrated vs pivot-wavelength fit comparison.
- `plots/colour_group_summary.csv`: performance split into hot/blue, solar-like, and cool/red groups.
- `plots/residual_correlation_table.csv`: correlations with absolute temperature residual.
- `reports/data_provenance.json`: Gaia table, ADQL query, filters, passband source, and run settings.
- `reports/report.md`: automatically generated project summary.

## Plot Interpretation

- `01_example_star_blackbody_fit.png`: compares one star's Gaia BP/G/RP flux points with the fitted black-body curve.
- `02_gaia_vs_blackbody_temperature.png`: compares fitted temperatures against Gaia DR3 temperatures. Points near the 1:1 line agree best.
- `03_temperature_residual_histogram.png`: shows the distribution of `T_fit_bb - teff_gspphot`.
- `04_research_diagnostic_grid.png`: checks whether residuals depend on colour or apparent brightness.
- `05_fit_quality_diagnostics.png`: shows uncertainty, reduced chi-square, and possible BP/RP photometric contamination.
- `06_best_and_worst_fit_examples.png`: compares the best fits with the largest-residual fits, including source labels.
- `07_publication_residual_panels.png`: publication-style residual and error-bar panels for final discussion.

## Limitations

Real stellar spectra are not perfect black bodies. Absorption lines, metallicity, surface gravity, unresolved binaries, extinction uncertainties, and the broad Gaia BP/G/RP filters can all create differences between a fitted Planck curve and Gaia's astrophysical parameter estimate.

The Gaia `teff_gspphot` values are also model-dependent reference values, not direct laboratory temperatures. Treat this project as a controlled photometric comparison, not a definitive stellar-parameter pipeline.

## Future Structure

If the project grows further, split `STEBBF.py` into:

- `data.py`: Gaia/SIMBAD queries, caching, provenance.
- `photometry.py`: passbands, extinction, magnitude-to-flux conversion.
- `fitting.py`: Planck models, curve fitting, Monte Carlo intervals.
- `plots.py`: all figure generation.
- `main.py`: command-line entry point.
