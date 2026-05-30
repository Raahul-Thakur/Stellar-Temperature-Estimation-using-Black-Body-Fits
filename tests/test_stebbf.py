import argparse

import numpy as np
import pandas as pd

import STEBBF


def synthetic_passbands():
    wavelengths = np.linspace(350e-9, 1000e-9, 80)
    responses = {
        "BP": np.exp(-0.5 * ((wavelengths - 510e-9) / 60e-9) ** 2),
        "G": np.exp(-0.5 * ((wavelengths - 620e-9) / 90e-9) ** 2),
        "RP": np.exp(-0.5 * ((wavelengths - 780e-9) / 80e-9) ** 2),
    }
    return wavelengths, responses


def test_planck_lambda_positive_and_temperature_sensitive():
    wavelengths = np.array([500e-9, 700e-9])
    cool = STEBBF.planck_lambda(wavelengths, 4000.0)
    hot = STEBBF.planck_lambda(wavelengths, 7000.0)
    assert np.all(cool > 0)
    assert np.all(hot > cool)


def test_row_to_flux_lambda_returns_three_positive_bands():
    row = pd.Series(
        {
            "fit_bp_mag": 7.1,
            "fit_g_mag": 6.8,
            "fit_rp_mag": 6.4,
            "phot_bp_mean_flux": 1000.0,
            "phot_g_mean_flux": 1200.0,
            "phot_rp_mean_flux": 1300.0,
            "phot_bp_mean_flux_error": 5.0,
            "phot_g_mean_flux_error": 5.0,
            "phot_rp_mean_flux_error": 5.0,
        }
    )
    flux = STEBBF.row_to_flux_lambda(row)
    error = STEBBF.row_to_flux_lambda_error(row, flux)
    assert flux.shape == (3,)
    assert error.shape == (3,)
    assert np.all(flux > 0)
    assert np.all(error > 0)


def test_bandpass_integrated_planck_returns_finite_values():
    wavelengths, responses = synthetic_passbands()
    values = STEBBF.bandpass_integrated_planck(5800.0, wavelengths, responses)
    assert values.shape == (3,)
    assert np.all(np.isfinite(values))
    assert np.all(values > 0)


def test_apply_quality_cuts_filters_bad_rows():
    args = argparse.Namespace(
        no_color_cut=False,
        bp_rp_min=0.2,
        bp_rp_max=1.5,
        sample_size=1,
        source="gaia",
    )
    df = pd.DataFrame(
        [
            {
                "phot_bp_mean_mag": 7.0,
                "phot_g_mean_mag": 6.7,
                "phot_rp_mean_mag": 6.3,
                "phot_bp_mean_flux": 1000.0,
                "phot_g_mean_flux": 1200.0,
                "phot_rp_mean_flux": 1400.0,
                "phot_bp_mean_flux_error": 5.0,
                "phot_g_mean_flux_error": 5.0,
                "phot_rp_mean_flux_error": 5.0,
                "phot_bp_mean_flux_over_error": 200.0,
                "phot_g_mean_flux_over_error": 240.0,
                "phot_rp_mean_flux_over_error": 280.0,
                "phot_proc_mode": 0,
                "duplicated_source": False,
            },
            {
                "phot_bp_mean_mag": 7.0,
                "phot_g_mean_mag": 6.7,
                "phot_rp_mean_mag": 6.3,
                "phot_bp_mean_flux": -1.0,
                "phot_g_mean_flux": 1200.0,
                "phot_rp_mean_flux": 1400.0,
                "phot_bp_mean_flux_error": 5.0,
                "phot_g_mean_flux_error": 5.0,
                "phot_rp_mean_flux_error": 5.0,
                "phot_bp_mean_flux_over_error": 200.0,
                "phot_g_mean_flux_over_error": 240.0,
                "phot_rp_mean_flux_over_error": 280.0,
                "phot_proc_mode": 0,
                "duplicated_source": False,
            },
        ]
    )
    clean = STEBBF.apply_quality_cuts(df, args)
    assert len(clean) == 1
    assert clean.iloc[0]["phot_bp_mean_flux"] > 0


def test_fit_temperature_for_star_recovers_synthetic_temperature():
    wavelengths, responses = synthetic_passbands()
    true_t = 6100.0
    scale = 1e-20
    flux = scale * STEBBF.model_flux_points(true_t, "passband", wavelengths, responses)
    error = flux * 0.03
    fitted_t, fitted_scale, ok = STEBBF.fit_temperature_for_star(
        flux,
        error,
        wavelengths,
        responses,
        mode="passband",
    )
    assert ok
    assert abs(fitted_t - true_t) < 150
    assert fitted_scale > 0
