"""Stellar Temperature Estimation using Black Body Fits.

This script estimates stellar effective temperatures from Gaia BP/G/RP
photometry by fitting scaled black-body spectra, then compares the fitted
temperatures with Gaia DR3 GSP-Phot temperatures.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from astropy import constants as const
from astropy import units as u
from astropy.coordinates import SkyCoord
from astroquery.gaia import Gaia
from astroquery.simbad import Simbad
from scipy.optimize import curve_fit

ROOT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
PLOTS_DIR = ROOT_DIR / "plots"
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
REPORTS_DIR = ROOT_DIR / "reports"

PASSBAND_URL = (
    "https://www.cosmos.esa.int/documents/29201/4226701/"
    "GaiaEDR3_passbands_zeropoints.zip/"
    "b03ab6ac-8b02-9850-7586-7dd7cdbc84c9"
    "?version=1.0&t=1607614747661&download=true"
)
PASSBAND_FILE = DATA_DIR / "GaiaEDR3_passbands.dat"
GAIA_TABLE = "gaiadr3.gaia_source"
Gaia.MAIN_GAIA_TABLE = GAIA_TABLE

SIMBAD_TARGETS = [
    "Sirius",
    "Canopus",
    "Arcturus",
    "Vega",
    "Capella",
    "Rigel",
    "Procyon",
    "Betelgeuse",
    "Altair",
    "Aldebaran",
    "Spica",
    "Pollux",
    "Fomalhaut",
    "Deneb",
    "Regulus",
]

GAIA_SELECT_COLUMNS = """
  source_id,
  ra, dec,
  phot_g_mean_mag,
  phot_bp_mean_mag,
  phot_rp_mean_mag,
  phot_g_mean_flux,
  phot_g_mean_flux_error,
  phot_g_mean_flux_over_error,
  phot_bp_mean_flux,
  phot_bp_mean_flux_error,
  phot_bp_mean_flux_over_error,
  phot_rp_mean_flux,
  phot_rp_mean_flux_error,
  phot_rp_mean_flux_over_error,
  phot_bp_rp_excess_factor,
  phot_proc_mode,
  duplicated_source,
  ag_gspphot,
  ebpminrp_gspphot,
  teff_gspphot
"""

REQUIRED_GAIA_WHERE = """
  phot_bp_mean_mag IS NOT NULL
  AND phot_rp_mean_mag IS NOT NULL
  AND phot_g_mean_flux IS NOT NULL
  AND phot_bp_mean_flux IS NOT NULL
  AND phot_rp_mean_flux IS NOT NULL
  AND phot_g_mean_flux_error IS NOT NULL
  AND phot_bp_mean_flux_error IS NOT NULL
  AND phot_rp_mean_flux_error IS NOT NULL
  AND teff_gspphot IS NOT NULL
"""

BANDS = pd.DataFrame(
    {
        "band": ["BP", "G", "RP"],
        "mag_col": ["fit_bp_mag", "fit_g_mag", "fit_rp_mag"],
        "flux_col": ["phot_bp_mean_flux", "phot_g_mean_flux", "phot_rp_mean_flux"],
        "flux_error_col": [
            "phot_bp_mean_flux_error",
            "phot_g_mean_flux_error",
            "phot_rp_mean_flux_error",
        ],
        "pivot_nm": [510.97, 621.79, 776.91],
        "zp_vega": [25.3385, 25.6874, 24.7479],
        "zp_ab": [25.3540, 25.8010, 25.1040],
    }
)

BAND_WAVELENGTHS = BANDS["pivot_nm"].to_numpy(dtype=float) * 1e-9
EXTINCTION_COEFFICIENTS = {"BP": 3.374, "G": 2.740, "RP": 2.035}
FNU_AB_ZERO_SI = 3631e-26
FLUX_FRACTIONAL_ERROR_FLOOR = 0.02
TEMP_MIN_K = 2500.0
TEMP_MAX_K = 30000.0
TEMP_BOUND_TOL_K = 1.0
h = const.h.value
c = const.c.value
k_B = const.k_B.value


def trapezoid_integral(y: np.ndarray, x: np.ndarray) -> float:
    """Use NumPy's current trapezoid API with a fallback for older installs."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit black-body temperatures to Gaia BP/G/RP photometry."
    )
    parser.add_argument("--source", choices=["gaia", "simbad"], default="gaia")
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--gaia-query-top", type=int, default=1000)
    parser.add_argument("--g-min", type=float, default=5.0)
    parser.add_argument("--g-max", type=float, default=8.0)
    parser.add_argument("--bp-rp-min", type=float, default=0.2)
    parser.add_argument("--bp-rp-max", type=float, default=1.5)
    parser.add_argument("--no-color-cut", action="store_true")
    parser.add_argument("--no-extinction", action="store_true")
    parser.add_argument("--mc-samples", type=int, default=100)
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--resolve-names", action="store_true")
    parser.add_argument("--bad-chi2", type=float, default=10.0)
    parser.add_argument("--bad-residual", type=float, default=0.10)
    parser.add_argument("--bad-delta-k", type=float, default=1000.0)
    parser.add_argument("--bp-rp-excess-max", type=float, default=1.4)
    return parser.parse_args()


def ensure_directories() -> None:
    for directory in (PLOTS_DIR, DATA_DIR, CACHE_DIR, REPORTS_DIR):
        directory.mkdir(exist_ok=True)


def save_plot(filename: str) -> Path:
    output_path = PLOTS_DIR / filename
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {output_path}")
    return output_path


def ensure_passband_file() -> Path:
    if PASSBAND_FILE.exists():
        return PASSBAND_FILE

    print("Downloading Gaia EDR3/DR3 passband response curves...")
    response = requests.get(PASSBAND_URL, timeout=60)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        PASSBAND_FILE.write_bytes(archive.read("passbands.dat"))
    return PASSBAND_FILE


def load_gaia_passbands() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    passband_path = ensure_passband_file()
    raw = np.loadtxt(passband_path)
    wavelength_m = raw[:, 0] * 1e-9
    response_by_band = {
        "BP": np.where(raw[:, 3] == 99.99, 0.0, raw[:, 3]),
        "G": np.where(raw[:, 1] == 99.99, 0.0, raw[:, 1]),
        "RP": np.where(raw[:, 5] == 99.99, 0.0, raw[:, 5]),
    }
    return wavelength_m, response_by_band


def build_gaia_query(args: argparse.Namespace) -> str:
    return f"""
SELECT TOP {args.gaia_query_top}
{GAIA_SELECT_COLUMNS}
FROM {GAIA_TABLE}
WHERE phot_g_mean_mag BETWEEN {args.g_min} AND {args.g_max}
  AND {REQUIRED_GAIA_WHERE}
ORDER BY random_index ASC
"""


def cache_path_for(prefix: str, payload: dict[str, object]) -> Path:
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return CACHE_DIR / f"{prefix}_{key}.csv"


def fetch_gaia_archive_sample(args: argparse.Namespace) -> tuple[pd.DataFrame, str, Path | None]:
    adql_query = build_gaia_query(args)
    cache_payload = {
        "source": "gaia",
        "table": GAIA_TABLE,
        "query_top": args.gaia_query_top,
        "g_min": args.g_min,
        "g_max": args.g_max,
    }
    cache_file = cache_path_for("gaia_archive", cache_payload)

    if args.cache and cache_file.exists() and not args.refresh_cache:
        print(f"Using cached Gaia query: {cache_file}")
        return pd.read_csv(cache_file), adql_query, cache_file

    print("Querying Gaia archive...")
    df_raw = Gaia.launch_job(adql_query).get_results().to_pandas()
    if args.cache:
        df_raw.to_csv(cache_file, index=False)
        print(f"Cached Gaia query: {cache_file}")
    return df_raw, adql_query, cache_file if args.cache else None


def fetch_simbad_named_stars(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str], Path | None]:
    cache_file = CACHE_DIR / "simbad_named_stars.csv"
    if args.cache and cache_file.exists() and not args.refresh_cache:
        print(f"Using cached SIMBAD/Gaia matches: {cache_file}")
        return pd.read_csv(cache_file), [], cache_file

    rows = []
    adql_queries = []
    for name in SIMBAD_TARGETS:
        simbad_result = Simbad.query_object(name)
        if simbad_result is None or len(simbad_result) == 0:
            print(f"SIMBAD target not resolved: {name}")
            continue

        row = simbad_result[0]
        ra_col = "RA" if "RA" in simbad_result.colnames else "ra"
        dec_col = "DEC" if "DEC" in simbad_result.colnames else "dec"
        coord = SkyCoord(str(row[ra_col]), str(row[dec_col]), unit=(u.hourangle, u.deg))
        radius_deg = (20 * u.arcsec).to_value(u.deg)
        adql_query = f"""
SELECT TOP 1
{GAIA_SELECT_COLUMNS},
  DISTANCE(
    POINT('ICRS', ra, dec),
    POINT('ICRS', {coord.ra.degree}, {coord.dec.degree})
  ) AS simbad_match_distance_deg
FROM {GAIA_TABLE}
WHERE {REQUIRED_GAIA_WHERE}
  AND 1 = CONTAINS(
    POINT('ICRS', ra, dec),
    CIRCLE('ICRS', {coord.ra.degree}, {coord.dec.degree}, {radius_deg})
  )
ORDER BY simbad_match_distance_deg ASC
"""
        adql_queries.append(adql_query)
        result = Gaia.launch_job(adql_query).get_results()
        if len(result) == 0:
            print(f"No Gaia DR3 photometric match found for SIMBAD target: {name}")
            continue
        match = result.to_pandas().iloc[0].copy()
        match["simbad_name"] = name
        rows.append(match)

    if not rows:
        raise RuntimeError("No SIMBAD targets produced Gaia DR3 matches.")

    df_raw = pd.DataFrame(rows).reset_index(drop=True)
    if args.cache:
        df_raw.to_csv(cache_file, index=False)
        print(f"Cached SIMBAD/Gaia matches: {cache_file}")
    return df_raw, adql_queries, cache_file if args.cache else None


def fetch_input_data(args: argparse.Namespace) -> tuple[pd.DataFrame, object, Path | None]:
    if args.source == "simbad":
        return fetch_simbad_named_stars(args)
    return fetch_gaia_archive_sample(args)


def apply_quality_cuts(df_raw: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    flux_cols = ["phot_bp_mean_flux", "phot_g_mean_flux", "phot_rp_mean_flux"]
    flux_error_cols = [
        "phot_bp_mean_flux_error",
        "phot_g_mean_flux_error",
        "phot_rp_mean_flux_error",
    ]
    snr_cols = [
        "phot_bp_mean_flux_over_error",
        "phot_g_mean_flux_over_error",
        "phot_rp_mean_flux_over_error",
    ]

    df_quality = df_raw.copy()
    df_quality["bp_rp_observed"] = df_quality["phot_bp_mean_mag"] - df_quality["phot_rp_mean_mag"]
    quality_mask = (
        np.isfinite(df_quality[flux_cols + flux_error_cols + snr_cols]).all(axis=1)
        & (df_quality[flux_cols] > 0).all(axis=1)
        & (df_quality[flux_error_cols] > 0).all(axis=1)
        & (df_quality[snr_cols] > 50).all(axis=1)
        & (df_quality["phot_proc_mode"] == 0)
        & (~df_quality["duplicated_source"].astype(bool))
    )

    if not args.no_color_cut:
        quality_mask &= df_quality["bp_rp_observed"].between(args.bp_rp_min, args.bp_rp_max)

    df_clean = df_quality.loc[quality_mask].head(args.sample_size).reset_index(drop=True)
    if len(df_clean) < args.sample_size and args.source == "gaia":
        raise RuntimeError(
            f"Only {len(df_clean)} clean stars found. Increase --gaia-query-top or relax the cuts."
        )
    return df_clean


def add_extinction_corrected_magnitudes(df_in: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    df_out = df_in.copy()
    df_out["fit_g_mag"] = df_out["phot_g_mean_mag"]
    df_out["fit_bp_mag"] = df_out["phot_bp_mean_mag"]
    df_out["fit_rp_mag"] = df_out["phot_rp_mean_mag"]
    df_out["extinction_correction_used"] = False
    df_out["a_bp_applied"] = 0.0
    df_out["a_g_applied"] = 0.0
    df_out["a_rp_applied"] = 0.0

    if args.no_extinction:
        return df_out

    ag = pd.to_numeric(df_out["ag_gspphot"], errors="coerce")
    valid = np.isfinite(ag) & (ag >= 0)
    ratio_bp = EXTINCTION_COEFFICIENTS["BP"] / EXTINCTION_COEFFICIENTS["G"]
    ratio_rp = EXTINCTION_COEFFICIENTS["RP"] / EXTINCTION_COEFFICIENTS["G"]

    a_g = ag.where(valid, 0.0)
    a_bp = (a_g * ratio_bp).clip(lower=0.0)
    a_rp = (a_g * ratio_rp).clip(lower=0.0)

    df_out.loc[valid, "fit_g_mag"] = df_out.loc[valid, "phot_g_mean_mag"] - a_g.loc[valid]
    df_out.loc[valid, "fit_bp_mag"] = df_out.loc[valid, "phot_bp_mean_mag"] - a_bp.loc[valid]
    df_out.loc[valid, "fit_rp_mag"] = df_out.loc[valid, "phot_rp_mean_mag"] - a_rp.loc[valid]
    df_out.loc[valid, "extinction_correction_used"] = True
    df_out.loc[valid, "a_bp_applied"] = a_bp.loc[valid]
    df_out.loc[valid, "a_g_applied"] = a_g.loc[valid]
    df_out.loc[valid, "a_rp_applied"] = a_rp.loc[valid]
    return df_out


def resolve_simbad_names_for_gaia_sample(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    df_out = df.copy()
    if "simbad_name" not in df_out:
        df_out["simbad_name"] = ""
    if not args.resolve_names or args.source != "gaia":
        return df_out

    print("Resolving optional SIMBAD names for Gaia-mode sources...")
    names = []
    for _, row in df_out.iterrows():
        coord = SkyCoord(float(row["ra"]) * u.deg, float(row["dec"]) * u.deg)
        result = Simbad.query_region(coord, radius=2 * u.arcsec)
        if result is None or len(result) == 0:
            names.append("")
            continue
        main_id_col = "MAIN_ID" if "MAIN_ID" in result.colnames else "main_id"
        names.append(str(result[0][main_id_col]))
    df_out["simbad_name"] = names
    return df_out


def row_to_flux_lambda(row: pd.Series, bands: pd.DataFrame = BANDS) -> np.ndarray:
    mags_vega = np.array([row[col] for col in bands["mag_col"]], dtype=float)
    mags_ab = mags_vega + (bands["zp_ab"].to_numpy() - bands["zp_vega"].to_numpy())
    f_nu = FNU_AB_ZERO_SI * 10.0 ** (-0.4 * mags_ab)
    return f_nu * c / (BAND_WAVELENGTHS**2)


def row_to_flux_lambda_error(row: pd.Series, f_lambda: np.ndarray, bands: pd.DataFrame = BANDS) -> np.ndarray:
    flux = np.array([row[col] for col in bands["flux_col"]], dtype=float)
    flux_error = np.array([row[col] for col in bands["flux_error_col"]], dtype=float)
    fractional_error = np.sqrt((flux_error / flux) ** 2 + FLUX_FRACTIONAL_ERROR_FLOOR**2)
    return f_lambda * fractional_error


def planck_lambda(lam_m: np.ndarray, temperature_k: float, scale: float = 1.0) -> np.ndarray:
    lam = np.array(lam_m, dtype=float)
    exponent = (h * c) / (lam * k_B * temperature_k)
    exponent = np.clip(exponent, 1e-3, 700)
    bb = (2.0 * h * c**2) / (lam**5 * (np.exp(exponent) - 1.0))
    return scale * bb


def bandpass_integrated_planck(
    temperature_k: float,
    passband_wavelengths: np.ndarray,
    passband_responses: dict[str, np.ndarray],
    bands: pd.DataFrame = BANDS,
) -> np.ndarray:
    bb = planck_lambda(passband_wavelengths, temperature_k, 1.0)
    integrated_fluxes = []
    for band in bands["band"]:
        response = passband_responses[band]
        weight = response * passband_wavelengths
        denominator = trapezoid_integral(weight, passband_wavelengths)
        if denominator <= 0:
            integrated_fluxes.append(np.nan)
        else:
            numerator = trapezoid_integral(bb * weight, passband_wavelengths)
            integrated_fluxes.append(numerator / denominator)
    return np.array(integrated_fluxes, dtype=float)


def model_flux_points(
    temperature_k: float,
    mode: str,
    passband_wavelengths: np.ndarray,
    passband_responses: dict[str, np.ndarray],
) -> np.ndarray:
    if mode == "pivot":
        return planck_lambda(BAND_WAVELENGTHS, temperature_k, 1.0)
    if mode == "passband":
        return bandpass_integrated_planck(temperature_k, passband_wavelengths, passband_responses)
    raise ValueError(f"Unknown fitting mode: {mode}")


def fit_temperature_for_star(
    flux_lambda: np.ndarray,
    flux_lambda_error: np.ndarray,
    passband_wavelengths: np.ndarray,
    passband_responses: dict[str, np.ndarray],
    mode: str = "passband",
) -> tuple[float, float, bool]:
    flux_lambda = np.array(flux_lambda, dtype=float)
    flux_lambda_error = np.array(flux_lambda_error, dtype=float)
    mask = np.isfinite(flux_lambda) & np.isfinite(flux_lambda_error) & (flux_lambda > 0) & (flux_lambda_error > 0)
    band_index = np.arange(len(flux_lambda), dtype=float)[mask]
    observed = flux_lambda[mask]
    sigma = flux_lambda_error[mask]

    if len(observed) < 3:
        return np.nan, np.nan, False

    t0 = 6000.0
    base0 = model_flux_points(t0, mode, passband_wavelengths, passband_responses)[mask]
    scale0 = np.nanmedian(observed / base0)

    def scaled_shape(temperature_k: float) -> np.ndarray:
        base = model_flux_points(temperature_k, mode, passband_wavelengths, passband_responses)[mask]
        return base / np.nanmedian(base0)

    def model(_band_index: np.ndarray, temperature_k: float, normalized_scale: float) -> np.ndarray:
        return normalized_scale * scaled_shape(temperature_k)

    bounds = ([TEMP_MIN_K, 0.0], [TEMP_MAX_K, np.inf])

    try:
        popt, _ = curve_fit(
            model,
            band_index,
            observed,
            p0=[t0, scale0 * np.nanmedian(base0)],
            sigma=sigma,
            absolute_sigma=True,
            bounds=bounds,
            maxfev=10000,
        )
        temperature_fit = float(popt[0])
        fitted_base = model_flux_points(temperature_fit, mode, passband_wavelengths, passband_responses)[mask]
        weights = 1.0 / sigma**2
        physical_scale = float(np.sum(weights * observed * fitted_base) / np.sum(weights * fitted_base**2))
        return temperature_fit, physical_scale, True
    except Exception:
        return np.nan, np.nan, False


def monte_carlo_temperature_summary(
    flux_lambda: np.ndarray,
    flux_lambda_error: np.ndarray,
    passband_wavelengths: np.ndarray,
    passband_responses: dict[str, np.ndarray],
    n_samples: int,
    seed: int,
    mode: str = "passband",
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    trial_temperatures = []
    for _ in range(n_samples):
        trial_flux = rng.normal(flux_lambda, flux_lambda_error)
        t_trial, _, ok = fit_temperature_for_star(
            trial_flux,
            flux_lambda_error,
            passband_wavelengths,
            passband_responses,
            mode=mode,
        )
        if ok and np.isfinite(t_trial):
            trial_temperatures.append(t_trial)

    if len(trial_temperatures) < max(10, n_samples // 4):
        return np.nan, np.nan, np.nan
    trials = np.array(trial_temperatures, dtype=float)
    return (
        float(np.std(trials, ddof=1)),
        float(np.percentile(trials, 2.5)),
        float(np.percentile(trials, 97.5)),
    )


def run_fits(
    df: pd.DataFrame,
    args: argparse.Namespace,
    passband_wavelengths: np.ndarray,
    passband_responses: dict[str, np.ndarray],
) -> pd.DataFrame:
    rows = []
    for idx, row in df.iterrows():
        flux_lambda = row_to_flux_lambda(row)
        flux_error = row_to_flux_lambda_error(row, flux_lambda)
        result = row.to_dict()

        for mode in ("passband", "pivot"):
            t_fit, scale_fit, ok = fit_temperature_for_star(
                flux_lambda,
                flux_error,
                passband_wavelengths,
                passband_responses,
                mode=mode,
            )
            suffix = "bb" if mode == "passband" else "pivot"
            result[f"T_fit_{suffix}"] = t_fit
            result[f"{suffix}_scale"] = scale_fit
            result[f"{suffix}_fit_ok"] = ok
            result[f"{suffix}_fit_at_temperature_bound"] = bool(
                ok and (abs(t_fit - TEMP_MIN_K) <= TEMP_BOUND_TOL_K or abs(t_fit - TEMP_MAX_K) <= TEMP_BOUND_TOL_K)
            )

        if result["bb_fit_ok"] and not result["bb_fit_at_temperature_bound"]:
            error, ci_low, ci_high = monte_carlo_temperature_summary(
                flux_lambda,
                flux_error,
                passband_wavelengths,
                passband_responses,
                n_samples=args.mc_samples,
                seed=int(idx),
                mode="passband",
            )
        else:
            error, ci_low, ci_high = np.nan, np.nan, np.nan

        result["T_fit_bb_error"] = error
        result["T_fit_bb_ci95_low"] = ci_low
        result["T_fit_bb_ci95_high"] = ci_high
        rows.append(result)

    return pd.DataFrame(rows)


def evaluate_fit_for_row(
    row: pd.Series,
    passband_wavelengths: np.ndarray,
    passband_responses: dict[str, np.ndarray],
    mode: str = "passband",
) -> dict[str, float]:
    suffix = "bb" if mode == "passband" else "pivot"
    flux_lambda = row_to_flux_lambda(row)
    flux_error = row_to_flux_lambda_error(row, flux_lambda)
    model_points = row[f"{suffix}_scale"] * model_flux_points(
        row[f"T_fit_{suffix}"], mode, passband_wavelengths, passband_responses
    )
    residual = flux_lambda - model_points
    fractional = residual / flux_lambda
    chi2 = np.sum((residual / flux_error) ** 2)
    reduced_chi2 = chi2 / max(len(flux_lambda) - 2, 1)
    output = {
        f"{suffix}_chi2": float(chi2),
        f"{suffix}_reduced_chi2": float(reduced_chi2),
        f"{suffix}_rms_fractional_residual": float(np.sqrt(np.mean(fractional**2))),
    }
    for band, residual_value, fractional_value in zip(BANDS["band"], residual, fractional):
        output[f"{band.lower()}_residual_flux_{suffix}"] = float(residual_value)
        output[f"{band.lower()}_fractional_residual_{suffix}"] = float(fractional_value)
    return output


def add_analysis_columns(
    df_fit: pd.DataFrame,
    args: argparse.Namespace,
    passband_wavelengths: np.ndarray,
    passband_responses: dict[str, np.ndarray],
) -> pd.DataFrame:
    df_good = df_fit[df_fit["bb_fit_ok"]].copy().reset_index(drop=True)
    if df_good.empty:
        raise RuntimeError("No successful black-body fits. Check Gaia data availability and input flux columns.")

    metric_rows = []
    for _, row in df_good.iterrows():
        metrics = {}
        metrics.update(evaluate_fit_for_row(row, passband_wavelengths, passband_responses, mode="passband"))
        if row["pivot_fit_ok"]:
            metrics.update(evaluate_fit_for_row(row, passband_wavelengths, passband_responses, mode="pivot"))
        metric_rows.append(metrics)

    df_good = pd.concat([df_good, pd.DataFrame(metric_rows)], axis=1)
    df_good["bp_rp"] = df_good["bp_rp_observed"]
    df_good["bp_rp_fit"] = df_good["fit_bp_mag"] - df_good["fit_rp_mag"]
    df_good["delta_T"] = df_good["T_fit_bb"] - df_good["teff_gspphot"]
    df_good["delta_T_pivot"] = df_good["T_fit_pivot"] - df_good["teff_gspphot"]
    df_good["abs_delta_T"] = df_good["delta_T"].abs()
    df_good["fractional_delta_T"] = df_good["delta_T"] / df_good["teff_gspphot"]
    df_good["snr_min"] = df_good[
        [
            "phot_bp_mean_flux_over_error",
            "phot_g_mean_flux_over_error",
            "phot_rp_mean_flux_over_error",
        ]
    ].min(axis=1)
    df_good["colour_group"] = pd.cut(
        df_good["bp_rp"],
        bins=[-np.inf, 0.5, 0.9, np.inf],
        labels=["hot/blue", "solar-like", "cool/red"],
    )
    df_good["likely_bad_fit"] = (
        (df_good["bb_reduced_chi2"] > args.bad_chi2)
        | df_good["bb_fit_at_temperature_bound"]
        | (df_good["phot_bp_rp_excess_factor"] > args.bp_rp_excess_max)
        | (df_good["bb_rms_fractional_residual"] > args.bad_residual)
        | (df_good["abs_delta_T"] > args.bad_delta_k)
    )
    reasons = []
    for _, row in df_good.iterrows():
        row_reasons = []
        if row["bb_reduced_chi2"] > args.bad_chi2:
            row_reasons.append("high_chi2")
        if row["bb_fit_at_temperature_bound"]:
            row_reasons.append("temperature_bound")
        if row["phot_bp_rp_excess_factor"] > args.bp_rp_excess_max:
            row_reasons.append("bp_rp_excess")
        if row["bb_rms_fractional_residual"] > args.bad_residual:
            row_reasons.append("high_flux_residual")
        if row["abs_delta_T"] > args.bad_delta_k:
            row_reasons.append("large_temperature_residual")
        reasons.append(";".join(row_reasons))
    df_good["bad_fit_reasons"] = reasons
    return df_good


def comparison_metrics(df: pd.DataFrame, temperature_col: str, label: str) -> dict[str, float | str]:
    delta = df[temperature_col] - df["teff_gspphot"]
    return {
        "mode": label,
        "n": int(delta.notna().sum()),
        "bias_mean_delta_k": float(delta.mean()),
        "mae_k": float(delta.abs().mean()),
        "rmse_k": float(np.sqrt(np.mean(delta**2))),
        "median_abs_error_k": float(delta.abs().median()),
        "pearson_r": float(df[[temperature_col, "teff_gspphot"]].corr(method="pearson").iloc[0, 1]),
        "spearman_r": float(df[[temperature_col, "teff_gspphot"]].corr(method="spearman").iloc[0, 1]),
    }


def build_summary_tables(df_good: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mode_comparison = pd.DataFrame(
        [
            comparison_metrics(df_good, "T_fit_bb", "passband_integrated"),
            comparison_metrics(df_good[df_good["pivot_fit_ok"]], "T_fit_pivot", "pivot_wavelength"),
        ]
    )
    summary_stats = pd.Series(
        {
            "N stars": len(df_good),
            "Mean black-body T [K]": df_good["T_fit_bb"].mean(),
            "Median black-body T [K]": df_good["T_fit_bb"].median(),
            "Mean Gaia T [K]": df_good["teff_gspphot"].mean(),
            "Median Gaia T [K]": df_good["teff_gspphot"].median(),
            "Mean delta_T [K]": df_good["delta_T"].mean(),
            "MAE delta_T [K]": df_good["abs_delta_T"].mean(),
            "RMSE delta_T [K]": np.sqrt(np.mean(df_good["delta_T"] ** 2)),
            "Median |delta_T| [K]": df_good["abs_delta_T"].median(),
            "Pearson r": df_good[["T_fit_bb", "teff_gspphot"]].corr(method="pearson").iloc[0, 1],
            "Spearman r": df_good[["T_fit_bb", "teff_gspphot"]].corr(method="spearman").iloc[0, 1],
            "Median MC T uncertainty [K]": df_good["T_fit_bb_error"].median(),
            "Median reduced chi2": df_good["bb_reduced_chi2"].median(),
            "Median fractional fit residual": df_good["bb_rms_fractional_residual"].median(),
            "Likely bad fits": df_good["likely_bad_fit"].sum(),
            "Fits at temperature boundary": df_good["bb_fit_at_temperature_bound"].sum(),
            "Extinction-corrected stars": df_good["extinction_correction_used"].sum(),
        }
    )
    group_summary = (
        df_good.groupby("colour_group", observed=False)
        .agg(
            n=("source_id", "count"),
            mean_bp_rp=("bp_rp", "mean"),
            mean_delta_k=("delta_T", "mean"),
            mae_k=("abs_delta_T", "mean"),
            median_abs_error_k=("abs_delta_T", "median"),
            median_reduced_chi2=("bb_reduced_chi2", "median"),
            likely_bad_fits=("likely_bad_fit", "sum"),
        )
        .reset_index()
    )
    correlation_inputs = [
        "bp_rp",
        "phot_g_mean_mag",
        "phot_bp_rp_excess_factor",
        "snr_min",
        "T_fit_bb_error",
        "bb_reduced_chi2",
        "bb_rms_fractional_residual",
        "bp_fractional_residual_bb",
        "g_fractional_residual_bb",
        "rp_fractional_residual_bb",
    ]
    corr_table = (
        df_good[correlation_inputs + ["abs_delta_T"]]
        .corr(numeric_only=True)[["abs_delta_T"]]
        .drop(index="abs_delta_T")
        .rename(columns={"abs_delta_T": "correlation_with_abs_delta_T"})
        .sort_values("correlation_with_abs_delta_T", key=lambda s: s.abs(), ascending=False)
    )
    return summary_stats, mode_comparison, group_summary, corr_table


def source_label(row: pd.Series) -> str:
    name = str(row.get("simbad_name", "") or "").strip()
    if name:
        return name
    return f"source {int(row['source_id'])}"


def make_plots(
    df_good: pd.DataFrame,
    passband_wavelengths: np.ndarray,
    passband_responses: dict[str, np.ndarray],
) -> list[str]:
    saved = []
    example_row = df_good.iloc[0]
    flux_example = row_to_flux_lambda(example_row)
    flux_error_example = row_to_flux_lambda_error(example_row, flux_example)
    lam_plot = np.linspace(350e-9, 1000e-9, 500)
    bb_example = planck_lambda(lam_plot, example_row["T_fit_bb"], example_row["bb_scale"])
    model_band_example = example_row["bb_scale"] * model_flux_points(
        example_row["T_fit_bb"], "passband", passband_wavelengths, passband_responses
    )

    plt.figure(figsize=(7, 5))
    plt.plot(lam_plot * 1e9, bb_example, label=f"Black-body fit ({example_row['T_fit_bb']:.0f} K)")
    plt.errorbar(BAND_WAVELENGTHS * 1e9, flux_example, yerr=flux_error_example, fmt="o", label="Gaia flux density")
    plt.scatter(BAND_WAVELENGTHS * 1e9, model_band_example, marker="x", s=70, label="Integrated model")
    plt.xlabel("Wavelength [nm]")
    plt.ylabel("Flux density F_lambda [W m^-3]")
    plt.title(f"Example star: {source_label(example_row)}")
    plt.legend()
    plt.grid(alpha=0.3)
    saved.append(save_plot("01_example_star_blackbody_fit.png").name)

    comparison_max = 1.05 * max(df_good["teff_gspphot"].max(), df_good["T_fit_bb"].max(), 15000)
    plt.figure(figsize=(6, 6))
    plt.errorbar(
        df_good["teff_gspphot"],
        df_good["T_fit_bb"],
        yerr=df_good["T_fit_bb_error"],
        fmt="o",
        alpha=0.75,
    )
    plt.plot([2500, comparison_max], [2500, comparison_max], linestyle="--")
    plt.xlabel("Gaia DR3 teff_gspphot [K]")
    plt.ylabel("Passband black-body fit T [K]")
    plt.title("Black-body temperature vs Gaia DR3")
    plt.xlim(2500, comparison_max)
    plt.ylim(2500, comparison_max)
    plt.gca().set_aspect("equal", "box")
    plt.grid(alpha=0.3)
    saved.append(save_plot("02_gaia_vs_blackbody_temperature.png").name)

    plt.figure(figsize=(7, 4))
    plt.hist(df_good["delta_T"], bins=15)
    plt.xlabel("T_fit_bb - teff_gspphot [K]")
    plt.ylabel("Number of stars")
    plt.title("Temperature residuals")
    plt.grid(alpha=0.3)
    saved.append(save_plot("03_temperature_residual_histogram.png").name)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    sc = axes[0, 0].scatter(
        df_good["bp_rp"],
        df_good["phot_g_mean_mag"],
        c=df_good["T_fit_bb"],
        cmap="plasma",
        s=55,
        edgecolor="k",
        linewidth=0.25,
    )
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlabel("Gaia BP - RP [mag]")
    axes[0, 0].set_ylabel("Gaia G [mag]")
    axes[0, 0].set_title("Colour-apparent-magnitude sample view")
    fig.colorbar(sc, ax=axes[0, 0], label="Black-body T [K]")

    sc = axes[0, 1].scatter(
        df_good["teff_gspphot"],
        df_good["T_fit_bb"],
        c=df_good["bp_rp"],
        cmap="viridis",
        s=55,
        edgecolor="k",
        linewidth=0.25,
    )
    axes[0, 1].plot([2500, comparison_max], [2500, comparison_max], "--", color="0.35")
    axes[0, 1].set_xlabel("Gaia DR3 teff_gspphot [K]")
    axes[0, 1].set_ylabel("Black-body fit T [K]")
    axes[0, 1].set_title("Temperature comparison by colour")
    fig.colorbar(sc, ax=axes[0, 1], label="BP - RP [mag]")

    axes[1, 0].axhline(0, color="0.35", linestyle="--")
    axes[1, 0].scatter(df_good["bp_rp"], df_good["delta_T"], s=55, alpha=0.8)
    axes[1, 0].set_xlabel("Gaia BP - RP [mag]")
    axes[1, 0].set_ylabel("T_fit_bb - teff_gspphot [K]")
    axes[1, 0].set_title("Residuals vs colour")

    axes[1, 1].axhline(0, color="0.35", linestyle="--")
    axes[1, 1].scatter(df_good["phot_g_mean_mag"], df_good["delta_T"], s=55, alpha=0.8)
    axes[1, 1].set_xlabel("Gaia G [mag]")
    axes[1, 1].set_ylabel("T_fit_bb - teff_gspphot [K]")
    axes[1, 1].set_title("Residuals vs apparent brightness")
    for ax in axes.ravel():
        ax.grid(alpha=0.25)
    plt.tight_layout()
    saved.append(save_plot("04_research_diagnostic_grid.png").name)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].hist(df_good["T_fit_bb"], bins=14, alpha=0.65, label="Black-body fit")
    axes[0, 0].hist(df_good["teff_gspphot"], bins=14, alpha=0.55, label="Gaia DR3")
    axes[0, 0].set_xlabel("Temperature [K]")
    axes[0, 0].set_ylabel("Number of stars")
    axes[0, 0].set_title("Temperature distributions")
    axes[0, 0].legend()

    axes[0, 1].hist(df_good["T_fit_bb_error"], bins=14, color="tab:green", alpha=0.75)
    axes[0, 1].set_xlabel("Monte Carlo T uncertainty [K]")
    axes[0, 1].set_ylabel("Number of stars")
    axes[0, 1].set_title("Estimated uncertainty")

    axes[1, 0].hist(df_good["bb_reduced_chi2"], bins=14, color="tab:purple", alpha=0.75)
    axes[1, 0].set_xlabel("Reduced chi-square")
    axes[1, 0].set_ylabel("Number of stars")
    axes[1, 0].set_title("Goodness of fit")

    axes[1, 1].scatter(df_good["phot_bp_rp_excess_factor"], df_good["abs_delta_T"], s=55, alpha=0.8)
    axes[1, 1].set_xlabel("Gaia BP/RP excess factor")
    axes[1, 1].set_ylabel("|T_fit_bb - teff_gspphot| [K]")
    axes[1, 1].set_title("Residual size vs photometric excess")
    for ax in axes.ravel():
        ax.grid(alpha=0.25)
    plt.tight_layout()
    saved.append(save_plot("05_fit_quality_diagnostics.png").name)

    best_examples = df_good.nsmallest(3, "abs_delta_T")
    worst_examples = df_good.nlargest(3, "abs_delta_T")
    example_grid = pd.concat([best_examples, worst_examples], ignore_index=True)
    labels = ["best"] * len(best_examples) + ["largest residual"] * len(worst_examples)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=False)

    for ax, (_, row), label in zip(axes.ravel(), example_grid.iterrows(), labels):
        flux_lambda = row_to_flux_lambda(row)
        flux_error = row_to_flux_lambda_error(row, flux_lambda)
        model_band = row["bb_scale"] * model_flux_points(row["T_fit_bb"], "passband", passband_wavelengths, passband_responses)
        model_curve = planck_lambda(lam_plot, row["T_fit_bb"], row["bb_scale"])
        norm = np.nanmax(flux_lambda)
        ax.plot(lam_plot * 1e9, model_curve / norm, color="tab:red", lw=2)
        ax.errorbar(BAND_WAVELENGTHS * 1e9, flux_lambda / norm, yerr=flux_error / norm, fmt="o", color="tab:blue")
        ax.scatter(BAND_WAVELENGTHS * 1e9, model_band / norm, marker="x", color="tab:red", zorder=5)
        ax.set_title(
            f"{label}: {source_label(row)}\n"
            f"delta_T={row['delta_T']:.0f} K, BP-RP={row['bp_rp']:.2f}",
            fontsize=9,
        )
        ax.set_xlabel("Wavelength [nm]")
        ax.set_ylabel("Normalised F_lambda")
        ax.grid(alpha=0.25)
    plt.suptitle("Best and largest-residual black-body fits", y=1.02)
    plt.tight_layout()
    saved.append(save_plot("06_best_and_worst_fit_examples.png").name)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].axhline(0, color="0.35", linestyle="--")
    axes[0].scatter(df_good["T_fit_bb"], df_good["delta_T"], c=df_good["bp_rp"], cmap="viridis", s=55)
    axes[0].set_xlabel("Fitted black-body T [K]")
    axes[0].set_ylabel("T_fit_bb - teff_gspphot [K]")
    axes[0].set_title("Residual vs fitted temperature")

    axes[1].axhline(0, color="0.35", linestyle="--")
    axes[1].scatter(df_good["teff_gspphot"], df_good["delta_T"], c=df_good["bp_rp"], cmap="viridis", s=55)
    axes[1].set_xlabel("Gaia DR3 teff_gspphot [K]")
    axes[1].set_ylabel("T_fit_bb - teff_gspphot [K]")
    axes[1].set_title("Residual vs Gaia temperature")

    axes[2].errorbar(df_good["teff_gspphot"], df_good["T_fit_bb"], yerr=df_good["T_fit_bb_error"], fmt="o", alpha=0.75)
    axes[2].plot([2500, comparison_max], [2500, comparison_max], "--", color="0.35")
    axes[2].set_xlabel("Gaia DR3 teff_gspphot [K]")
    axes[2].set_ylabel("Black-body T with MC error [K]")
    axes[2].set_title("Error-bar comparison")
    for ax in axes:
        ax.grid(alpha=0.25)
    plt.tight_layout()
    saved.append(save_plot("07_publication_residual_panels.png").name)
    return saved


def save_outputs(
    df_good: pd.DataFrame,
    summary_stats: pd.Series,
    mode_comparison: pd.DataFrame,
    group_summary: pd.DataFrame,
    corr_table: pd.DataFrame,
) -> pd.DataFrame:
    summary_stats.to_frame("value").to_csv(PLOTS_DIR / "summary_statistics.csv")
    mode_comparison.to_csv(PLOTS_DIR / "fitting_mode_comparison.csv", index=False)
    group_summary.to_csv(PLOTS_DIR / "colour_group_summary.csv", index=False)
    corr_table.to_csv(PLOTS_DIR / "residual_correlation_table.csv")
    df_good.to_csv(PLOTS_DIR / "stellar_temperature_fit_results.csv", index=False)

    report_cols = [
        "source_id",
        "simbad_name",
        "colour_group",
        "phot_g_mean_mag",
        "bp_rp",
        "T_fit_bb",
        "T_fit_bb_error",
        "T_fit_bb_ci95_low",
        "T_fit_bb_ci95_high",
        "T_fit_pivot",
        "teff_gspphot",
        "delta_T",
        "bb_reduced_chi2",
        "bb_rms_fractional_residual",
        "bp_fractional_residual_bb",
        "g_fractional_residual_bb",
        "rp_fractional_residual_bb",
        "likely_bad_fit",
        "bad_fit_reasons",
        "extinction_correction_used",
    ]
    existing_cols = [col for col in report_cols if col in df_good.columns]
    report_table = df_good[existing_cols].copy()
    report_table.to_csv(PLOTS_DIR / "final_report_table.csv", index=False)
    print(f"Saved analysis tables in {PLOTS_DIR}")
    return report_table


def write_provenance(
    args: argparse.Namespace,
    adql_query: object,
    cache_file: Path | None,
    df_raw: pd.DataFrame,
    df_clean: pd.DataFrame,
) -> Path:
    provenance = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gaia_table": GAIA_TABLE,
        "source_mode": args.source,
        "adql_query": adql_query,
        "cache_file": str(cache_file) if cache_file else None,
        "raw_rows": int(len(df_raw)),
        "clean_rows": int(len(df_clean)),
        "sample_filters": {
            "sample_size": args.sample_size,
            "gaia_query_top": args.gaia_query_top,
            "g_mag_range": [args.g_min, args.g_max],
            "apply_colour_range": not args.no_color_cut,
            "bp_rp_range": [args.bp_rp_min, args.bp_rp_max],
            "snr_minimum": 50,
            "phot_proc_mode": 0,
            "duplicated_source": False,
            "apply_extinction": not args.no_extinction,
        },
        "passband_source": {
            "file": str(PASSBAND_FILE),
            "url": PASSBAND_URL,
            "description": "Gaia EDR3/DR3 BP/G/RP passband response curves.",
        },
        "extinction_correction": {
            "method": "Band-specific coefficients scaled to Gaia ag_gspphot.",
            "coefficients": EXTINCTION_COEFFICIENTS,
        },
        "monte_carlo_samples": args.mc_samples,
    }
    output_path = REPORTS_DIR / "data_provenance.json"
    output_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Saved provenance: {output_path}")
    return output_path


def write_markdown_report(
    summary_stats: pd.Series,
    mode_comparison: pd.DataFrame,
    group_summary: pd.DataFrame,
    saved_plots: list[str],
) -> Path:
    plot_notes = {
        "01_example_star_blackbody_fit.png": "Shows one star's Gaia BP/G/RP flux points against the fitted Planck curve.",
        "02_gaia_vs_blackbody_temperature.png": "Compares fitted temperatures against Gaia DR3 GSP-Phot temperatures; points near the 1:1 line agree best.",
        "03_temperature_residual_histogram.png": "Shows the distribution of temperature errors relative to Gaia.",
        "04_research_diagnostic_grid.png": "Summarises colour, brightness, and residual trends across the sample.",
        "05_fit_quality_diagnostics.png": "Checks uncertainty, reduced chi-square, and possible photometric contamination.",
        "06_best_and_worst_fit_examples.png": "Contrasts the best examples with the largest residual examples.",
        "07_publication_residual_panels.png": "Publication-style residual and error-bar panels for final discussion.",
    }
    lines = [
        "# Stellar Temperature Estimation Report",
        "",
        "## Aim",
        "Estimate stellar effective temperatures from Gaia BP/G/RP photometry using scaled black-body fits, then compare those temperatures with Gaia DR3 `teff_gspphot`.",
        "",
        "## Method",
        "The primary model integrates a Planck spectrum through Gaia passband response curves. A secondary pivot-wavelength model is also fitted to show how much the result changes when each broad passband is represented by a single wavelength.",
        "",
        "## Key Metrics",
        summary_stats.to_frame("value").to_markdown(),
        "",
        "## Fitting Mode Comparison",
        mode_comparison.to_markdown(index=False),
        "",
        "## Colour Group Summary",
        group_summary.to_markdown(index=False),
        "",
        "## Plot Interpretation",
    ]
    for plot in saved_plots:
        lines.append(f"- `{plot}`: {plot_notes.get(plot, 'Generated diagnostic plot.')}")
    lines.extend(
        [
            "",
            "## Limitations",
            "Real stellar spectra are not perfect black bodies. Absorption lines, metallicity, surface gravity, binaries, extinction uncertainties, and Gaia's broad BP/G/RP passbands all introduce structure that a simple Planck curve cannot model exactly.",
            "",
            "## Outputs",
            "Detailed CSV tables and figures are saved in `plots/`; provenance is saved in `reports/data_provenance.json`.",
            "",
        ]
    )
    output_path = REPORTS_DIR / "report.md"
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved report: {output_path}")
    return output_path


def main() -> None:
    args = parse_args()
    ensure_directories()
    passband_wavelengths, passband_responses = load_gaia_passbands()

    df_raw, adql_query, cache_file = fetch_input_data(args)
    df_clean = apply_quality_cuts(df_raw, args)
    df_clean = add_extinction_corrected_magnitudes(df_clean, args)
    df_clean = resolve_simbad_names_for_gaia_sample(df_clean, args)

    print(df_clean.head())
    print(f"\nData source: {args.source}")
    print(f"Clean stars selected for fitting: {len(df_clean)}")
    print(f"Colour cut applied: {not args.no_color_cut} {(args.bp_rp_min, args.bp_rp_max)}")
    print(f"Extinction correction applied to {df_clean['extinction_correction_used'].sum()} / {len(df_clean)} stars")

    df_fit = run_fits(df_clean, args, passband_wavelengths, passband_responses)
    df_good = add_analysis_columns(df_fit, args, passband_wavelengths, passband_responses)
    print(f"Converged passband fits: {len(df_good)} / {len(df_fit)}")
    print(f"Likely bad fits flagged: {df_good['likely_bad_fit'].sum()} / {len(df_good)}")

    summary_stats, mode_comparison, group_summary, corr_table = build_summary_tables(df_good)
    print(summary_stats)
    saved_plots = make_plots(df_good, passband_wavelengths, passband_responses)
    save_outputs(df_good, summary_stats, mode_comparison, group_summary, corr_table)
    write_provenance(args, adql_query, cache_file, df_raw, df_clean)
    write_markdown_report(summary_stats, mode_comparison, group_summary, saved_plots)


if __name__ == "__main__":
    main()
