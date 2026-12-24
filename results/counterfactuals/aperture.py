"""CALIFA aperture correction.
https://www.basta.inaf.it/califa-sdss-aperture-corrections/#apcorr-data
"""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits

H0 = 70
Om0 = 0.3
COSMOLOGY = FlatLambdaCDM(H0=H0, Om0=Om0)

# Source recorded with the original download; hash pins the table we reviewed.
CALIBRATION_PROJECT = "https://www.basta.inaf.it/califa-sdss-aperture-corrections/"
CALIBRATION_SHARE = "https://owncloud.ia2.inaf.it/index.php/s/NR6Lb2ICnUwUJQx"

CALIBRATION_FILENAME = "fiber_corr_SDSSfibz_D4000n_SB235_FW16.fits"
CALIBRATION_URL = (
    CALIBRATION_SHARE
    + "/download?"
    + urlencode({"path": "/", "files": CALIBRATION_FILENAME})
)
CALIBRATION_SHA256 = "f4631e8916434ffbdfeea0a833fe56b48283ebe530922f10636802dd6f72a422"


def download_calibration(path):
    """Download the CALIFA Dn4000 calibration or verify an existing copy.

    Parameters
    ----------
    path : str or pathlib.Path
        Local destination for the calibration FITS file.

    Returns
    -------
    pathlib.Path
        Path to the downloaded or existing file.

    Raises
    ------
    ValueError
        If the downloaded or existing file does not match
        ``CALIBRATION_SHA256``. No file is written in this case.
    urllib.error.URLError
        If the download fails, including HTTP errors.
    OSError
        If a local file cannot be read or written, or a network operation
        times out.
    """
    path = Path(path)
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(CALIBRATION_URL, timeout=60) as response:
            data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != CALIBRATION_SHA256:
        raise ValueError(f"Calibration SHA256 mismatch: {digest}; no file written")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(data)
    return path


def load_calibration(path):
    # see https://www.basta.inaf.it/califa-sdss-aperture-corrections/#apcorr-data
    # for schema
    with fits.open(path) as hdus:
        properties = hdus[5].data  # galaxy parameters
        return {
            "redshift": hdus[0].data.astype(float),
            "first": hdus[2].data.astype(float),  # first-order correction
            "second": hdus[3].data.astype(float),  # second-order correction
            "fibre": hdus[4].data.astype(float),
            "colour": np.asarray(properties["color_gr"], float),
            "magnitude": np.asarray(properties["MAGABS_r"], float),
            "log_radius": np.log10(np.asarray(properties["PETROTH50_kpc"], float)),
        }


def select_neighbours(
    galaxies, observed_redshift, reference_dn4000, calibration, *, offsets=(0.0,)
):
    """Select separate d1 and d2 neighbours once at the observed redshift.

    Parameters
    ----------
    galaxies : pandas.DataFrame
        Aligned colour, magnitude, log_radius and their sigma_* uncertainties,
        plus sigma_dn4000 for the reference measurement. Errors must be positive.
    observed_redshift : array-like or float
        Observed redshifts; the nearest calibration grid point is used.
    reference_dn4000 : array-like
        Fixed reference measurements at observed redshift. The main pipeline
        uses the unperturbed reconstruction, never a counterfactual value.
    calibration : dict
        Arrays returned by load_calibration().
    offsets : array-like, optional
        All redshift displacements where corrections will be evaluated.
        Observed redshift is always included. Each candidate must have its
        respective correction term finite at every required grid point.
        Matching distances still use only observed-redshift properties.

    Returns
    -------
    numpy.ndarray, shape (n_galaxies, 2)
        Calibration row indices for d1 and d2, respectively. These may differ.
        Reuse both indices for every target redshift and noise draw.
    """
    n = len(galaxies)
    z = np.broadcast_to(np.asarray(observed_redshift, float), (n,))
    x = np.broadcast_to(np.asarray(reference_dn4000, float), (n,))
    columns = ["colour", "magnitude", "log_radius"]
    errors = ["sigma_colour", "sigma_magnitude", "sigma_log_radius", "sigma_dn4000"]
    if not (
        np.isfinite(z).all()
        and np.isfinite(x).all()
        and np.isfinite(galaxies[columns + errors].to_numpy()).all()
        and (galaxies[errors].to_numpy() > 0).all()
    ):
        raise ValueError("Matching inputs must be finite and uncertainties positive")
    grid = np.abs(z[:, None] - calibration["redshift"][None]).argmin(axis=1)
    offsets = np.asarray(offsets, dtype=float)
    if offsets.ndim != 1 or not np.isfinite(offsets).all():
        raise ValueError("Offsets must be a finite one-dimensional array")
    required_z = z[:, None] + np.unique(np.r_[0.0, offsets])[None, :]
    required_grid = np.abs(
        required_z[:, :, None] - calibration["redshift"][None, None, :]
    ).argmin(axis=2)
    # Group by the entire evaluation grid, not just the observed grid point.
    patterns, groups = np.unique(
        np.column_stack([grid, required_grid]), axis=0, return_inverse=True
    )
    neighbours = np.empty((n, 2), dtype=int)
    for group, pattern in enumerate(patterns):
        k = pattern[0]
        required = np.unique(pattern[1:])
        rows = np.flatnonzero(groups == group)
        g = galaxies.iloc[rows]
        valid1 = (
            np.isfinite(calibration["first"][:, required]).all(axis=1)
            & np.isfinite(calibration["fibre"][:, k])
            & np.isfinite(calibration["colour"])
        )
        valid2 = (
            np.isfinite(calibration["second"][:, required]).all(axis=1)
            & np.isfinite(calibration["magnitude"])
            & np.isfinite(calibration["log_radius"])
        )
        if not valid1.any() or not valid2.any():
            raise ValueError(
                f"No calibration candidates with full correction coverage for "
                f"galaxy rows {rows.tolist()}, grid indices {required.tolist()}: "
                f"d1 candidates={valid1.sum()}, d2 candidates={valid2.sum()}"
            )
        distance1 = (
            (g.colour.to_numpy()[:, None] - calibration["colour"][None, valid1])
            / g.sigma_colour.to_numpy()[:, None]
        ) ** 2
        distance1 += (
            (x[rows, None] - calibration["fibre"][None, valid1, k])
            / g.sigma_dn4000.to_numpy()[:, None]
        ) ** 2
        distance2 = (
            (g.magnitude.to_numpy()[:, None] - calibration["magnitude"][None, valid2])
            / g.sigma_magnitude.to_numpy()[:, None]
        ) ** 2
        distance2 += (
            (g.log_radius.to_numpy()[:, None] - calibration["log_radius"][None, valid2])
            / g.sigma_log_radius.to_numpy()[:, None]
        ) ** 2
        neighbours[rows, 0] = np.flatnonzero(valid1)[distance1.argmin(axis=1)]
        neighbours[rows, 1] = np.flatnonzero(valid2)[distance2.argmin(axis=1)]
    return neighbours


def correct_dn4000(galaxies, redshift, measured_dn4000, calibration, *, neighbours):
    """Apply d1 and d2 from previously selected, fixed calibration galaxies.

    Parameters
    ----------
    galaxies : pandas.DataFrame
        Rows aligned with the measurements and neighbour indices.
    redshift : array-like or float
        Observed or assigned redshift; use the nearest calibration grid point.
    measured_dn4000 : array-like
        Measurements to correct. These never enter neighbour selection.
    calibration : dict
        The same calibration used for select_neighbours().
    neighbours : integer array, shape (n_galaxies, 2)
        Fixed d1 and d2 row indices returned by select_neighbours().

    Returns
    -------
    numpy.ndarray
        measured_dn4000 + d1(redshift) + d2(redshift).

    Raises
    ------
    ValueError
        If indices are invalid or a selected correction is unavailable.
        Missing corrections never trigger reselection of a different galaxy.
    """
    n = len(galaxies)
    z = np.broadcast_to(np.asarray(redshift, float), (n,))
    x = np.broadcast_to(np.asarray(measured_dn4000, float), (n,))
    neighbours = np.asarray(neighbours)
    if (
        neighbours.shape != (n, 2)
        or neighbours.dtype.kind not in "iu"
        or (neighbours < 0).any()
        or (neighbours >= len(calibration["first"])).any()
    ):
        raise ValueError("Expected valid integer d1/d2 calibration row indices")
    if not np.isfinite(z).all():
        raise ValueError("Redshifts must be finite")
    grid = np.abs(z[:, None] - calibration["redshift"][None]).argmin(axis=1)
    first = calibration["first"][neighbours[:, 0], grid]
    second = calibration["second"][neighbours[:, 1], grid]
    if not (np.isfinite(first).all() and np.isfinite(second).all()):
        raise ValueError("Fixed neighbour correction missing at requested redshift")
    return x + first + second


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download if missing; verify an existing file",
    )
    parser.add_argument(
        "--path",
        type=Path,
        help="Destination/input FITS; default: calibration_fits in adjacent config.json",
    )
    args = parser.parse_args()
    if not args.download:
        parser.print_help()
        parser.exit()
    path = args.path
    if path is None:
        config = json.loads(Path(__file__).with_name("config.json").read_text())
        path = Path(config["calibration_fits"])
    download_calibration(path)
    print(f"Calibration file verified: {path}")
