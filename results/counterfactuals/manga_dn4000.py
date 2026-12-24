"""Measure Dn4000 using MaNGA DAP.

Inputs are rest-frame vacuum wavelengths and F_lambda spectra. The result is
red-band / blue-band mean F_nu. No emission subtraction or aperture correction
is performed here.
"""

import numpy as np
import astropy.units as u
from mangadap.proc.spectralindices import BandheadIndices
from mangadap.par.bandheadindexdb import BandheadIndexDB

# The catalogue loader converts its air-wavelength bands to vacuum once.
BANDHEAD_DB = BandheadIndexDB.from_key("BHBASIC")
# get the bands
# https://sdss-mangadap.readthedocs.io/en/latest/spectralindices.html#changing-the-bandhead-index-parameters
DN4000_ROW = np.flatnonzero(BANDHEAD_DB["name"] == "Dn4000")  # select Dn4000
assert len(DN4000_ROW) == 1
assert BANDHEAD_DB["integrand"][DN4000_ROW[0]] == "fnu"


def dn4000(spectra, wave, *, log=False, err=None, return_coverage=False):
    """Measure Dn4000, optionally propagating independent pixel errors.

    Parameters
    ----------
    spectra : array-like
        F_lambda spectra, optionally masked, with wavelength on the last axis.
    wave : array-like
        Increasing rest-frame vacuum wavelengths in Angstrom.
    log : bool, optional
        Whether wavelength sampling is logarithmic; not a logarithm of Dn4000.
    err : array-like, optional
        One-sigma pixel errors in the same F_lambda units and shape as spectra.
        Must be finite, nonnegative and unmasked wherever flux is unmasked.
        Only used for observed spectra.
    return_coverage : bool, optional
        Append a dictionary of MaNGA DAP blue_incomplete and red_incomplete
        flags to the returned values. These flag missing or masked band coverage.

    Returns
    -------
    numpy.ndarray or tuple of numpy.ndarray
        Without err, return the index array as before. With err, return
        (index, index_error), using MaNGA DAP's independent-pixel propagation.
        With return_coverage=True, return (index, coverage) without errors or
        (index, index_error, coverage) with errors. Coverage flags have the same
        shape as index. Invalid bands return NaN; callers reject incomplete bands.
        Error propagation does not reweight flux means or include covariance,
        model uncertainty, aperture calibration or redshift uncertainty.
    """
    wave = np.asarray(wave, dtype=float)
    flux = np.ma.masked_invalid(
        np.ma.asarray(spectra, dtype=float)
    )  # keep the masked pixels
    # basic input sanity checks
    if wave.ndim != 1 or flux.shape[-1] != len(wave):
        msg = "Last spectrum dimension must match wavelength vector"
        raise ValueError(msg)
    if not np.isfinite(wave).all() or not (np.diff(wave) > 0).all():
        msg = "Wavelengths must be finite and increasing"
        raise ValueError(msg)
    # Normalised spectra retain the F_lambda shape; the common flux scale
    # cancels in the index but we convert to ensure correct inputs into BandheadIndices.
    flambda_unit = u.erg / (u.s * u.cm**2 * u.AA)
    fnu_unit = u.erg / (u.s * u.cm**2 * u.Hz)
    fnu_values = (flux.data * flambda_unit).to_value(
        fnu_unit, equivalencies=u.spectral_density(wave * u.AA)
    )
    fnu = np.ma.array(
        fnu_values, mask=np.ma.getmaskarray(flux), copy=False
    )  # add masks here again
    error_rows = None
    if err is not None:
        errors = np.ma.asarray(err, dtype=float)
        if errors.shape != flux.shape:
            raise ValueError("Flux errors must have the same shape as spectra")
        valid_flux = ~np.ma.getmaskarray(flux)
        invalid_error = (
            np.ma.getmaskarray(errors) | ~np.isfinite(errors.data) | (errors.data < 0)
        )
        if (valid_flux & invalid_error).any():
            raise ValueError("Unmasked flux requires finite nonnegative errors")
        error_values = (errors.data * flambda_unit).to_value(
            fnu_unit, equivalencies=u.spectral_density(wave * u.AA)
        )
        error_rows = np.ma.array(error_values, mask=np.ma.getmaskarray(flux)).reshape(
            -1, len(wave)
        )
    coverage = {
        name: np.zeros(flux.shape[:-1], dtype=bool)
        for name in ("blue_incomplete", "red_incomplete")
    }
    index_error = np.full(flux.shape[:-1], np.nan)
    result = np.full(flux.shape[:-1], np.nan)  # create the storage array for Dn4000
    for i, spectrum in enumerate(fnu.reshape(-1, len(wave))):
        measured = BandheadIndices(
            wave,
            spectrum,
            BANDHEAD_DB["blueside"][DN4000_ROW],
            BANDHEAD_DB["redside"][DN4000_ROW],
            err=None if error_rows is None else error_rows[i],
            log=log,
            order=BANDHEAD_DB["order"][DN4000_ROW],
        )
        for name, flags in coverage.items():
            flags.flat[i] = getattr(measured, name)[0]
        if measured.blue_empty[0] or measured.red_empty[0] or measured.divbyzero[0]:
            continue  # skip spectrum if bands are empty or div by zero error.
        if measured.blue_continuum[0] <= 0 or measured.red_continuum[0] <= 0:
            continue  # reject non-positive band fluxes
        result.flat[i] = measured.index[0]  # save the measurement to the storage array
        if error_rows is not None:
            index_error.flat[i] = measured.index_err[
                0
            ]  # set index error from measured if err has been specified in the case of observed spectra
    if return_coverage:
        return (result, coverage) if err is None else (result, index_error, coverage)
    return result if err is None else (result, index_error)
