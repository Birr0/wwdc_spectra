"""Original SDSS preprocessing shared by loading and sample preparation."""

import torch


def prepare_spectrum(flux, ivar, wavelengths, mask, z, wave_obs, skyline_mask):
    """Apply the original catalogue-loader preprocessing without sample cuts.

    Parameters
    ----------
    flux, ivar, wavelengths, mask : array-like
        Input flux, inverse variance, observed vacuum wavelengths and bad-pixel
        mask. Preserve the catalogue arrays, including finite repeated flux in
        trailing padding. Masked pixels have zero weight, not zero flux.
    z : float
        Observed redshift used to locate the normalisation window.
    wave_obs, skyline_mask : torch.Tensor
        Fixed observed-wavelength grid and its bad-skyline mask. Input placement
        uses the first wavelength and log10 spacing 0.0001, as in the original
        loader. Arrays must fit the destination slice after any leading trim;
        incompatible lengths raise an error rather than being silently clipped.

    Returns
    -------
    spec, w : torch.Tensor
        Normalised float32 flux and inverse variance. Only nonfinite output
        flux is zeroed; weights are zeroed where either output is nonfinite.
    norm : torch.Tensor or int
        Median flux among positive-weight pixels at rest-frame 5300--5850 A.
        Zero when unavailable or nonfinite, preserving the original handling.
    wave_rest : torch.Tensor
        Destination wavelengths divided by one plus the input redshift.
    z : float
        Input redshift, unchanged.

    Notes
    -----
    This preserves the original numerical operation order, including handling
    of zero/nonfinite normalisation. There is no tiny-ivar cutoff or padding
    removal. Positive-normalisation and masked-fraction cuts belong to callers.
    """
    loglam = torch.log10(torch.tensor(wavelengths))
    flux = torch.tensor(flux, dtype=torch.float32)

    ivar = torch.tensor(ivar, dtype=torch.float32)
    ivar[mask] = 0

    # loglam is subset of _wave_obs, need to insert into extended tensor
    L = len(wave_obs)
    start = int(torch.round((loglam[0] - torch.log10(wave_obs[0]).item()) / 0.0001))
    if start < 0:
        flux = flux[-start:]
        ivar = ivar[-start:]
        end = min(start + len(loglam), L)
        start = 0
    else:
        end = min(start + len(loglam), L)
    spec = torch.zeros(L)
    w = torch.zeros(L)

    spec[start:end] = flux
    w[start:end] = ivar

    # remove regions around skylines
    w[skyline_mask] = 0

    # normalize spectrum:
    # for redshift invariant encoder: select norm window in restframe
    wave_rest = wave_obs / (1 + z)
    # flatish region that is well observed out to z ~ 0.5
    sel = (w > 0) & (wave_rest > 5300) & (wave_rest < 5850)
    if sel.count_nonzero() == 0:
        norm = torch.tensor(0)
    else:
        norm = torch.median(spec[sel])
    # Preserve original handling of a nonfinite normalisation.
    if not torch.isfinite(norm):
        norm = 0
    else:
        spec /= norm
    w *= norm**2

    # This is required to remove NaNs from the spectrum, if present.
    # Otherwise, the loss is contaminated.
    finite_spec = torch.isfinite(spec)
    finite_w = torch.isfinite(w)
    good = finite_spec & finite_w
    # zero spectrum where non-finite; zero weights where either is bad
    spec = torch.where(finite_spec, spec, torch.zeros_like(spec))
    w = torch.where(good, w, torch.zeros_like(w))

    return spec, w, norm, wave_rest, z
