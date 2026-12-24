"""Paired linear/MLP galaxy physical-property probes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

TARGETS = (
    "h_alpha_flux",
    "nii_6584_flux",
    "oiii_5007_flux",
    "h_beta_flux",
    "z",
    "velDisp",
    "lgm_tot_p50",
    "sfr_tot_p50",
)
ARMS = ("orig", "uncond", "cond", "orig+z", "cond+z")
FLUX_ARMS = tuple(arm + "+flux" for arm in ARMS)
SUPPORTED_ARMS = ARMS + FLUX_ARMS
MLP_SEEDS = (42, 43, 44)


def target_rows(frame: pd.DataFrame, target: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Select valid rows and prepare the physical-property target for regression.

    Parameters
    ----------
    frame : pandas.DataFrame
        Catalogue-matched rows from a single training, validation, or test
        split. Must contain the column named by ``target``.
    target : str
        Target column whose values can be converted to floats. Non-finite
        values and the missing-value sentinel ``-9999.0`` are excluded.
        Columns ending in ``_flux`` additionally require positive
        values and are transformed with ``log10``.

    Returns
    -------
    rows : pandas.DataFrame
        Retained rows in their original order, with a reset integer index.
        All columns are preserved.
    y : numpy.ndarray
        One-dimensional floating-point targets aligned with ``rows``.
        Flux targets are in log10 units; other targets retain their supplied
        units.
    """
    y = frame[target].to_numpy(dtype=float) # load to numpy
    keep = np.isfinite(y) & (y != -9999.0) # filter for removing non-finite and sentiel (i.e., mask/-9999.0) rows
    if target.endswith("_flux"):
        keep &= y > 0 # keep positive fluxes only
    rows = frame.loc[keep].reset_index(drop=True)
    y = y[keep]
    if target.endswith("_flux"):
        y = np.log10(y) # log10 flux values for scale
    return rows, y


def matrix(frame: pd.DataFrame, arm: str) -> np.ndarray:
    """Build the NumPy input array for the selected representation, 
    optionally adding redshift and flux normalisation.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows from a single split (i.e, train or val or test), containing equally shaped
        embeddings in the column selected by ``arm`` (i.e., what representation). 
        Redshift-supplied arms also require a numeric ``z`` column for appending. 
        Values must be finite and convertible to floats.
    arm : str
        Representation to use: ``orig``, ``uncond``, ``cond``, ``orig+z``,
        or ``cond+z``. The ``+z`` variants append redshift to the selected
        embedding. Appending ``+flux`` to any arm adds log10 of the Spender normalisation 
        factor from ``norm`` as the final predictor; the spectra are normalised prior 
        to encoding so this is important for flux-dependent quantities.

    Returns
    -------
    x : numpy.ndarray
        Two-dimensional floating-point array of shape
        ``(len(frame), n_features)`` in the input row order. Embedding
        dimensions are flattened, with one extra feature for ``+z`` arms.
        No rows are dropped; flux is log10-transformed but no standardisation
        is applied here.

    Raises
    ------
    ValueError
        If the arm is unknown, a required ``z`` column is absent, or the
        resulting predictors contain non-finite values. Empty inputs or
        inconsistently shaped embeddings also cannot be stacked.
    """
    if arm not in SUPPORTED_ARMS:
        raise ValueError(f"Unknown representation: {arm}")
    if "z" in arm.split("+")[1:] and "z" not in frame:
        raise ValueError("A z column is required for redshift-supplied predictors")
    base = arm.split("+")[0] # extract representation name
    x = np.stack(frame[base].to_numpy()).astype(float) # process all embeddings to a numpy array
    x = x.reshape(len(frame), -1)
    if "z" in arm.split("+")[1:]:
        x = np.column_stack((x, frame["z"].to_numpy(dtype=float))) # append redshift
    if "flux" in arm.split("+")[1:]:
        norm = frame["norm"].to_numpy(dtype=float)
        if not (np.isfinite(norm) & (norm > 0)).all():
            raise ValueError("Flux normalisation must be finite and strictly positive")
        x = np.column_stack((x, np.log10(norm))) # append flux
    if not np.isfinite(x).all():
        message = f"Non-finite features in {arm}"
        raise ValueError(message)
    return x


def fit_and_score(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    y_train: np.ndarray,
    y_validation: np.ndarray,
    y_test: np.ndarray,
    target: str,
    arm: str,
    seed: int,
    max_iter: int,
) -> dict:
    """Fit linear and MLP probes and evaluate them on the supplied test split.

    Parameters
    ----------
    train, validation, test : pandas.DataFrame
        Target-valid rows from the existing splits, containing
        the representation columns required by ``matrix``. Callers must
        check that splits do not overlap; ``run_comparison`` performs this check.
    y_train, y_validation, y_test : numpy.ndarray
        One-dimensional finite target arrays aligned with the corresponding
        dataframe rows. Flux targets must already be log10-transformed by
        ``target_rows``.
    target : str
        Target name recorded in the results and diagnostic messages.
    arm : str
        Input representation accepted by ``matrix``: ``orig``, ``uncond``,
        ``cond``, ``orig+z``, or ``cond+z``, optionally followed by ``+flux``.
        The ``+flux`` variants append log10 of the spectral normalisation.
    seed : int
        MLP random seed controlling weight initialisation and minibatch
        ordering.
    max_iter : int
        Positive maximum number of MLP training epochs. Each epoch processes
        all training rows while preserving Adam's optimiser state.

    Returns
    -------
    scores : dict
        Target, arm, model seed, and sample counts for all three splits;
        test R2 and RMSE for each model; and MLP training diagnostics.
        ``mlp_n_iter`` counts completed epochs, ``mlp_best_epoch`` identifies
        the selected epoch (one-based), and ``mlp_validation_r2`` records
        its validation R2. ``mlp_hit_cap`` indicates that the epoch budget
        was exhausted without triggering early stopping. Test metrics use
        the supplied target units, including log10 units for fluxes.
    """
    x_train, x_test = matrix(train, arm), matrix(test, arm) 
    # create the training and test matrices
    xs = StandardScaler().fit(x_train) 
    x_train, x_test = xs.transform(x_train), xs.transform(x_test) # scale train/test
    x_validation = xs.transform(matrix(validation, arm)) # scale val
    ys = StandardScaler().fit(y_train.reshape(-1, 1)) # standard scale y

    linear = LinearRegression().fit(x_train, y_train)
    linear_pred = linear.predict(x_test)

    mlp = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        early_stopping=False,
        random_state=np.random.RandomState(seed),
    )
    if max_iter < 1:
        raise ValueError("max_iter must be positive")
    
    scaled_train = ys.transform(y_train.reshape(-1, 1)).ravel()
    scaled_validation = ys.transform(y_validation.reshape(-1, 1)).ravel()
    best_score = -np.inf
    stale_epochs = 0
    patience, tolerance = 20, 1e-4
    best_weights = None
    stopped = False
    for epoch in range(1, max_iter + 1):
        mlp.partial_fit(x_train, scaled_train)
        score = r2_score(scaled_validation, mlp.predict(x_validation))
        if not np.isfinite(score):
            raise ValueError(f"Non-finite validation R2 for {target}/{arm}")
        # check whether there is sufficient improvement from previous epoch to continue
        stale_epochs = stale_epochs + 1 if score < best_score + tolerance else 0
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_weights = (
                [w.copy() for w in mlp.coefs_],
                [w.copy() for w in mlp.intercepts_],
            )
        if stale_epochs > patience:
            stopped = True
            break
    mlp.coefs_, mlp.intercepts_ = best_weights
    mlp_pred = ys.inverse_transform(
        mlp.predict(x_test).reshape(-1, 1)
    ).ravel()
    hit_cap = not stopped

    return {
        "target": target,
        "arm": arm,
        "model_seed": seed,
        "n_train": len(y_train),
        "n_validation": len(y_validation),
        "n_test": len(y_test),
        "linear_r2": r2_score(y_test, linear_pred),
        "mlp_r2": r2_score(y_test, mlp_pred),
        "linear_rmse": root_mean_squared_error(y_test, linear_pred),
        "mlp_rmse": root_mean_squared_error(y_test, mlp_pred),
        "mlp_n_iter": epoch,
        "mlp_best_epoch": best_epoch,
        "mlp_validation_r2": best_score,
        "mlp_hit_cap": hit_cap,
    }


def validate_frame(frame: pd.DataFrame, *, targets=TARGETS, arms=ARMS) -> None:
    """Validate a prepared data split (train, val or test)

    Parameters
    ----------
    frame : pandas.DataFrame
        Catalogue-matched, sample-selected rows with unique, integer
        ``sid`` values and embedding redshift in ``z``. Matching, column
        naming, and any mask-ratio selection must be completed upstream.
    targets : sequence of str
        Target columns required for this comparison. Use ``z`` for redshift.
    arms : sequence of str
        Representation arms whose base embedding columns must be present.

    Raises
    ------
    ValueError
        If required columns are missing, spectrum IDs are invalid or
        duplicated, an arm is unknown, or the legacy ``z_x`` target is used.
    """
    unknown = set(arms) - set(SUPPORTED_ARMS)
    if unknown:
        raise ValueError(f"Unknown representations: {sorted(unknown)}")
    if "z_x" in targets:
        raise ValueError("Use the prepared embedding-redshift column 'z', not 'z_x'") 
    required = {"sid", "z", *targets, *(arm.split("+")[0] for arm in arms)}
    if any("flux" in arm.split("+")[1:] for arm in arms):
        required.add("norm")
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing prepared input columns: {sorted(missing)}")
    if frame["sid"].isna().any() or not pd.api.types.is_integer_dtype(frame["sid"]):
        raise ValueError("Spectrum IDs must be non-null integers")
    if frame["sid"].duplicated().any():
        raise ValueError("Duplicate spectrum IDs")


def run_comparison(
    train,
    validation,
    test,
    *,
    targets=TARGETS,
    arms=ARMS,
    seeds=MLP_SEEDS,
    max_iter=500,
):
    """Run linear and MLP probes across targets, arms, and seeds.

    Parameters
    ----------
    train, validation, test : pandas.DataFrame
        Prepared, catalogue-matched splits satisfying ``validate_frame``.
        Spectrum IDs must be unique within each split and disjoint across
        all three splits. Column naming and sample selection must already
        be complete; no additional train/validation/test split is created.
    targets : sequence of str, optional
        Physical-property columns to predict, defaulting to ``TARGETS``.
        Use ``z`` for embedding redshift. ``target_rows`` filters invalid
        target values and log10-transforms positive flux targets separately
        within each split.
    arms : sequence of str, optional
        Input combinations accepted by ``matrix``. Defaults to ``ARMS``:
        ``orig``, ``uncond``, ``cond``, ``orig+z``, and ``cond+z``.
        Each also supports a ``+flux`` suffix, including ``orig+z+flux``
        and ``cond+z+flux``, which appends log10 of the positive spectral
        normalisation from ``norm``. Flux-input combinations must be requested
        explicitly; they are not included by default. All combinations with
        ``+z`` are skipped when predicting ``z``, including those with ``+flux``.
    seeds : sequence of int, optional
        MLP training seeds, defaulting to ``MLP_SEEDS``. These control weight
        initialisation and minibatch ordering, not split membership or
        upstream encoder/flow training.
    max_iter : int, optional
        Maximum MLP epochs per fit, defaulting to 500. Must be positive.

    Returns
    -------
    scores : pandas.DataFrame
        One row per evaluated target, arm, and seed combination, containing
        the identifiers, split sample counts, linear and MLP test R2/RMSE,
        and MLP validation and stopping diagnostics from ``fit_and_score``.

    Raises
    ------
    ValueError
        If input validation fails, spectrum IDs overlap across splits, or
        a target has fewer than 20 valid training rows or fewer than two
        valid validation or test rows. Errors from individual fits propagate.
    """
    targets, arms = tuple(targets), tuple(arms)
    for frame in (train, validation, test):
        validate_frame(frame, targets=targets, arms=arms) # check the df
    splits = {"training": train, "validation": validation, "test": test}
    names = list(splits)
    for i, name in enumerate(names):
        for other in names[i + 1 :]:
            if set(splits[name].sid) & set(splits[other].sid):
                raise ValueError(f"{name} and {other} spectrum IDs overlap")
    rows = []
    with threadpool_limits(limits=1): 
        for target in targets:
            tr, yt = target_rows(train, target)
            va, yv = target_rows(validation, target)
            te, ye = target_rows(test, target)
            if len(tr) < 20 or len(va) < 2 or len(te) < 2:
                raise ValueError(f"Insufficient valid rows for {target}")
            for arm in arms:
                if target == "z" and "z" in arm.split("+")[1:]:
                    continue
                for seed in seeds:
                    rows.append(
                        fit_and_score(
                            tr, va, te, yt, yv, ye, 
                            target, arm, seed, max_iter
                        )
                    )
    return pd.DataFrame(rows)


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    """Aggregate each fit score into a comparison table with means, mins and maxs.

    Parameters
    ----------
    scores : pandas.DataFrame
        Per-fit results from ``run_comparison``, with one row per target,
        arm, and training seed. Required columns are ``target``, ``arm``,
        ``model_seed``, ``n_train``, ``n_test``, ``linear_r2``, ``mlp_r2``,
        and ``mlp_hit_cap``. ``n_validation`` is optional to support archived
        results. Within each target/arm group, sample counts and linear R2
        are expected to be identical across seeds; this is not checked here.

    Returns
    -------
    summary : pandas.DataFrame
        One row per target/arm group, in first-appearance order. Sample
        counts and ``linear_r2`` use the first non-null value in each group.
        ``n_validation`` is included only when present in ``scores``.
        ``mlp_r2_mean``, ``mlp_r2_min``, and ``mlp_r2_max`` summarise MLP test
        R2 across rows. ``n_training_seeds`` counts distinct non-null seeds,
        and ``iteration_caps`` counts fits that reached the epoch budget
        without triggering early stopping.
    """
    return (
        scores.groupby(["target", "arm"], sort=False)
        .agg(
            n_train=("n_train", "first"),
            **(
                {"n_validation": ("n_validation", "first")}
                if "n_validation" in scores
                else {}
            ),
            n_test=("n_test", "first"),
            linear_r2=("linear_r2", "first"),
            mlp_r2_mean=("mlp_r2", "mean"),
            mlp_r2_min=("mlp_r2", "min"),
            mlp_r2_max=("mlp_r2", "max"),
            n_training_seeds=("model_seed", "nunique"),
            iteration_caps=("mlp_hit_cap", "sum"),
        )
        .reset_index()
    )
