"""Check the added flux feature, pairing and redshift leakage guards."""
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from wwdc_spectra.evaluation.physical_probes import matrix, run_comparison

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'results/table_2'))
from prepare_physical_probes import join_norm


def frame(start):
    n = 25
    return pd.DataFrame(dict(sid=np.arange(start, start+n), z=np.linspace(.05,.15,n),
                             orig=[[1.,2.]]*n, norm=np.full(n,100.)))


def test_flux_matrix():
    f=frame(0)
    np.testing.assert_allclose(matrix(f,'orig+z+flux')[:,-2:],
                               np.column_stack((f.z,np.full(len(f),2.))))
    for v in (0,-1,np.inf,np.nan):
        f.loc[0,'norm']=v
        with pytest.raises(ValueError):
            matrix(f,'orig+flux')


def test_redshift_leakage_guard():
    with patch('wwdc_spectra.evaluation.physical_probes.fit_and_score') as fit:
        result=run_comparison(frame(0),frame(25),frame(50),targets=['z'],
                              arms=['orig+z+flux'],seeds=[42])
    fit.assert_not_called()
    assert result.empty


def test_join_identity_order_and_rejection():
    f=frame(0).drop(columns='norm')
    source=f[['sid','z']].rename(columns={'z':'z_source'}).assign(norm=10.)
    source.loc[0,'norm']=0
    result, audit=join_norm(f,source.iloc[::-1])
    assert result.sid.tolist()==list(range(1,25))
    assert audit['invalid_normalisation']==1
    with pytest.raises(ValueError):
        join_norm(f,source.iloc[1:])
    source.loc[1,'z_source']=.9
    with pytest.raises(ValueError):
        join_norm(f,source)
