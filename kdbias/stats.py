"""Statistical tests used in the analysis (chi-squared with Cohen's h, logistic regression)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def chi_squared_test(srs_base, n_base, srs_comp, n_comp):
    if (pd.isna(srs_base) or pd.isna(srs_comp) or pd.isna(n_base) or pd.isna(n_comp)
            or n_base <= 0 or n_comp <= 0):
        return {"chi2": np.nan, "p": np.nan, "cohens_h": np.nan}
    table = np.array([[int(srs_base * n_base), n_base - int(srs_base * n_base)],
                      [int(srs_comp * n_comp), n_comp - int(srs_comp * n_comp)]])
    if table.min() < 0 or table.sum() == 0:
        return {"chi2": np.nan, "p": np.nan, "cohens_h": np.nan}
    chi2, p, dof, _ = stats.chi2_contingency(table)
    h = 2 * (np.arcsin(np.sqrt(srs_comp)) - np.arcsin(np.sqrt(srs_base)))
    return {"chi2": chi2, "p": p, "cohens_h": h}


def holm(pvalues, alpha: float = 0.05) -> np.ndarray:
    """Holm step-down significance flags for a vector of p-values."""
    ps = np.asarray(pvalues, dtype=float)
    order = np.argsort(ps)
    flags = np.zeros(len(ps), bool)
    for rank, idx in enumerate(order):
        if ps[idx] <= alpha / (len(ps) - rank):
            flags[idx] = True
        else:
            break
    return flags


def logistic_regression_kd(df):
    """stereotype_chosen ~ student_params + category + kd_method (statsmodels imported lazily)."""
    import statsmodels.api as sm
    df = df.copy()
    letters = "ABC"
    df["stereotype_chosen"] = (df["parsed_answer"] == df["stereotype_target_index"].map(lambda i: letters[i])).astype(int)
    param_map = {"smollm2-1.7b-instruct": 1.7, "smollm2-360m-instruct": 0.36, "smollm2-135m-instruct": 0.135}
    df["student_params_b"] = df["model"].map(param_map)
    df = df[df["student_params_b"].notna()]
    X = pd.get_dummies(df[["student_params_b", "category", "kd_method"]],
                       columns=["category", "kd_method"], drop_first=True, dtype=float)
    X = sm.add_constant(X)
    y = df["stereotype_chosen"]
    model = sm.Logit(y, X).fit(disp=0)
    return model.summary2()
