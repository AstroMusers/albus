"""Numerical helpers shared by classifier visualization scripts."""

import numpy as np


def safe_div(a, b, fill=0.0):
    return a / b if b > 0 else fill


def safe_div_zero(a, b):
    return safe_div(a, b)


from tdpy.astro import rounded_earth_radius_m


from tdpy.numerics import bin_centers_from_edges


from tdpy.exoplanet import planet_star_radius_ratio


from tdpy.numerics import histogram2d_detected


from tdpy.numerics import quantile_bin_edges


from tdpy.numerics import positive_classification_counts


from tdpy.numerics import precision_recall


from tdpy.numerics import precision_recall_f1


from tdpy.numerics import classification_metrics_over_thresholds


def confusion_counts_numpy(y_true, y_pred):
    """Return NumPy counts in true-positive, true-negative, false-positive, false-negative order."""
    tp, fp, fn = positive_classification_counts(y_true, y_pred)
    tn = np.sum((y_true == 0) & (y_pred == 0))
    return tp, tn, fp, fn