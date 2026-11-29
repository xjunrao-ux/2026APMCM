"""Representative playback conditions, observed support, and uncertainty summaries."""

import numpy as np

from _fit_q3_work import CALLS, CTYPE, D, FIRST, LAT, N, Y, YCODE


DISTANCES = (50, 100, 150)
CONDITIONS = tuple((c, d) for c in range(len(CALLS)) for d in DISTANCES)
EVENTS = np.column_stack([Y, YCODE > 0])
TIMES = np.column_stack([np.where(Y, LAT, np.nan), np.where(np.isfinite(FIRST), FIRST, np.nan)])



def observed_support(call, distance, group_size, endpoint):
    at_distance = (CTYPE == call) & (D == distance)
    exact = at_distance & (N == group_size)
    raw = {
        "distance_sample": at_distance.sum(),
        "distance_events": EVENTS[at_distance, endpoint].sum(),
        "exact_sample": exact.sum(),
        "exact_events": EVENTS[exact, endpoint].sum(),
    }
    if raw["exact_sample"]:
        status = "exact_observed" if raw["exact_events"] else "no_response_exact"
    elif raw["distance_sample"] and not raw["distance_events"]:
        status = "no_response_at_distance"
    else:
        status = "prediction_only"
    return raw, status


def summarize(point, samples):
    return np.stack([point, *np.quantile(samples, (0.025, 0.975), axis=0)], axis=-1)
