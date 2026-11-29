"""Fit and use a finite-window response latency model from Data02."""

import numpy as np
from scipy.special import log_ndtr

from _fit_q3_work import (
    BEHAVIORS, CON, NAT, PAIRS, TIME_SD, TRACK, TRACK_ID, TRACKS, W, X, YCODE, fit_time,
)


ENDPOINTS = (*BEHAVIORS, "Any")
ZERO_UPPER = 0.5
TIME_SCALES = (0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0)
MIDPOINTS = (3.0, 5.0, 10.0, 3.0)
CHECK_TIMES = np.array([3.0, 5.0, 10.0])
HELD_OUT = tuple(PAIRS[ids].ravel() for ids in TRACK_ID.values())


def time_parameters(x, fit):
    return x @ fit[:-1], np.exp(fit[-1])


def conditional_cdf(seconds, mu, sigma):
    log_window = log_ndtr((np.log(W) - mu) / sigma)
    seconds = np.asarray(seconds, dtype=float)
    interior = np.clip(seconds, np.finfo(float).tiny, W)
    cdf = np.exp(log_ndtr((np.log(interior) - mu) / sigma) - log_window)
    return np.where(seconds <= 0, 0.0, cdf)


def conditional_loglik(time, mu, sigma, zero_upper):
    zero = time == 0
    log_time = np.log(np.where(zero, zero_upper, time))
    z = (log_time - mu) / sigma
    log_density = -0.5 * z**2 - np.log(sigma) - log_time - 0.5 * np.log(2 * np.pi)
    return np.where(zero, log_ndtr(z), log_density) - log_ndtr((np.log(W) - mu) / sigma)


def fit_endpoint(columns, time, weight, midpoint, scale, zero_upper=ZERO_UPPER, start=None):
    x = X[:, columns]
    included = np.isfinite(time) & (weight > 0)
    sd = TIME_SD[columns].copy()
    sd[1:] *= scale
    return fit_time(x[included], time[included], weight[included], midpoint, zero_upper,
                    start=start, coefficient_sd=sd)


def validate_time(columns, time, midpoint, candidates):
    cdf = np.empty((len(candidates), len(time), len(CHECK_TIMES)))
    loss = np.empty((len(candidates), len(time)))
    for held in HELD_OUT:
        rows = held[np.isfinite(time[held])]
        if not len(rows):
            continue
        weights = np.ones(len(time))
        weights[held] = 0
        for i, scale in enumerate(candidates):
            terms = columns if scale > 0 else columns[:1]
            fit = fit_endpoint(terms, time, weights, midpoint, scale)
            mu, sigma = time_parameters(X[np.ix_(rows, terms)], fit)
            cdf[i, rows] = conditional_cdf(CHECK_TIMES, mu[:, None], sigma)
            loss[i, rows] = -conditional_loglik(time[rows], mu, sigma, ZERO_UPPER)
    valid = np.isfinite(time)
    score = loss[:, valid].mean(axis=1)
    best = np.argmin(score)
    return candidates[best], {
        "conditional_log_loss": score,
        "conditional_cdf_checks": {
            "seconds": CHECK_TIMES,
            "held_out_prediction": cdf[best, valid].mean(axis=0),
            "observed": (time[valid, None] <= CHECK_TIMES).mean(axis=0),
        },
    }


def track_bootstrap(repeats):
    rng = np.random.default_rng(7112026)
    for _ in range(repeats):
        tracks = np.concatenate([rng.choice(pool, len(pool), replace=True) for pool in TRACKS])
        unique, counts = np.unique(tracks, return_counts=True)
        by_track = dict(zip(unique, counts))
        per_pair = [by_track.get(track, 0) for track in TRACK]
        w = np.zeros(len(YCODE))
        w[NAT] = w[CON] = per_pair
        yield w
