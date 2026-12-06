"""Option pricing toolkit: Black-Scholes-Merton, Greeks, implied volatility,
Cox-Ross-Rubinstein binomial trees and Monte Carlo pricing."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _d1_d2(s, k, t, r, sigma, q=0.0):
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma**2) * t) / (sigma * math.sqrt(t))
    return d1, d1 - sigma * math.sqrt(t)


def bs_price(s, k, t, r, sigma, option="call", q=0.0):
    """Black-Scholes-Merton price of a European option with continuous dividend yield q."""
    if t <= 0 or sigma <= 0:
        intrinsic = max(s - k, 0.0) if option == "call" else max(k - s, 0.0)
        return intrinsic
    d1, d2 = _d1_d2(s, k, t, r, sigma, q)
    if option == "call":
        return s * math.exp(-q * t) * norm.cdf(d1) - k * math.exp(-r * t) * norm.cdf(d2)
    return k * math.exp(-r * t) * norm.cdf(-d2) - s * math.exp(-q * t) * norm.cdf(-d1)


def bs_greeks(s, k, t, r, sigma, option="call", q=0.0):
    """Delta, gamma, vega (per 1.00 vol), theta (per year) and rho (per 1.00 rate)."""
    d1, d2 = _d1_d2(s, k, t, r, sigma, q)
    pdf = norm.pdf(d1)
    disc_q, disc_r = math.exp(-q * t), math.exp(-r * t)
    gamma = disc_q * pdf / (s * sigma * math.sqrt(t))
    vega = s * disc_q * pdf * math.sqrt(t)
    if option == "call":
        delta = disc_q * norm.cdf(d1)
        theta = (-s * disc_q * pdf * sigma / (2 * math.sqrt(t))
                 - r * k * disc_r * norm.cdf(d2) + q * s * disc_q * norm.cdf(d1))
        rho = k * t * disc_r * norm.cdf(d2)
    else:
        delta = -disc_q * norm.cdf(-d1)
        theta = (-s * disc_q * pdf * sigma / (2 * math.sqrt(t))
                 + r * k * disc_r * norm.cdf(-d2) - q * s * disc_q * norm.cdf(-d1))
        rho = -k * t * disc_r * norm.cdf(-d2)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def implied_vol(price, s, k, t, r, option="call", q=0.0, lo=1e-6, hi=5.0):
    """Implied volatility by Brent root-finding. Raises ValueError if price is outside no-arbitrage bounds."""
    f = lambda sig: bs_price(s, k, t, r, sig, option, q) - price
    if f(lo) > 0 or f(hi) < 0:
        raise ValueError("price outside the range attainable with volatility in [lo, hi]")
    return brentq(f, lo, hi, xtol=1e-12)


def crr_price(s, k, t, r, sigma, steps=500, option="call", american=False, q=0.0):
    """Cox-Ross-Rubinstein binomial tree (European or American exercise)."""
    dt = t / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    disc = math.exp(-r * dt)
    j = np.arange(steps + 1)
    prices = s * u ** (steps - j) * d**j
    values = np.maximum(prices - k, 0.0) if option == "call" else np.maximum(k - prices, 0.0)
    for i in range(steps - 1, -1, -1):
        values = disc * (p * values[:-1] + (1 - p) * values[1:])
        if american:
            j = np.arange(i + 1)
            prices = s * u ** (i - j) * d**j
            exercise = np.maximum(prices - k, 0.0) if option == "call" else np.maximum(k - prices, 0.0)
            values = np.maximum(values, exercise)
    return float(values[0])


def mc_price(s, k, t, r, sigma, n=200_000, option="call", q=0.0, seed=42):
    """Monte Carlo price with antithetic variates. Returns (price, standard_error)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n // 2)
    z = np.concatenate([z, -z])
    st = s * np.exp((r - q - 0.5 * sigma**2) * t + sigma * math.sqrt(t) * z)
    payoff = np.maximum(st - k, 0.0) if option == "call" else np.maximum(k - st, 0.0)
    disc = math.exp(-r * t) * payoff
    return float(disc.mean()), float(disc.std(ddof=1) / math.sqrt(len(disc)))
