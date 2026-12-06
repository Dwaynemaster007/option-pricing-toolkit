import math

import pytest

from optionpricing import bs_greeks, bs_price, crr_price, implied_vol, mc_price

S, K, T, R, SIG = 100.0, 100.0, 1.0, 0.05, 0.2


def test_known_value():
    # Standard textbook value for these inputs
    assert bs_price(S, K, T, R, SIG, "call") == pytest.approx(10.4506, abs=1e-3)
    assert bs_price(S, K, T, R, SIG, "put") == pytest.approx(5.5735, abs=1e-3)


def test_put_call_parity():
    c, p = bs_price(S, K, T, R, SIG, "call"), bs_price(S, K, T, R, SIG, "put")
    assert c - p == pytest.approx(S - K * math.exp(-R * T), abs=1e-10)


def test_greeks_match_finite_differences():
    h = 1e-4
    g = bs_greeks(S, K, T, R, SIG)
    up, dn = bs_price(S + h, K, T, R, SIG), bs_price(S - h, K, T, R, SIG)
    assert g["delta"] == pytest.approx((up - dn) / (2 * h), abs=1e-5)
    assert g["gamma"] == pytest.approx((up - 2 * bs_price(S, K, T, R, SIG) + dn) / h**2, abs=1e-4)
    vup, vdn = bs_price(S, K, T, R, SIG + h), bs_price(S, K, T, R, SIG - h)
    assert g["vega"] == pytest.approx((vup - vdn) / (2 * h), abs=1e-4)


def test_implied_vol_roundtrip():
    price = bs_price(S, 110, 0.5, R, 0.33, "put")
    assert implied_vol(price, S, 110, 0.5, R, "put") == pytest.approx(0.33, abs=1e-8)


def test_binomial_converges_to_bs():
    assert crr_price(S, K, T, R, SIG, steps=1000) == pytest.approx(bs_price(S, K, T, R, SIG), abs=0.02)


def test_american_put_at_least_european():
    eu = crr_price(S, K, T, R, SIG, steps=500, option="put")
    am = crr_price(S, K, T, R, SIG, steps=500, option="put", american=True)
    assert am >= eu


def test_monte_carlo_within_error():
    price, se = mc_price(S, K, T, R, SIG)
    assert abs(price - bs_price(S, K, T, R, SIG)) < 4 * se
