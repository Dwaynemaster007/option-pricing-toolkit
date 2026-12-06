# Option Pricing Toolkit

Black-Scholes-Merton pricing, Greeks, implied volatility, Cox-Ross-Rubinstein binomial trees (European and American) and Monte Carlo pricing, in plain Python with NumPy and SciPy.

Part of my path toward quantitative finance (finance, math, programming, data science). I'm Thubelihle Dlamini, a Pricing Analyst and MSc Financial Engineering student.

## What's inside

| Function | What it does |
|---|---|
| `bs_price` | Closed-form European call/put price with a continuous dividend yield |
| `bs_greeks` | Delta, gamma, vega, theta, rho |
| `implied_vol` | Implied volatility via Brent root-finding |
| `crr_price` | Binomial tree, European or American exercise |
| `mc_price` | Monte Carlo with antithetic variates, returns price and standard error |

## Quick start

```python
from optionpricing import bs_price, bs_greeks, implied_vol, crr_price

bs_price(100, 100, 1.0, 0.05, 0.20, "call")            # 10.4506
bs_greeks(100, 100, 1.0, 0.05, 0.20)["delta"]          # 0.6368
implied_vol(10.45, 100, 100, 1.0, 0.05, "call")        # ~0.20
crr_price(100, 100, 1.0, 0.05, 0.20, steps=500, option="put", american=True)
```

## Tests

```bash
pip install -r requirements.txt
pytest
```

The tests check the textbook price, put-call parity, Greeks against finite differences, implied-vol round trips, binomial convergence to Black-Scholes, the American-put early-exercise premium and Monte Carlo agreement within sampling error.

## Notes

Educational code. It assumes constant volatility and rates and has not been validated for production trading or risk use.

## Licence

MIT
