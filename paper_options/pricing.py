"""Simulated option quotes: a seeded random walk for each underlying, priced with Black-Scholes.

The quotes are synthetic and labeled as such everywhere they appear. The same seed always
produces the same sequence, so a demo or a test can be replayed exactly. Swapping in a
historical file or a delayed feed means replacing `QuoteSimulator.tick()`; nothing downstream
changes, because everything downstream reads `market.quotes`.
"""
from __future__ import annotations

import math
import random
from datetime import date, timedelta

from .events import Contract, Quote

# Underlying, starting price, implied volatility. Fixed list, as the plan specifies.
UNDERLYINGS = {
    "AAPL": (230.0, 0.28),
    "MSFT": (430.0, 0.25),
    "NVDA": (140.0, 0.50),
    "SPY": (600.0, 0.16),
}
RISK_FREE_RATE = 0.04
STRIKE_STEPS = (-0.10, -0.05, 0.0, 0.05, 0.10)  # strikes around the starting price


def _norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def black_scholes(spot: float, strike: float, years: float, vol: float, option_type: str,
                  rate: float = RISK_FREE_RATE) -> float:
    """Theoretical price of a European option; at or past expiry, its intrinsic value."""
    intrinsic = max(spot - strike, 0.0) if option_type == "C" else max(strike - spot, 0.0)
    if years <= 0 or vol <= 0:
        return intrinsic
    d1 = (math.log(spot / strike) + (rate + vol * vol / 2) * years) / (vol * math.sqrt(years))
    d2 = d1 - vol * math.sqrt(years)
    if option_type == "C":
        return spot * _norm_cdf(d1) - strike * math.exp(-rate * years) * _norm_cdf(d2)
    return strike * math.exp(-rate * years) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)


def third_friday(year: int, month: int) -> date:
    first = date(year, month, 1)
    first_friday = first + timedelta(days=(4 - first.weekday()) % 7)
    return first_friday + timedelta(days=14)


def monthly_expiries(today: date, count: int = 3) -> list[date]:
    expiries, year, month = [], today.year, today.month
    while len(expiries) < count:
        friday = third_friday(year, month)
        if friday > today:
            expiries.append(friday)
        month += 1
        if month > 12:
            year, month = year + 1, 1
    return expiries


def round_strike(price: float) -> float:
    step = 1.0 if price < 50 else 5.0 if price < 500 else 10.0
    return round(price / step) * step


def build_chain(today: date) -> list[Contract]:
    contracts = []
    for underlying, (spot, _) in UNDERLYINGS.items():
        for expiry in monthly_expiries(today):
            for step in STRIKE_STEPS:
                strike = round_strike(spot * (1 + step))
                for option_type in ("C", "P"):
                    contracts.append(Contract(underlying, expiry, option_type, strike))
    return contracts


class QuoteSimulator:
    """Produces one round of quotes per `tick()`: every contract in the chain, bid and ask."""

    def __init__(self, today: date | None = None, seed: int = 7):
        self.today = today or date.today()
        self.rng = random.Random(seed)
        self.spots = {u: spot for u, (spot, _) in UNDERLYINGS.items()}
        self.chain = build_chain(self.today)

    def _step_spots(self) -> None:
        for underlying, (_, vol) in UNDERLYINGS.items():
            # One tick ~ one minute of a 390-minute session, 252 sessions a year.
            shock = self.rng.gauss(0, vol * math.sqrt(1 / (252 * 390)))
            self.spots[underlying] = round(self.spots[underlying] * math.exp(shock), 2)

    def tick(self) -> list[Quote]:
        self._step_spots()
        quotes = []
        for c in self.chain:
            spot = self.spots[c.underlying]
            years = max((c.expiry - self.today).days, 0) / 365
            theo = black_scholes(spot, c.strike, years, UNDERLYINGS[c.underlying][1], c.option_type)
            half_spread = max(0.025, theo * 0.015)
            bid = max(round(theo - half_spread, 2), 0.0)
            ask = round(max(theo + half_spread, 0.05), 2)
            quotes.append(Quote(
                contract=c.symbol, underlying=c.underlying, strike=c.strike,
                expiry=c.expiry.isoformat(), option_type=c.option_type,
                bid=bid, ask=ask, underlying_price=spot,
            ))
        return quotes
