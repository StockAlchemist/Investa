# -*- coding: utf-8 -*-
"""Thai feeder funds, reviewed and valued through the ETF each one holds.

A Thai SSF/RMF feeder fund has no ticker, no statements and no earnings, so the
single-company models in ``financial_ratios`` have nothing to work on. But it
puts nearly all its money in one foreign ETF, and an index ETF *can* be valued:
on the combined earnings of the companies inside it.

The value is worked out on the ETF, in the ETF's own currency, and carried to
the fund as a ratio:

    fund value per unit = fund NAV x (ETF value / ETF price on the NAV's date)

A ratio needs no exchange rate, so it holds for hedged and unhedged funds alike.
It is matched to the NAV's own date because Thai NAVs are published days late:
dividing by today's ETF price would book the market's move since then as a
change in value.

What this does not capture: the Thai fund's own fee on top of the ETF's, hedging
costs, and the baht's future path. The clients say so beside the number.
"""

import logging
from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from utils_time import get_est_today

logger = logging.getLogger(__name__)

PROJECTION_YEARS = 5

# Earnings forecasts go out of date. Past this age the value is still shown, but
# marked low confidence with a note saying why.
ASSUMPTIONS_MAX_AGE_DAYS = 180


@dataclass(frozen=True)
class Scenario:
    """One case of the two-stage earnings model. Rates are fractions."""

    name: str
    next_year_eps: float  # per ETF share, in the ETF's currency
    growth: float  # years 2 to PROJECTION_YEARS
    terminal_growth: float
    required_return: float
    return_on_equity: float  # sets the long-run payout: 1 - g / ROE


@dataclass(frozen=True)
class IndexModel:
    index_name: str
    as_of: date  # when the earnings forecasts below were gathered
    payout: float  # share of earnings paid out in the first stage
    scenarios: Tuple[Scenario, Scenario, Scenario]  # bear, base, bull
    source: str


@dataclass(frozen=True)
class FundProxy:
    fund_name: str
    etf_symbol: str  # Yahoo symbol
    etf_name: str
    hedging: str  # "unhedged" | "hedged"
    hedging_note: str


# Earnings assumptions per ETF. To refresh one: replace its earnings and move
# `as_of`. Forecasts quoted per index point are scaled to one ETF share by
# price / index level on the same day.
_AS_OF = date(2026, 12, 23)

INDEX_MODELS: Dict[str, IndexModel] = {
    "QQQM": IndexModel(
        index_name="Nasdaq-100",
        as_of=_AS_OF,
        payout=0.55,
        scenarios=(
            Scenario("bear", 12.03, 0.07, 0.040, 0.100, 0.25),
            Scenario("base", 13.30, 0.10, 0.045, 0.095, 0.25),
            Scenario("bull", 14.36, 0.13, 0.045, 0.090, 0.25),
        ),
        source="Bull is analyst consensus; base cuts it by 7%.",
    ),
    # S&P 500 forecasts of $386 / $408 / $428 per index point. IVV closed at
    # 734.26 with the index at 7,349.16 on 21 Dec 2026.
    "IVV": IndexModel(
        index_name="S&P 500",
        as_of=_AS_OF,
        payout=0.70,
        scenarios=(
            Scenario("bear", 386 * 734.26 / 7349.16, 0.05, 0.035, 0.095, 0.20),
            Scenario("base", 408 * 734.26 / 7349.16, 0.08, 0.040, 0.090, 0.20),
            Scenario("bull", 428 * 734.26 / 7349.16, 0.10, 0.040, 0.085, 0.20),
        ),
        source="Base is Goldman Sachs' forecast; bull is analyst consensus.",
    ),
    # CSI 300 forecasts of RMB 289 / 310 / 319 per index point. 83188.HK traded
    # at 41.10 with the index at 3,957.42 on 23 Dec 2026.
    "83188.HK": IndexModel(
        index_name="CSI 300",
        as_of=_AS_OF,
        payout=0.40,
        scenarios=(
            Scenario("bear", 289 * 41.10 / 3957.42, 0.04, 0.030, 0.095, 0.10),
            Scenario("base", 310 * 41.10 / 3957.42, 0.06, 0.035, 0.090, 0.10),
            Scenario("bull", 319 * 41.10 / 3957.42, 0.08, 0.035, 0.085, 0.10),
        ),
        source="Base is JPMorgan's forecast.",
    ),
    "CQQQ": IndexModel(
        index_name="FTSE China Technology",
        as_of=_AS_OF,
        payout=0.35,
        scenarios=(
            Scenario("bear", 2.30, 0.04, 0.030, 0.120, 0.13),
            Scenario("base", 2.45, 0.08, 0.035, 0.110, 0.14),
            Scenario("bull", 2.56, 0.12, 0.035, 0.100, 0.15),
        ),
        source="Bull is analyst consensus.",
    ),
}

# Which ETF each fund feeds, keyed by the local fund code.
#
# Each entry is a claim about what a fund owns, so only funds whose master fund
# is known belong here. A fund that is not listed keeps behaving as before.
# ES-GQG is left out on purpose: it is a provident-fund sub-policy that appears
# to feed an actively managed fund, not an ETF.
FUND_PROXIES: Dict[str, FundProxy] = {
    "TLUSNDQRMF": FundProxy(
        fund_name="Talis US Nasdaq-100 RMF",
        etf_symbol="QQQM",
        etf_name="Invesco NASDAQ 100 ETF",
        hedging="unhedged",
        hedging_note="Not hedged, so returns also move with the US dollar against the baht.",
    ),
    "TLUS500RMF": FundProxy(
        fund_name="Talis US Equity 500 RMF",
        etf_symbol="IVV",
        etf_name="iShares Core S&P 500 ETF",
        hedging="unhedged",
        hedging_note="Not hedged, so returns also move with the US dollar against the baht.",
    ),
    # The fund invests in the ETF's renminbi class, so this is the renminbi
    # counter (83188.HK), not 3188.HK. Yahoo quotes 3188.HK's price in Hong Kong
    # dollars but its NAV in renminbi.
    "SCBCHA-SSF": FundProxy(
        fund_name="SCB China A-Shares SSF",
        etf_symbol="83188.HK",
        etf_name="ChinaAMC CSI 300 Index ETF",
        hedging="hedged",
        hedging_note="Fully or almost fully hedged, per SCBAM's documents for the fund's E-channel SSF class.",
    ),
    # Official code SCBRMCTECH; see fund_nav_sync.FUND_CODE_ALIASES.
    "SCBRCTECH": FundProxy(
        fund_name="SCB China Technology RMF",
        etf_symbol="CQQQ",
        etf_name="Invesco China Technology ETF",
        hedging="hedged",
        hedging_note="Fully or almost fully hedged, which removes most currency moves but has a cost.",
    ),
}


def get_fund_proxy(symbol: Optional[str]) -> Optional[FundProxy]:
    """The ETF behind a fund code, or None for anything that is not a known feeder."""
    return FUND_PROXIES.get((symbol or "").strip().upper())


def scenario_value(
    s: Scenario, payout: float, required_return: Optional[float] = None
) -> float:
    """Present value of one ETF share under `s`."""
    r = s.required_return if required_return is None else required_return
    if r <= s.terminal_growth:
        raise ValueError("required return must exceed terminal growth")
    eps, value = s.next_year_eps, 0.0
    for year in range(1, PROJECTION_YEARS + 1):
        if year > 1:
            eps *= 1 + s.growth
        value += payout * eps / (1 + r) ** year
    long_run_payout = 1 - s.terminal_growth / s.return_on_equity
    terminal = eps * (1 + s.terminal_growth) * long_run_payout / (r - s.terminal_growth)
    return value + terminal / (1 + r) ** PROJECTION_YEARS


def implied_return(s: Scenario, payout: float, price: float) -> Optional[float]:
    """The yearly return a buyer at `price` earns if `s`'s earnings come true."""
    lo, hi = s.terminal_growth + 1e-4, 0.5
    if not price or price <= 0:
        return None
    if not scenario_value(s, payout, hi) < price < scenario_value(s, payout, lo):
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if scenario_value(s, payout, mid) > price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _positive(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if 0 < number < float("inf") else None


def _latest_nav(symbol: str) -> Tuple[Optional[str], Optional[float]]:
    from market_db import MarketDatabase

    try:
        row = MarketDatabase().get_latest_fund_navs().get(symbol.upper())
    except Exception as exc:
        logger.warning(f"Fund proxy: could not read the NAV of {symbol}: {exc}")
        return None, None
    return (str(row[0])[:10], _positive(row[1])) if row else (None, None)


def _etf_info(mdp: Any, etf_symbol: str, force_refresh: bool) -> Dict[str, Any]:
    """The ETF's fundamentals, with a live price where one is available."""
    info = dict(mdp.get_fundamental_data(etf_symbol, force_refresh=force_refresh) or {})
    try:
        quotes = mdp.get_current_quotes([etf_symbol], {"USD"}, {}, set())[0]
        live = _positive((quotes.get(etf_symbol) or {}).get("price"))
        if live:
            info["regularMarketPrice"] = info["currentPrice"] = live
    except Exception as exc:
        logger.warning(f"Fund proxy: live price of {etf_symbol} unavailable: {exc}")
    return info


def _etf_price_on(mdp: Any, etf_symbol: str, day: str) -> Optional[float]:
    """The ETF's close on `day`, or its last close before it."""
    from financial_ratios import _price_on_or_before, load_price_history_for_multiples

    try:
        prices = load_price_history_for_multiples(mdp, etf_symbol, years=1)
        return _positive(_price_on_or_before(prices, day))
    except Exception as exc:
        logger.warning(f"Fund proxy: no {etf_symbol} close for {day}: {exc}")
        return None


def _format_day(day: date) -> str:
    return day.strftime("%d %b %Y")


def _valuation(
    symbol: str,
    proxy: FundProxy,
    info: Dict[str, Any],
    nav_date: Optional[str],
    nav: Optional[float],
    price_at_nav: Optional[float],
) -> Dict[str, Any]:
    model = INDEX_MODELS[proxy.etf_symbol]
    price = _positive(info.get("regularMarketPrice")) or _positive(
        info.get("currentPrice")
    )
    values = {s.name: scenario_value(s, model.payout) for s in model.scenarios}
    base = model.scenarios[1]
    stale = (get_est_today() - model.as_of).days > ASSUMPTIONS_MAX_AGE_DAYS

    scenarios: List[Dict[str, Any]] = [
        {
            "name": s.name,
            "next_year_eps": s.next_year_eps,
            "growth": s.growth,
            "terminal_growth": s.terminal_growth,
            "required_return": s.required_return,
            "etf_value": values[s.name],
        }
        for s in model.scenarios
    ]
    result: Dict[str, Any] = {
        "current_price": nav,
        "average_intrinsic_value": None,
        "models": {},
        "valuation_status": "index_model",
        "fund_proxy": {
            "fund_code": symbol.upper(),
            "fund_name": proxy.fund_name,
            "etf_symbol": proxy.etf_symbol,
            "etf_name": proxy.etf_name,
            "etf_currency": info.get("currency"),
            "index_name": model.index_name,
            "etf_price": price,
            "etf_value": values["base"],
            "etf_upside_pct": (values["base"] / price - 1) * 100 if price else None,
            "forward_pe": price / base.next_year_eps if price else None,
            "implied_return": implied_return(base, model.payout, price)
            if price
            else None,
            "hedging": proxy.hedging,
            "hedging_note": proxy.hedging_note,
            "nav_date": nav_date,
            "assumptions_as_of": model.as_of.isoformat(),
            "assumptions_stale": stale,
            "assumptions_source": model.source,
            "scenarios": scenarios,
        },
    }

    # Without a close for the NAV's own date, today's price is the next best
    # match: a few days' market move, not a different valuation.
    reference = price_at_nav or price
    if not nav or not reference:
        missing = "published NAV" if not nav else f"price for {proxy.etf_symbol}"
        result["valuation_status"] = "no_model"
        result["valuation_note"] = (
            f"No {missing} is available, so the value of {proxy.etf_symbol} "
            f"cannot be carried over to {symbol.upper()}."
        )
        return result

    per_unit = {name: nav * value / reference for name, value in values.items()}
    result["average_intrinsic_value"] = per_unit["base"]
    result["margin_of_safety_pct"] = (per_unit["base"] / nav - 1) * 100
    result["range"] = {"bear": per_unit["bear"], "bull": per_unit["bull"]}
    if stale:
        result["valuation_status"] = "low_confidence"
        result["valuation_note"] = (
            f"The {model.index_name} earnings forecasts behind this value date from "
            f"{_format_day(model.as_of)} and need refreshing."
        )
    return result


def value_fund(
    symbol: str, mdp: Any, force_refresh: bool = False
) -> Optional[Dict[str, Any]]:
    """Intrinsic value of a feeder fund in the clients' usual response shape.

    None when `symbol` is not a known feeder fund.
    """
    proxy = get_fund_proxy(symbol)
    if proxy is None:
        return None
    info = _etf_info(mdp, proxy.etf_symbol, force_refresh)
    nav_date, nav = _latest_nav(symbol)
    price_at_nav = (
        _etf_price_on(mdp, proxy.etf_symbol, nav_date) if nav_date and nav else None
    )
    return _valuation(symbol, proxy, info, nav_date, nav, price_at_nav)


# ETF facts that describe the basket and are equally true of the fund holding
# it. Prices, ranges, volume and market cap are left out: they are per ETF share
# in the ETF's currency, and the page would show them as the fund's own in baht.
_SHARED_FIELDS = ("trailingPE", "priceToBook", "etf_data", "category", "beta3Year")


def fund_fundamentals(
    symbol: str, mdp: Any, force_refresh: bool = False
) -> Optional[Dict[str, Any]]:
    """The detail page's fundamentals for a feeder fund, or None if not one."""
    proxy = get_fund_proxy(symbol)
    if proxy is None:
        return None
    info = _etf_info(mdp, proxy.etf_symbol, force_refresh)
    nav_date, nav = _latest_nav(symbol)
    out: Dict[str, Any] = {
        "symbol": symbol.upper(),
        "shortName": proxy.fund_name,
        "longName": proxy.fund_name,
        "quoteType": "MUTUALFUND",
        "currency": "THB",
        "sector": "Feeder fund",
        "industry": f"Holds {proxy.etf_symbol}",
        "regularMarketPrice": nav,
        "currentPrice": nav,
        "nav_date": nav_date,
        "longBusinessSummary": (
            f"{proxy.fund_name} is a Thai feeder fund that puts nearly all its money "
            f"in the {proxy.etf_name} ({proxy.etf_symbol}). {proxy.hedging_note} "
            f"{info.get('longBusinessSummary') or ''}"
        ).strip(),
        "fund_proxy": {
            "etf_symbol": proxy.etf_symbol,
            "etf_name": proxy.etf_name,
            "hedging": proxy.hedging,
            "hedging_note": proxy.hedging_note,
        },
    }
    out.update({k: info[k] for k in _SHARED_FIELDS if info.get(k) is not None})
    # The clients key the fund layout (Holdings tab, no Financials) on this.
    out.setdefault("etf_data", {"top_holdings": [], "sector_weightings": {}})
    if info.get("netExpenseRatio") is not None:
        out["fund_proxy"]["etf_expense_ratio"] = info["netExpenseRatio"]
    return out


def review_metrics(fund_data: Dict[str, Any], valuation: Dict[str, Any]) -> dict:
    """What the AI review is told about the fund. Percentages, not fractions."""
    proxy = valuation.get("fund_proxy") or {}
    etf_data = fund_data.get("etf_data") or {}

    def pct(value: Any) -> Optional[float]:
        return round(value * 100, 2) if isinstance(value, (int, float)) else None

    return {
        "Thai fund": proxy.get("fund_name"),
        "ETF held": f"{proxy.get('etf_name')} ({proxy.get('etf_symbol')})",
        "Index": proxy.get("index_name"),
        "Currency hedging": proxy.get("hedging_note"),
        "ETF expense ratio (%)": (fund_data.get("fund_proxy") or {}).get(
            "etf_expense_ratio"
        ),
        "Trailing P/E": fund_data.get("trailingPE"),
        "Forward P/E": proxy.get("forward_pe"),
        "ETF base value vs price (%)": proxy.get("etf_upside_pct"),
        "Yearly return implied by price (%)": pct(proxy.get("implied_return")),
        "Top holdings (%)": {
            h.get("name") or h.get("symbol"): pct(h.get("percent"))
            for h in etf_data.get("top_holdings") or []
        },
        "Sector weights (%)": {
            k: pct(v) for k, v in (etf_data.get("sector_weightings") or {}).items() if v
        },
    }
