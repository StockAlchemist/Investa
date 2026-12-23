"""Thai feeder funds valued and reviewed through the ETF they hold."""

from datetime import timedelta

import pandas as pd
import pytest

import financial_ratios
import fund_proxy as fp
from server import ai_analyzer
from server.routes import market


class FakeMdp:
    """QQQM at 250 on the NAV's date and 275 now."""

    def __init__(self, quotes=True):
        self.quotes = quotes

    def get_fundamental_data(self, symbol, force_refresh=False):
        return {
            "currency": "USD",
            "regularMarketPrice": 270.0,
            "marketCap": 1,
            "fiftyTwoWeekHigh": 314.0,
            "trailingPE": 25.0,
            "netExpenseRatio": 0.15,
            "etf_data": {
                "top_holdings": [
                    {"symbol": "AAPL", "name": "Apple Inc", "percent": 0.088}
                ],
                "sector_weightings": {"technology": 0.54, "energy": 0.0},
            },
        }

    def get_current_quotes(self, symbols, currencies, symbol_map, excluded):
        if not self.quotes:
            raise RuntimeError("offline")
        return {symbols[0]: {"price": 275.0}}, {}, {}, False, False

    def get_historical_data(self, symbols, start, end):
        frame = pd.DataFrame(
            {"price": [240.0, 250.0, 275.0]},
            index=pd.to_datetime(["2026-12-17", "2026-12-18", "2026-12-22"]),
        )
        return {symbols[0]: frame}, False


@pytest.fixture
def nav(monkeypatch):
    monkeypatch.setattr(fp, "_latest_nav", lambda symbol: ("2026-12-18", 12.0))
    monkeypatch.setattr(fp, "get_est_today", lambda: fp.INDEX_MODELS["QQQM"].as_of)


def _values(etf):
    model = fp.INDEX_MODELS[etf]
    return [fp.scenario_value(s, model.payout) for s in model.scenarios]


@pytest.mark.parametrize(
    "etf, expected",
    [
        ("QQQM", [171, 246, 329]),
        ("IVV", [537, 728, 912]),
        ("83188.HK", [29.7, 37.9, 46.4]),
        ("CQQQ", [16.6, 24.1, 34.8]),
    ],
)
def test_the_model_reproduces_the_worked_values(etf, expected):
    assert _values(etf) == pytest.approx(expected, rel=0.005)


def test_every_fund_has_a_model_with_ordered_cases():
    for proxy in fp.FUND_PROXIES.values():
        bear, base, bull = _values(proxy.etf_symbol)
        assert bear < base < bull


def test_implied_return_inverts_the_model():
    model = fp.INDEX_MODELS["QQQM"]
    base = model.scenarios[1]
    price = fp.scenario_value(base, model.payout, 0.08)
    assert fp.implied_return(base, model.payout, price) == pytest.approx(0.08)
    assert fp.implied_return(base, model.payout, 0) is None
    assert fp.implied_return(base, model.payout, 1e9) is None


def test_value_is_carried_over_at_the_navs_own_date(nav):
    out = fp.value_fund("tlusndqrmf", FakeMdp())
    etf_value = _values("QQQM")[1]
    # Against the 250 close on the NAV's date, not the 275 of today.
    assert out["average_intrinsic_value"] == pytest.approx(12.0 * etf_value / 250)
    assert out["margin_of_safety_pct"] == pytest.approx((etf_value / 250 - 1) * 100)
    assert out["current_price"] == 12.0
    assert out["valuation_status"] == "index_model"
    assert "valuation_note" not in out
    # The ETF's own figures use the live price.
    assert out["fund_proxy"]["etf_price"] == 275.0
    assert out["fund_proxy"]["etf_upside_pct"] == pytest.approx(
        (etf_value / 275 - 1) * 100
    )


def test_cached_price_is_used_when_quotes_fail(nav):
    out = fp.value_fund("TLUSNDQRMF", FakeMdp(quotes=False))
    assert out["fund_proxy"]["etf_price"] == 270.0


def test_old_forecasts_lower_the_confidence(nav, monkeypatch):
    late = fp.INDEX_MODELS["QQQM"].as_of + timedelta(
        days=fp.ASSUMPTIONS_MAX_AGE_DAYS + 1
    )
    monkeypatch.setattr(fp, "get_est_today", lambda: late)
    out = fp.value_fund("TLUSNDQRMF", FakeMdp())
    assert out["valuation_status"] == "low_confidence"
    assert "23 Dec 2026" in out["valuation_note"]
    assert out["average_intrinsic_value"] > 0


def test_no_nav_is_a_refusal_not_a_guess(monkeypatch):
    monkeypatch.setattr(fp, "_latest_nav", lambda symbol: (None, None))
    out = fp.value_fund("TLUSNDQRMF", FakeMdp())
    assert out["valuation_status"] == "no_model"
    assert out["average_intrinsic_value"] is None
    assert "No published NAV" in out["valuation_note"]


def test_other_symbols_are_not_touched():
    # The provident-fund policy has no confirmed ETF behind it.
    for symbol in ("AAPL", "QQQM", "ES-GQG", "SCBRM1", "", None):
        assert fp.get_fund_proxy(symbol) is None
        assert fp.value_fund(symbol, None) is None


def test_shared_helper_routes_funds_to_the_etf(nav):
    out = financial_ratios.get_intrinsic_value_for_symbol("TLUSNDQRMF", FakeMdp())
    assert out["fund_proxy"]["etf_symbol"] == "QQQM"


def test_fundamentals_leave_out_per_share_figures_of_the_etf(nav):
    out = fp.fund_fundamentals("TLUSNDQRMF", FakeMdp())
    assert out["currency"] == "THB"
    assert out["regularMarketPrice"] == 12.0
    assert out["etf_data"]["top_holdings"][0]["symbol"] == "AAPL"
    assert out["fund_proxy"]["etf_expense_ratio"] == 0.15
    assert "marketCap" not in out
    assert "fiftyTwoWeekHigh" not in out


@pytest.mark.parametrize("for_claude", [True, False])
def test_review_prompt_judges_the_etf(nav, for_claude):
    mdp = FakeMdp()
    fund = fp.fund_fundamentals("TLUSNDQRMF", mdp)
    metrics = fp.review_metrics(fund, fp.value_fund("TLUSNDQRMF", mdp))
    prompt = ai_analyzer.build_review_prompt(
        "TLUSNDQRMF",
        {**fund, "fund_review_metrics": metrics},
        {},
        web_access=False,
        for_claude=for_claude,
    )
    assert "Invesco NASDAQ 100 ETF (QQQM)" in prompt
    assert '"Apple Inc": 8.8' in prompt
    assert "Thai feeder mutual fund" in prompt
    assert ("moat_analysis" in prompt) is for_claude


def test_routes_serve_an_excluded_fund_and_store_its_value(nav, monkeypatch):
    """Funds sit on the user's exclusion list, which used to answer 400."""
    saved = {}
    monkeypatch.setattr(market, "get_mdp", FakeMdp)
    monkeypatch.setattr(
        market,
        "update_intrinsic_value_in_cache",
        lambda symbol, value, mos, info=None: saved.update({symbol: value}),
    )
    reviewed = {}

    def fake_review(symbol, fund_data, ratios, **kwargs):
        reviewed.update(kwargs, symbol=symbol, metrics=fund_data["fund_review_metrics"])
        return {"summary": "ok"}

    monkeypatch.setattr(market, "generate_stock_review", fake_review)
    data = (None, None, {}, {"TLUSNDQRMF"}, None, None, None, None)

    fundamentals = market.get_fundamentals_endpoint("TLUSNDQRMF", False, data)
    valuation = market.get_intrinsic_value_endpoint(
        "TLUSNDQRMF", False, data, None, None
    )
    review = market.get_stock_analysis("TLUSNDQRMF", False, data, None)

    assert fundamentals["shortName"] == "Talis US Nasdaq-100 RMF"
    assert saved["TLUSNDQRMF"] == valuation["average_intrinsic_value"]
    assert review["summary"] == "ok"
    assert review["intrinsic_value_data"]["fund_proxy"]["etf_symbol"] == "QQQM"
    assert reviewed["known_stale"] is True
    assert reviewed["metrics"]["Index"] == "Nasdaq-100"
