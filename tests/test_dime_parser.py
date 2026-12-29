"""Dime! confirmation notes. Every figure and number here is made up; only the
layout is Dime!'s own."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from server import pdf_parser  # noqa: E402
from server.pdf_parser import (  # noqa: E402
    UnsupportedDocumentError,
    parse_dime_confirmation,
)

BUY = """\
123456 15/04/2026 BUY AMZN 12.3456789 210.50 USD 2,598.77 0.00 0.00 2,598.77
[XNAS] 84,200.15 0.00 0.00 84,200.15
"""
SELL = """\
012345 15/04/2026 SEL VTI 45.6789012 230.10 USD 10,510.72 1.50 0.00 10,509.22
[ARCX] 340,547.33 48.60 0.00 340,498.73
"""


def note(rows=BUY, buy="84,200.15", sell="0.00"):
    return f"""\
Confirmation Note / Receipt / Tax Invoice สาขาที่ออกใบกำกับภาษี
Account No. 00000000000 Tax Invoice No. DIMEOS00000000000000
วันที่คำสั่งมีผล วันที่ออกใบกำกับภาษี
14/04/2026 15/04/2026
Effective Date Issue Date
Order ID Settlement Date Transaction Type Securities Unit
{rows}แผ่นที่ / Page 1 /2
รวมมูลค่าซื้อ (THB) {buy}
Total Buy
รวมมูลค่าขาย (THB) {sell}
Total Sell
Client receipt/payment by Offshore Account 00000000000
"""


def test_a_buy_is_dated_by_its_trade_date_not_its_settlement():
    assert parse_dime_confirmation(note(), user_id=1) == [
        {
            "Date": "2026-04-14",
            "Type": "Buy",
            "Symbol": "AMZN",
            "Quantity": 12.3456789,
            "Price/Share": 210.50,
            "Total Amount": 2598.77,
            "Commission": 0.0,
            "Account": "Dime!",
            "Local Currency": "USD",
            "Note": "Dime! order 123456",
            "user_id": 1,
        }
    ]


def test_two_trades_with_a_fee_and_a_chosen_account():
    buy, sell = parse_dime_confirmation(note(BUY + SELL, sell="340,547.33"), 1, "Mine")
    assert (buy["Type"], sell["Type"]) == ("Buy", "Sell")
    assert sell["Commission"] == 1.50
    assert sell["Total Amount"] == 10509.22
    assert sell["Note"].startswith("Dime! order 012345;")
    assert buy["Account"] == sell["Account"] == "Mine"


@pytest.mark.parametrize(
    "text, reason",
    [
        (note(BUY.replace("BUY", "REW")), "REW entry for AMZN"),
        (note(BUY + "999999 15/04/2026 BUY SOME OTHER SHAPE\n"), "every trade"),
        (note(rows=""), "every trade"),
        (note(buy="184,200.15"), "match its totals"),
        (note(BUY.replace("210.50", "2.10")), "add up"),
    ],
)
def test_anything_unclear_is_refused_rather_than_dropped(text, reason):
    with pytest.raises(UnsupportedDocumentError, match=reason):
        parse_dime_confirmation(text, 1)


class _Pdf:
    def __init__(self, text):
        self.pages = [self]
        self.extract_text = lambda: text

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


@pytest.mark.parametrize(
    "text, reason",
    [
        ("Offshore Securities Account Monthly Statement", "monthly statement"),
        ("Offshore Account Monthly Statement", "monthly statement"),
        (note(rows=""), "every trade"),
    ],
)
def test_a_dime_document_never_reaches_the_ai_reader(monkeypatch, text, reason):
    from server import vision_parser

    def fail(*_):
        raise AssertionError("sent to the AI reader")

    monkeypatch.setattr(vision_parser, "parse_document_with_ai", fail)
    monkeypatch.setattr(pdf_parser, "unlock_pdf", lambda *_: None)
    monkeypatch.setattr(pdf_parser.pdfplumber, "open", lambda _: _Pdf(text))
    with pytest.raises(UnsupportedDocumentError, match=reason):
        pdf_parser.extract_transactions_from_file("dime.pdf", user_id=1)
