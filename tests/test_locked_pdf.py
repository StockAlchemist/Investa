"""A password-protected statement opens with its password, and only with it."""

import base64
import os
import sys

import pdfplumber
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from server import pdf_parser  # noqa: E402

PASSWORD = "01012000"

# A one-line made-up page, "UNLOCKED STATEMENT", locked with PASSWORD.
LOCKED = {
    "AES-256": (
        "JVBERi0xLjMKJeLjz9MKMSAwIG9iago8PAovUGFnZU1vZGUgL1VzZU5vbmUKL1BhZ2VzIDIgMCBS"
        "Ci9UeXBlIC9DYXRhbG9nCj4+CmVuZG9iagoyIDAgb2JqCjw8Ci9Db3VudCAxCi9LaWRzIFsgMyAw"
        "IFIgXQovVHlwZSAvUGFnZXMKPj4KZW5kb2JqCjMgMCBvYmoKPDwKL0NvbnRlbnRzIDQgMCBSCi9N"
        "ZWRpYUJveCBbIDAgMCAyMDAgODAgXQovUGFyZW50IDIgMCBSCi9SZXNvdXJjZXMgPDwKL0ZvbnQg"
        "NSAwIFIKL1Byb2NTZXQgWyAvUERGIC9UZXh0IC9JbWFnZUIgL0ltYWdlQyAvSW1hZ2VJIF0KPj4K"
        "L1JvdGF0ZSAwCi9UcmFucyA8PAo+PgovVHlwZSAvUGFnZQo+PgplbmRvYmoKNCAwIG9iago8PAov"
        "RmlsdGVyIFsgL0FTQ0lJODVEZWNvZGUgL0ZsYXRlRGVjb2RlIF0KL0xlbmd0aCAxMjgKPj4Kc3Ry"
        "ZWFtChKqDX+EHRztsQ1BYaBnSFYNU5GUVFWRCenf9v6xB1y07LxZtgvDPvBl8nRUpFP2ju0tVORJ"
        "een2ipmHrvBeM9cZYYr4bGktRemXpWemFysWZ0rVdXTW9GgPE13VQd5oipM+K8PWmRY20KDEl47e"
        "qFP2YIAEqY0cCO0u7W2Ynh07CmVuZHN0cmVhbQplbmRvYmoKNSAwIG9iago8PAovRjEgNiAwIFIK"
        "Pj4KZW5kb2JqCjYgMCBvYmoKPDwKL0Jhc2VGb250IC9IZWx2ZXRpY2EKL0VuY29kaW5nIC9XaW5B"
        "bnNpRW5jb2RpbmcKL05hbWUgL0YxCi9TdWJ0eXBlIC9UeXBlMQovVHlwZSAvRm9udAo+PgplbmRv"
        "YmoKNyAwIG9iago8PAovQXV0aG9yIDw3Yjc2NjlmZDVhYjBhMDQ4MzQ4OWUyMWNhYjA3NGJhZGI1"
        "MTE4Y2FhN2ZhM2JhMDBhNzNiNGVhZjIyNDk2MTczPgovQ3JlYXRpb25EYXRlIDw1MmZhOTEwNWU0"
        "OTY4MmY1MTM5MzZhM2NmMGVlMTg1MDQ2NDZiNTNhMGZjNTZmNWYzOTRlMjM4MTcxODI3NmE4Y2Y2"
        "YjUzNjk2ZDMzMDNlMTQ2MWJlMGQ2ODI0MWYwODA+Ci9DcmVhdG9yIDw1MWYxYjNlZjEyYjRjZmU3"
        "MmY4YjcxMTE0YjllNTM1MTIzYmZiNDczZTA5OTczMDM5MzJlOGEwYTY3NDViNzVmPgovS2V5d29y"
        "ZHMgPDFjOTNlYzBiNTA2ZWUzZTE3Y2JlYTVjNTUzNTVkYTRhY2Y5NDJjMzAyOTdhMjJiMWJkZjky"
        "NDY4MzQxNDQ5NDQ+Ci9Nb2REYXRlIDwxN2Y4MmNiZmU2ZGY0NDliZDI2ZTExOWM4NTdkYzM4NGNm"
        "MzVkNTJiNTJhYzZhNWU4MGI2M2IxMDE1YmI2YzViMTFhOGM0ZjFmM2YyNDllNmNiZjEzODAzYzY1"
        "YTkwODM+Ci9Qcm9kdWNlciA8MjU0NDZiMTU2ZDRkN2M2NDFlNTlmYzMzZDIwNjUwZWQ1NDhhYTA3"
        "Njk5NDcxOTQ3NjJiMWI2ZjZkYmU4NDM0ZWIxZDk5ZjVmNjI4MjcyODE4YmMyZDA0ZTNlNDI0MTgx"
        "NTg2YzIwYmFjZWEzZTc5MmEzYmUzYzU3ZjcxNmIzYTc+Ci9TdWJqZWN0IDw3ZTMwYjIzMWQzOGEx"
        "YTNjZjhjM2Q5MTZlZjA2ZGVlZjA1ZDhkODAxY2MzN2QzZjJjOGIyZjMwNWRhODJhMjE5PgovVGl0"
        "bGUgPDRmZWIyMDEyYzc3ODc0YWNmYjFmNWVhMWUwNzZmMTI4MDJhMmEzOTFkOGY1NmYzNDYwYjA3"
        "YzIzMGU3MjM2Yjk+Ci9UcmFwcGVkIC9GYWxzZQo+PgplbmRvYmoKOCAwIG9iago8PAovViA1Ci9S"
        "IDYKL0xlbmd0aCAyNTYKL1AgNDI5NDk2NzI5MgovRmlsdGVyIC9TdGFuZGFyZAovTyA8NTA4NzI4"
        "ODE4YWFhMTQ4NWZlNjY1YTNiODc3NTkxYzUxYzVkYmE2ZDZhMTQzNThhOTcwMmEwMmIxZDY2ZWVh"
        "MDNjNzJiNGZjOTVhNTM2OTIwNTAwYTY3MmQxMWU5M2E0PgovVSA8ODI5MWUzNjJjODY2MmQyNGYz"
        "MTQxZTQzMzM4NDA5ZGQ3NzZkZDk3Y2VhMGM3NjdjNmRhMTIzOWY4YmM0NmVhNzY1M2EzOGQzZDU0"
        "YjgwZjBmZWU2YTI3M2U1N2VlZWU0PgovQ0YgPDwKL1N0ZENGIDw8Ci9BdXRoRXZlbnQgL0RvY09w"
        "ZW4KL0NGTSAvQUVTVjMKL0xlbmd0aCAzMgo+Pgo+PgovU3RtRiAvU3RkQ0YKL1N0ckYgL1N0ZENG"
        "Ci9PRSA8NjE5YTZiMWEyZjM0YTEzMzI4ZTRiZGE4ZmNkZGRiMzBkZTYxNDY0OGVkZWRiOGM1YWUx"
        "OGEyM2EwYWU4MWQ0OT4KL1VFIDxmNmI3OTkyZGViNmU1ODU2NGRiZmU5OWMxM2M2MjgwMTQzYjFm"
        "MTY1NzYyMjM2YTEyNDYyZDBjYzQ5ZWFkMTNiPgovUGVybXMgPDU4ZmE3OTkxODBkNjU5Njc2YWNi"
        "NjE3MjczMDU0NDM3Pgo+PgplbmRvYmoKeHJlZgowIDkKMDAwMDAwMDAwMCA2NTUzNSBmIAowMDAw"
        "MDAwMDE1IDAwMDAwIG4gCjAwMDAwMDAwODMgMDAwMDAgbiAKMDAwMDAwMDE0MiAwMDAwMCBuIAow"
        "MDAwMDAwMzMwIDAwMDAwIG4gCjAwMDAwMDA1NDkgMDAwMDAgbiAKMDAwMDAwMDU4MCAwMDAwMCBu"
        "IAowMDAwMDAwNjg3IDAwMDAwIG4gCjAwMDAwMDE0NjQgMDAwMDAgbiAKdHJhaWxlcgo8PAovU2l6"
        "ZSA5Ci9Sb290IDEgMCBSCi9JbmZvIDcgMCBSCi9JRCBbIDxjYjJmMzc1OTllMDBiODcxZDk5Mzlm"
        "NTI1YmUwYzU2Mj4gPDYyMzUzMDYzMzAzOTMzNjEzNTMxNjMzODM0MzQzNDMwNjYzMzM5NjYzOTMw"
        "MzUzODM3NjU2NjYxNjM2NjY0NjE+IF0KL0VuY3J5cHQgOCAwIFIKPj4Kc3RhcnR4cmVmCjIwMTkK"
        "JSVFT0YK"
    ),
    "RC4-128": (
        "JVBERi0xLjMKJeLjz9MKMSAwIG9iago8PAovUGFnZU1vZGUgL1VzZU5vbmUKL1BhZ2VzIDIgMCBS"
        "Ci9UeXBlIC9DYXRhbG9nCj4+CmVuZG9iagoyIDAgb2JqCjw8Ci9Db3VudCAxCi9LaWRzIFsgMyAw"
        "IFIgXQovVHlwZSAvUGFnZXMKPj4KZW5kb2JqCjMgMCBvYmoKPDwKL0NvbnRlbnRzIDQgMCBSCi9N"
        "ZWRpYUJveCBbIDAgMCAyMDAgODAgXQovUGFyZW50IDIgMCBSCi9SZXNvdXJjZXMgPDwKL0ZvbnQg"
        "NSAwIFIKL1Byb2NTZXQgWyAvUERGIC9UZXh0IC9JbWFnZUIgL0ltYWdlQyAvSW1hZ2VJIF0KPj4K"
        "L1JvdGF0ZSAwCi9UcmFucyA8PAo+PgovVHlwZSAvUGFnZQo+PgplbmRvYmoKNCAwIG9iago8PAov"
        "RmlsdGVyIFsgL0FTQ0lJODVEZWNvZGUgL0ZsYXRlRGVjb2RlIF0KL0xlbmd0aCAxMTAKPj4Kc3Ry"
        "ZWFtCvKmGbwIE7bjfEFCMO3rUL2Bpg4dkssarrAYBkCpx+EfrW3gJtrchU8p5ZdgDmmDijBfmMjB"
        "YahMtSxlo1E3QTkvbQWrG1INY4ibw7osSDNRAVunWUhcrfGKl5ST6bVHkUU4BPeeNQWczdKwfjqk"
        "CmVuZHN0cmVhbQplbmRvYmoKNSAwIG9iago8PAovRjEgNiAwIFIKPj4KZW5kb2JqCjYgMCBvYmoK"
        "PDwKL0Jhc2VGb250IC9IZWx2ZXRpY2EKL0VuY29kaW5nIC9XaW5BbnNpRW5jb2RpbmcKL05hbWUg"
        "L0YxCi9TdWJ0eXBlIC9UeXBlMQovVHlwZSAvRm9udAo+PgplbmRvYmoKNyAwIG9iago8PAovQXV0"
        "aG9yIDw3NDA4YWE1MDA4OWFmY2E1ZmM+Ci9DcmVhdGlvbkRhdGUgPDUxNWNmNzBlNDNjMWEyZTJi"
        "ZGZlYTM1MDI4NDE0YjAxMDYzMGFiYzRmN2IyODI+Ci9DcmVhdG9yIDw3NDA4YWE1MDA4OWFmY2E1"
        "ZmM+Ci9LZXl3b3JkcyA8PgovTW9kRGF0ZSA8NTE1Y2Y3MGU0M2MxYTJlMmJkZmVhMzUwMjg0MTRi"
        "MDEwNjMwYWJjNGY3YjI4Mj4KL1Byb2R1Y2VyIDw0NzAzYjU1MTAzODNkZmIxZWRlN2MyMjI1ZDUz"
        "MzU1ZDRmNzJmYTkxYmVhMjg4YTgxM2I5ODVhYzM0Y2JiOTFhZjM0NzQ1Zjk+Ci9TdWJqZWN0IDw2"
        "MDA4YjY0ZTE0OTRmYWI2ZTZhMmY2PgovVGl0bGUgPDYwMDhiMTU3MDU5YmY2YjQ+Ci9UcmFwcGVk"
        "IC9GYWxzZQo+PgplbmRvYmoKOCAwIG9iago8PAovViAyCi9SIDMKL0xlbmd0aCAxMjgKL1AgNDI5"
        "NDk2NzI5MgovRmlsdGVyIC9TdGFuZGFyZAovTyA8MWIwZjUxMjAzMDRlMzU3OWZhOGE0Yjg0NWVh"
        "NmIyNzU5ZDFmNzlmM2MxMGJhYmI5N2FhNjUxZWM5ZDA5ZjEzMj4KL1UgPGE1OTMxYzRmYTkwYmQ1"
        "NzQyZmM3MDUxZDg4ZjI1NmU2MjhiZjRlNWU0ZTc1OGE0MTY0MDA0ZTU2ZmZmYTAxMDg+Cj4+CmVu"
        "ZG9iagp4cmVmCjAgOQowMDAwMDAwMDAwIDY1NTM1IGYgCjAwMDAwMDAwMTUgMDAwMDAgbiAKMDAw"
        "MDAwMDA4MyAwMDAwMCBuIAowMDAwMDAwMTQyIDAwMDAwIG4gCjAwMDAwMDAzMzAgMDAwMDAgbiAK"
        "MDAwMDAwMDUzMSAwMDAwMCBuIAowMDAwMDAwNTYyIDAwMDAwIG4gCjAwMDAwMDA2NjkgMDAwMDAg"
        "biAKMDAwMDAwMTA0NCAwMDAwMCBuIAp0cmFpbGVyCjw8Ci9TaXplIDkKL1Jvb3QgMSAwIFIKL0lu"
        "Zm8gNyAwIFIKL0lEIFsgPGNiMmYzNzU5OWUwMGI4NzFkOTkzOWY1MjViZTBjNTYyPiA8NjIzNTMw"
        "NjMzMDM5MzM2MTM1MzE2MzM4MzQzNDM0MzA2NjMzMzk2NjM5MzAzNTM4Mzc2NTY2NjE2MzY2NjQ2"
        "MT4gXQovRW5jcnlwdCA4IDAgUgo+PgpzdGFydHhyZWYKMTI1OQolJUVPRgo="
    ),
}


@pytest.fixture(params=sorted(LOCKED))
def locked(request, tmp_path):
    path = tmp_path / "statement.pdf"
    path.write_bytes(base64.b64decode(LOCKED[request.param]))
    return path


def test_the_password_opens_it_for_every_parser(locked):
    pdf_parser.unlock_pdf(str(locked), PASSWORD)
    with pdfplumber.open(locked) as pdf:
        assert pdf.pages[0].extract_text() == "UNLOCKED STATEMENT"


@pytest.mark.parametrize(
    "password, message",
    [(None, "password-protected"), ("", "password-protected"), ("x", "did not open")],
)
def test_without_the_right_password_it_is_refused(locked, password, message):
    before = locked.read_bytes()
    with pytest.raises(pdf_parser.PdfLockedError, match=message):
        pdf_parser.unlock_pdf(str(locked), password)
    assert locked.read_bytes() == before


def test_a_locked_pdf_never_reaches_the_ai_reader(locked, monkeypatch):
    from server import vision_parser

    def fail(*_):
        raise AssertionError("sent to the AI reader")

    monkeypatch.setattr(vision_parser, "parse_document_with_ai", fail)
    with pytest.raises(pdf_parser.PdfLockedError):
        pdf_parser.extract_transactions_from_file(str(locked), user_id=1)


def test_a_file_that_is_not_locked_is_left_alone(locked):
    pdf_parser.unlock_pdf(str(locked), PASSWORD)
    before = locked.read_bytes()
    pdf_parser.unlock_pdf(str(locked), "unneeded")
    assert locked.read_bytes() == before
    locked.write_bytes(b"%PDF-1.4 not really")
    pdf_parser.unlock_pdf(str(locked))
    assert locked.read_bytes() == b"%PDF-1.4 not really"
