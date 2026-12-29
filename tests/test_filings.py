import hashlib
import json
import unittest
from unittest.mock import patch

import pandas as pd

from datacenter.filings import dividends, page_set
from datacenter.model import Window, Invalid, asof, floor, projection
from datacenter.replay import synthetic_batch


def project_fixture(kind, frame):
    with patch("datacenter.replay._fixture", return_value=frame):
        return projection(kind, synthetic_batch(kind), Window(mode="SYNTHETIC"))


def page(rows, *, count=None, number=1, pages=1, report="RPT_SHAREBONUS_DET"):
    body = json.dumps({"result": dict(data=rows, count=len(rows) if count is None else count,
                                      pages=pages)})
    return json.dumps(dict(
        url="https://datacenter-web.eastmoney.com/api/data/v1/get?"
            f"reportName={report}&pageNumber={number}&filter=(EX_DIVIDEND_DATE%3E%3D'2023-01-01')"
            "(EX_DIVIDEND_DATE%3C'2024-01-01')",
        body=body, retrieved="2023-05-01T00:00:00Z",
        sha256=hashlib.sha256(body.encode()).hexdigest())).encode()


class Fixture:
    window = Window("2023-01-01", "2023-12-31", "SYNTHETIC")

    def __init__(self, **changes):
        self.row = dict(SECUCODE="300750.SZ", EX_DIVIDEND_DATE="2023-04-26",
                        NOTICE_DATE="2023-04-18", REPORT_DATE="2022-12-31",
                        PRETAX_BONUS_RMB=25.2, BONUS_RATIO=None, IT_RATIO=8,
                        BONUS_IT_RATIO=8, ASSIGN_PROGRESS="实施分配") | changes

    def manifest(self, _):
        return {"files": {"2023-001.json": "mock"}}

    def payload(self, _):
        return page([self.row])


class Pages(unittest.TestCase):
    def test_legal_empty_response(self):
        self.assertEqual(page_set([page([])], "dividends", 2023), [])

    def test_no_response(self):
        with self.assertRaisesRegex(Invalid, "NO_RESPONSE"):
            page_set([], "dividends", 2023)

    def test_truncated(self):
        for raw, expected in [(page([], count=1), "TRUNCATED"), (page([], pages=2), "PAGE_COUNT"),
                              (page([], number=2), "PAGE_NUMBER"),
                              (page([], report="MALFORMED"), "SOURCE"),
                              (page([{"EX_DIVIDEND_DATE": "2024-01-03"}]), "MISDATED_PAGE"),
                              (page([]).replace(b"count", b"total"), "HASH")]:
            with self.subTest(expected=expected), self.assertRaisesRegex(Invalid, expected):
                page_set([raw], "dividends", 2023)

    def test_f10_subsets(self):
        raw = page([], report="RPT_F10_FINANCE_MAINFINADATA").replace(
            b"EX_DIVIDEND_DATE", b"REPORT_DATE")
        with self.assertRaisesRegex(Invalid, "SUBSET"):
            page_set([raw, raw], "f10", 2023)

    def test_dividend_per_ten(self):
        x = dividends(Fixture()).iloc[0]
        self.assertEqual(x.PRETAX_BONUS_RMB, 25.2)
        self.assertAlmostEqual(x.div_per_share, 2.52)
        self.assertEqual(x.transfer_per_share, .8)
        self.assertTrue(x.needs_review)

    def test_missing_cash_is_unknown(self):
        x = dividends(Fixture(PRETAX_BONUS_RMB=None))
        self.assertTrue(x.div_per_share.isna().all())

    def test_missing_key_not_defaulted(self):
        sample = Fixture()
        del sample.row["IT_RATIO"]
        with self.assertRaisesRegex(Invalid, "DIVIDEND_COLUMNS"):
            dividends(sample)

    def test_unimplemented(self):
        with self.assertRaisesRegex(Invalid, "NOT_IMPLEMENTED"):
            dividends(Fixture(ASSIGN_PROGRESS="proposal"))

    def test_two_periods_cannot_be_silently_collapsed(self):
        frame = dividends(Fixture())
        with self.assertRaisesRegex(Invalid, "DUPLICATE"):
            project_fixture("dividends", pd.concat([frame, frame]))

    def test_complex_event_not_projected(self):
        with self.assertRaisesRegex(Invalid, "UNRESOLVED_EVENT"):
            project_fixture("dividends", dividends(Fixture()))


def filing(version="v1", period="2020-12-31", known="2022-05-01", value=1.):
    t = pd.Timestamp(known)
    return dict(code="000001", report_date=pd.Timestamp(period),
                notice_date=pd.Timestamp(period) + pd.Timedelta(days=50),
                available_date=t, update_date=t, bps=3., eps=1., profit=value, roe=7.,
                ocfps=2., revision_id=version, collected_at=pd.Timestamp("2025-05-30T00:00Z"),
                verified_at=t.tz_localize("Asia/Shanghai").tz_convert("UTC"))


class PointInTime(unittest.TestCase):
    def test_unverified_projection(self):
        with self.assertRaisesRegex(Invalid, "UNVERIFIED_PIT"):
            project_fixture("annual", pd.DataFrame([filing() | {"pit_risk": True}]))

    def test_preserve_periods_for_trailing_flows(self):
        x = pd.DataFrame([filing(), filing("new", period="2021-12-31", known="2023-05-01")])
        self.assertEqual(len(asof(x, "quarters", "2024-01-01", per_period=True)), 2)

    def test_same_day_excluded(self):
        self.assertTrue(asof(pd.DataFrame([filing()]), "annual", "2022-05-01").empty)

    def test_future_revision(self):
        x = pd.DataFrame([filing(), filing("v2", known="2024-01-03", value=99)])
        self.assertEqual(asof(x, "annual", "2024-01-03").profit.item(), 1)
        self.assertEqual(asof(x, "annual", "2024-01-04").profit.item(), 99)

    def test_old_restated_period_not_latest(self):
        x = pd.DataFrame([filing("v2", known="2024-01-03", value=99),
                          filing("v3", period="2021-12-31", known="2023-05-01", value=2)])
        self.assertEqual(asof(x, "annual", "2024-04-01").profit.item(), 2)

    def test_no_proof_uses_collection(self):
        x = pd.DataFrame([filing()])
        x["verified_at"] = x.verified_at.where(x.profit.isna())
        self.assertTrue(asof(x, "annual", "2025-05-30").empty)
        self.assertEqual(len(asof(x, "annual", "2025-05-31")), 1)

    def test_shanghai_day(self):
        x = pd.DataFrame([filing()])
        x["verified_at"] = pd.Timestamp("2023-03-01T16:10Z")
        self.assertTrue(asof(x, "annual", "2023-03-02").empty)

    def test_ambiguous_revision(self):
        with self.assertRaisesRegex(Invalid, "AMBIGUOUS"):
            asof(pd.DataFrame([filing(), filing("v2")]), "annual", "2023-04-30")

    def test_unzoned_proof(self):
        x = pd.DataFrame([filing()])
        x["verified_at"] = x.verified_at.dt.tz_localize(None)
        with self.assertRaisesRegex(Invalid, "TIMEZONE"):
            asof(x, "annual", "2025-01-01")

    def test_share_change_waits_for_notice(self):
        x = pd.DataFrame([filing()]).rename(columns={"report_date": "end_date"})
        x["notice_date"] = pd.Timestamp("2023-04-01")
        self.assertTrue(asof(x, "shares", "2023-04-01").empty)
        self.assertEqual(len(asof(x, "shares", "2023-04-02")), 1)

    def test_quarter_floors(self):
        dates = pd.Series(pd.to_datetime(["2020-03-31", "2020-06-30", "2020-09-30", "2020-12-31"]))
        self.assertEqual(list(floor(dates, "quarters").dt.strftime("%Y-%m-%d")),
                         ["2021-04-30", "2021-08-31", "2021-10-31", "2022-05-01"])

    def test_annual_floor(self):
        with self.assertRaisesRegex(Invalid, "EMBARGO"):
            project_fixture("annual", pd.DataFrame([filing(known="2021-05-01") | {"pit_risk": False}]))

    def test_quarter_missing_shares(self):
        with self.assertRaisesRegex(Invalid, "INCOMPLETE"):
            project_fixture("quarters", pd.DataFrame([filing() | {"report_shares": None, "pit_risk": False}]))
