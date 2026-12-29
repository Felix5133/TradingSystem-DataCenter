import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from datacenter.__main__ import main, synthetic
from datacenter.archive import Archive, check_bytes, checked_path, decode
from datacenter.market import calendar, identity_events, industry_members, security_history
from datacenter.model import COLUMNS, Invalid, Window, band, money, projection, quantity
from datacenter.replay import synthetic_batch


class BoundaryTests(unittest.TestCase):
    def test_no_sealed_mode(self):
        with self.assertRaisesRegex(Invalid, "MODE"):
            Window(mode="SEALED")

    def test_no_synthetic_archive(self):
        with patch("datacenter.archive.checked_path") as read:
            with self.assertRaisesRegex(Invalid, "MODE"):
                Archive(Window(mode="SYNTHETIC"))
            read.assert_not_called()

    def test_invalid_dates_before_io(self):
        for start, end in [("2019-12-31", "2020-01-01"), ("2020-02-30", "2020-05-01"),
                           ("2024-01-01", "2023-01-01"), ("2025-01-01", "2026-01-01")]:
            with self.subTest(start=start), patch("datacenter.archive.checked_path") as read:
                err = io.StringIO()
                with redirect_stderr(err), redirect_stdout(io.StringIO()):
                    self.assertEqual(main(["summary", "calendar", "--start", start, "--end", end]), 2)
                read.assert_not_called()
                self.assertNotIn("Traceback", err.getvalue())

    def test_synthetic_offline(self):
        with patch("socket.socket.connect", side_effect=AssertionError), patch(
                "datacenter.archive.checked_path", side_effect=AssertionError):
            result = synthetic()
        self.assertEqual(result["mode"], "SYNTHETIC")
        self.assertFalse(result["delivery"])
        self.assertEqual(set(result["tables"]), {"bars", "annual", "quarters", "shares",
                                                  "dividends", "benchmark", "industries"})
        self.assertEqual(len(result["tables"]["bars"]), 12)

    def test_duplicate_json_rejected(self):
        with self.assertRaisesRegex(Invalid, "DUPLICATE"):
            decode('{"a":1,"a":2}')

    def test_tamper(self):
        with self.assertRaisesRegex(Invalid, "HASH"):
            check_bytes(b"modified", "0"*64)

    def test_hard_link_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp).resolve()
            f = parent / "a"
            f.write_bytes(b"test")
            (parent / "alias").hardlink_to(f)
            with self.assertRaisesRegex(Invalid, "PATH"):
                checked_path(f)

    def test_parent_path_rejected(self):
        with self.assertRaisesRegex(Invalid, "PATH"):
            checked_path(Path.cwd() / ".." / "example")

    def test_source_allowlist(self):
        fake = Archive.__new__(Archive)
        for key in ["../market", "http://invalid", "daily/2026.parquet",
                    "extension/2026.parquet", "quarter_seed/quarter.parquet"]:
            with self.assertRaisesRegex(Invalid, "UNREGISTERED"):
                fake.payload(key)

    def test_synthetic_summary_no_profile(self):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(io.StringIO()):
            self.assertEqual(main(["synthetic"]), 0)
        self.assertEqual(json.loads(output.getvalue())["result"]["mode"], "SYNTHETIC")

    def test_no_path_override(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["audit", "--path", "other"])

    def test_zip_truncation(self):
        with self.assertRaisesRegex(Invalid, "ZIP"):
            industry_members(b"PK")

    def test_identity_effective_date(self):
        self.assertTrue(identity_events(Window(end="2025-02-16")).empty)
        change = identity_events(Window(start="2025-02-17")).iloc[0]
        self.assertEqual((change.old_code, change.new_code), ("300114", "302132"))

    def test_delisting_not_visible_early(self):
        class Sample:
            window = Window(end="2023-01-01")

            def payload(self, _):
                return pd.DataFrame([dict(stock_code="000001", exchange="sz",
                                          ipo_date="2020-04-01", out_date="2024-02-08")]).to_parquet()

        self.assertTrue(security_history(Sample()).out_date.isna().all())

    def test_calendar_weekend(self):
        class Sample:
            window = Window()

            def table(self, _):
                return pd.DataFrame({"date": [pd.Timestamp("2024-01-06")], "close": [100.]})

        with self.assertRaisesRegex(Invalid, "WEEKEND"):
            calendar(Sample())


class UnitTests(unittest.TestCase):
    def test_counts(self):
        for asset, code, unit, count in [("stock", "600519", "lot", 200),
                                         ("stock", "688001", "share", 2),
                                         ("stock", "689009", "share", 2),
                                         ("etf", "588000", "lot", 200)]:
            with self.subTest(code=code):
                self.assertEqual(quantity(2, provider="tencent_day", asset=asset, code=code,
                                          unit=unit), (count, unit == "lot"))

    def test_wrong_unit(self):
        with self.assertRaisesRegex(Invalid, "VOLUME_UNIT"):
            quantity(2, provider="tencent_day", asset="stock", code="688001", unit="lot")

    def test_amount(self):
        self.assertEqual(money(pd.Series([1.5]), "boundary", "10k_CNY")[0], 15000)
        with self.assertRaisesRegex(Invalid, "AMOUNT_UNIT"):
            money(pd.Series([1.5]), "boundary", "CNY")

    def test_cap_boundaries(self):
        values = pd.Series([19.9, 20., 50., 100., 200., 500.])
        result = band(values, pd.Series([100_000_000]*6))
        self.assertTrue(pd.isna(result[0]) and pd.isna(result[5]))
        self.assertEqual(list(result[1:5]), ["20-50", "50-100", "100-200", "200-500"])


class ContractTests(unittest.TestCase):
    def project_fixture(self, kind, frame):
        frame = frame.assign(revision_id="test-version", verified_at=pd.Timestamp("2020-01-01T00:00Z"))
        if kind == "dividends" and "ex_date" in frame:
            frame["available_date"] = frame.ex_date
        with patch("datacenter.replay._fixture", return_value=frame):
            return projection(kind, synthetic_batch(kind), Window(mode="SYNTHETIC"))

    def test_inactive_delisting_without_prices(self):
        row = dict.fromkeys(COLUMNS["bars"].split(), float("nan"))
        row.update(code="600000", date=pd.Timestamp("2024-02-08"),
                   tradable=False, delisted=True, st=False)
        result = self.project_fixture("bars", pd.DataFrame([row]))
        self.assertEqual(len(result), 1)

    def check_bad(self, kind, row, code):
        with self.assertRaisesRegex(Invalid, code):
            self.project_fixture(kind, pd.DataFrame([dict(pit_risk=False, needs_review=False) | row]))

    def test_missing_required_column(self):
        for kind in COLUMNS:
            with self.subTest(kind=kind):
                self.check_bad(kind, {}, "COLUMNS")

    def test_bar_exclusions(self):
        row = dict(code="600000", date=pd.Timestamp("2023-01-03"), open=10., high=11., low=9.,
                   close=10., factor=1., amount=100., pre_close=10.,
                   tradable=True, st=False, delisted=False)
        for patch_row, code in [({"high": 8.}, "OHLC"), ({"amount": 0.}, "PRICE"),
                                ({"factor": float("inf")}, "PRICE"), ({"st": 0}, "FLAG"),
                                ({"delisted": True}, "DELISTED"), ({"pre_close": None}, "INCOMPLETE")]:
            self.check_bad("bars", row | patch_row, code)

    def test_industry_duplicate(self):
        frame = pd.DataFrame([dict(code="000001", available_date=pd.Timestamp("2021-01-01"),
                                   industry="example")]*2)
        with self.assertRaisesRegex(Invalid, "DUPLICATE"):
            self.project_fixture("industries", frame.assign(pit_risk=False))

    def test_benchmark_nonpositive(self):
        self.check_bad("benchmark", dict(date=pd.Timestamp("2023-01-03"), close=-1), "PRICE")

    def test_no_negative_dividend(self):
        self.check_bad("dividends", dict(code="000001", ex_date=pd.Timestamp("2024-01-01"),
                                         div_per_share=-1), "DIVIDEND")

    def test_no_premature_share_count(self):
        self.check_bad("shares", dict(code="000001", end_date=pd.Timestamp("2023-01-02"),
                                      available_date=pd.Timestamp("2023-01-01"), shares=1), "SHARES")
