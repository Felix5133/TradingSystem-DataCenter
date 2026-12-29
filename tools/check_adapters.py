"""Opt-in tests against the local, previously seen archive. No network fallback."""
import unittest
from unittest.mock import patch

from datacenter.model import Invalid, Window, asof, projection
from datacenter.replay import read


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        guard = patch("socket.socket.connect", side_effect=AssertionError("network"))
        guard.start()
        self.addCleanup(guard.stop)

    def test_market(self):
        w = Window("2024-06-03", "2024-06-28")
        batch = read("bars", w)
        x = batch.frame
        self.assertEqual(batch.trace["units"]["amount_cny"], "CNY")
        self.assertFalse(batch.trace["delivery"])
        self.assertTrue(x.st.any() and x.delisted.any())
        self.assertTrue(x.code.str.startswith("688").any())
        self.assertTrue(x.code.str.startswith("600").any())
        self.assertTrue(x.missing_ohlcv.any())
        self.assertEqual(set(x.date), set(read("calendar", w).frame.date))
        self.assertEqual(set(x.date), set(read("benchmark", w).frame.date))
        self.assertTrue(w.contains(x.date).all())
        with self.assertRaisesRegex(Invalid, "MODE"):
            projection("bars", x, Window(mode="SYNTHETIC"))

    def test_status(self):
        x = read("status", Window()).frame
        self.assertTrue(x.suspended.any() and x.st.any())
        self.assertEqual(len(x), 138372)
        self.assertTrue(read("status", Window(end="2020-12-31")).frame.empty)

    def test_security_history(self):
        x = read("securities", Window()).frame
        self.assertEqual(x.out_date.notna().sum(), 206)
        self.assertEqual(len(read("changes", Window()).frame), 1)

    def test_industries(self):
        x = read("industries", Window()).frame
        self.assertEqual(x.available_date.nunique(), 72)
        self.assertEqual(x.industry.nunique(), 20)
        self.assertTrue(x.pit_risk.all())

    def test_disclosures(self):
        w = Window("2022-01-01", "2022-12-31")
        for kind in ["annual", "shares", "quarters"]:
            with self.subTest(kind=kind):
                batch = read(kind, w)
                x = batch.frame
                self.assertTrue(len(x) and x.pit_risk.all())
                self.assertTrue(batch.trace["inputs"])
                if kind == "quarters":
                    with self.assertRaisesRegex(Invalid, "PIT_MISSING"):
                        asof(x, kind, "2025-12-31")
                else:
                    self.assertTrue(asof(x, kind, "2025-12-31").empty)

    def test_cash(self):
        w = Window("2025-07-29", "2025-07-29")
        x = read("dividends", w).frame
        event = x[x.code.eq("002594")].iloc[0]
        self.assertAlmostEqual(event.div_per_share, 3.974)
        self.assertEqual((event.bonus_per_share, event.transfer_per_share), (.8, 1.2))
        self.assertTrue(event.needs_review)

    def test_separate_supplements(self):
        w = Window("2024-06-03", "2024-06-28")
        gap = read("gap", w).frame
        boundary = read("boundary", w).frame
        self.assertTrue(len(gap) and len(boundary))
        self.assertTrue((gap.volume_shares[gap.volume_rounded] ==
                         gap.volume_raw[gap.volume_rounded]*100).all())
        self.assertTrue((boundary.amount_cny == boundary.amount * 10000).all())

    def test_pinned_input_rejects_drift(self):
        with patch("datacenter.archive.check_bytes", side_effect=Invalid("HASH")):
            with self.assertRaisesRegex(Invalid, "HASH"):
                read("calendar", Window())


if __name__ == "__main__":
    unittest.main()
