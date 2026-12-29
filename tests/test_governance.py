import unittest
import gc
import weakref
from unittest.mock import patch

import pandas as pd

from datacenter.model import Invalid, Window, projection
from datacenter.replay import Batch, synthetic_batch


class EvidenceTests(unittest.TestCase):
    def test_missing_pit(self):
        x = pd.DataFrame([dict(code="000001", industry="example",
                               available_date=pd.Timestamp("2024-01-01"))])
        x.attrs["mode"] = "RESEARCH"
        with self.assertRaises(Invalid):
            projection("industries", x, Window())

    def test_review_required(self):
        w = Window(mode="SYNTHETIC")
        for flag in (None, pd.NA, 0):
            with self.subTest(flag=flag):
                x = pd.DataFrame([dict(code="000001", ex_date=pd.Timestamp("2024-01-01"),
                                       div_per_share=.1, pit_risk=False)])
                x.attrs["mode"] = w.mode
                if flag is not None:
                    x["needs_review"] = flag
                with self.assertRaises(Invalid):
                    projection("dividends", x, w)

    def test_missing_or_forged_mode(self):
        for mode in (None, "SYNTHETIC"):
            with self.subTest(mode=mode):
                x = pd.DataFrame([dict(date=pd.Timestamp("2024-01-02"), close=100.)])
                if mode:
                    x.attrs["mode"] = mode
                with self.assertRaises(Invalid):
                    projection("benchmark", x, Window(mode="SYNTHETIC"))


class BatchTests(unittest.TestCase):
    window = Window(mode="SYNTHETIC")

    def test_pit_evidence_is_required_at_ingress(self):
        for kind in ("annual", "quarters", "shares", "industries", "dividends"):
            for flag in (None, pd.NA, True, 0, "False", 0.0):
                with self.subTest(kind=kind, flag=flag):
                    x = synthetic_batch(kind).frame.drop(columns="pit_risk")
                    if flag is not None:
                        x["pit_risk"] = flag
                    with patch("datacenter.replay._fixture", return_value=x):
                        batch = synthetic_batch(kind)
                    with self.assertRaisesRegex(Invalid, "UNVERIFIED_PIT"):
                        projection(kind, batch, self.window)

    def test_review_evidence_is_required_at_ingress(self):
        frame = synthetic_batch("dividends").frame
        x = pd.concat([frame, frame.assign(code="600000")], ignore_index=True)
        for flags in (None, [False, True], pd.array([False, pd.NA], dtype="boolean"),
                      [0, 0], [False, None], ["False", "False"]):
            with self.subTest(flags=flags):
                raw = x.drop(columns="needs_review") if flags is None else x.assign(needs_review=flags)
                with patch("datacenter.replay._fixture", return_value=raw):
                    batch = synthetic_batch("dividends")
                with self.assertRaisesRegex(Invalid, "UNRESOLVED_EVENT"):
                    projection("dividends", batch, self.window)

    def test_nullable_explicit_false(self):
        x = synthetic_batch("dividends").frame.astype({"needs_review": "boolean", "pit_risk": "boolean"})
        with patch("datacenter.replay._fixture", return_value=x):
            batch = synthetic_batch("dividends")
        view = projection("dividends", batch, self.window)
        self.assertEqual(list(view), ["code", "ex_date", "div_per_share"])
        self.assertFalse(view.attrs["delivery"])
        with self.assertRaisesRegex(Invalid, "UNTRUSTED_SOURCE"):
            projection("dividends", view, self.window)

    def test_false_flag_is_not_version_evidence(self):
        x = synthetic_batch("annual").frame
        for raw in (x.drop(columns="revision_id"), x.assign(revision_id=" "),
                    x.drop(columns="verified_at"), x.assign(verified_at=pd.NaT),
                    x.assign(verified_at=pd.Timestamp("2024-03-02T00:00Z"))):
            with self.subTest(columns=list(raw)):
                with patch("datacenter.replay._fixture", return_value=raw):
                    batch = synthetic_batch("annual")
                with self.assertRaisesRegex(Invalid, "PIT_EVIDENCE"):
                    projection("annual", batch, self.window)

    def test_copied_attributes_and_manual_batch_are_not_provenance(self):
        batch = synthetic_batch("benchmark")
        for copy in (batch.frame.copy(), Batch(batch.frame, batch.trace),
                     Batch(batch.frame.copy(), batch.trace.copy())):
            with self.assertRaisesRegex(Invalid, "UNTRUSTED"):
                projection("benchmark", copy, self.window)

    def test_relabelled_or_lost_mode(self):
        batch = synthetic_batch("benchmark")
        del batch.frame.attrs["mode"]
        with self.assertRaisesRegex(Invalid, "MODE"):
            projection("benchmark", batch, self.window)
        batch.frame.attrs["mode"] = "RESEARCH"
        with self.assertRaisesRegex(Invalid, "MODE"):
            projection("benchmark", batch.frame, Window())

    def test_modified_trace_and_data(self):
        for name in ("request", "units"):
            batch = synthetic_batch("annual")
            batch.trace[name].clear()
            with self.assertRaisesRegex(Invalid, "TRACE_DRIFT"):
                projection("annual", batch, self.window)
        for column in ("revision_id", "verified_at", "profit"):
            batch = synthetic_batch("annual")
            batch.frame.drop(columns=column, inplace=True)
            with self.assertRaisesRegex(Invalid, "FRAME_DRIFT|COLUMNS"):
                projection("annual", batch, self.window)
        batch = synthetic_batch("benchmark")
        batch.frame.loc[0, "close"] += 1
        with self.assertRaisesRegex(Invalid, "FRAME_DRIFT"):
            projection("benchmark", batch, self.window)

    def test_kind_window_and_cross_mode(self):
        batch = synthetic_batch("annual")
        with self.assertRaisesRegex(Invalid, "REQUEST"):
            projection("shares", batch, self.window)
        with self.assertRaisesRegex(Invalid, "REQUEST"):
            projection("annual", batch, Window(start="2021-01-01", mode="SYNTHETIC"))
        with self.assertRaisesRegex(Invalid, "MODE"):
            projection("annual", batch, Window())

    def test_frame_compatibility_without_retaining_history(self):
        frame = synthetic_batch("annual").frame
        self.assertEqual(len(projection("annual", frame, self.window)), 1)
        reference = weakref.ref(frame)
        del frame
        gc.collect()
        self.assertIsNone(reference())
