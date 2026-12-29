"""Offline summaries only. No input path, endpoint, remote mode or delivery option."""
import argparse
from datetime import datetime, timezone
import json
import sys

import pandas as pd

from .archive import Archive
from .audit import replay
from .governance import verify
from .model import Invalid, Window, fingerprint, projection
from .replay import ADAPTERS, read


def synthetic():
    w = Window(mode="SYNTHETIC")
    date = pd.Timestamp("2024-03-01")
    code = "000001"
    report = dict(code=code, available_date=date, report_date=pd.Timestamp("2021-12-31"),
                  bps=1., profit=200., ocfps=0.25)
    rows = {
        "bars": dict(date=date, code=code, open=10., high=12., low=9., close=11.,
                     amount=10000., factor=1., pre_close=10., st=False, tradable=True, delisted=False),
        "benchmark": dict(date=date, close=100.),
        "annual": dict(**report, roe=8., eps=.5),
        "quarters": dict(**report, report_shares=1000),
        "industries": dict(code=code, available_date=date, industry="synthetic"),
        "shares": dict(code=code, available_date=date, end_date=date, shares=1000),
        "dividends": dict(code=code, ex_date=date, div_per_share=.1),
    }
    tables = {kind: list(projection(kind, pd.DataFrame([row]), w)) for kind, row in rows.items()}
    return dict(mode=w.mode, tables=tables, delivery=False)


def summary(kind, window):
    if kind == "bars":
        store = Archive(window)
        counts = {}
        for year in window.years():
            portion = Window(max(window.start, f"{year}-01-01"), min(window.end, f"{year}-12-31"))
            batch = read(kind, portion)
            frame = batch.frame
            store.evidence.update(batch.trace["inputs"])
            counts[str(year)] = dict(rows=len(frame), missing=int(frame.missing_ohlcv.sum()))
        trace = store.trace(kind)
    else:
        batch = read(kind, window)
        frame, trace = batch.frame, batch.trace
        counts = dict(rows=len(frame))
        if "pit_risk" in frame:
            counts["pit_risk"] = int(frame.pit_risk.sum())
    trace["files"] = len(trace.pop("inputs"))
    return dict(counts=counts, trace=trace)


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ["synthetic", "audit", "governance"]:
        sub.add_parser(name)
    reader = sub.add_parser("summary", allow_abbrev=False)
    reader.add_argument("kind", choices=["bars", "changes", *ADAPTERS])
    reader.add_argument("--start", required=True)
    reader.add_argument("--end", required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "synthetic":
            payload = synthetic()
        elif args.action == "audit":
            payload = replay()
        elif args.action == "governance":
            payload = verify()
        else:
            payload = summary(args.kind, Window(args.start, args.end))
        print(json.dumps(dict(result=payload, digest=fingerprint(payload)),
                         sort_keys=True, allow_nan=False))
        state = "OK"
    except Exception as exc:
        state = str(exc) if isinstance(exc, Invalid) else type(exc).__name__
    print(json.dumps(dict(action=args.action, state=state, delivery=False,
                          utc=datetime.now(timezone.utc).isoformat())), file=sys.stderr)
    return 0 if state == "OK" else 2


if __name__ == "__main__":
    raise SystemExit(main())
