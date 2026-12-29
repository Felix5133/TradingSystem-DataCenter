"""Bounded, local research API. One in-memory batch per call."""
from types import MappingProxyType
import weakref

import pandas as pd

from . import filings, market
from .archive import Archive
from .model import Batch, COLUMNS, PIT_TABLES, Window, _frame_digest, _issued, fingerprint, require

ADAPTERS = MappingProxyType({
    "benchmark": market.benchmark, "calendar": market.calendar,
    "shares": filings.shares, "annual": filings.annual, "quarters": filings.quarters,
    "industries": market.industries, "dividends": filings.dividends,
    "status": market.broker_status, "securities": market.security_history,
    "gap": market.tencent_gap, "boundary": market.boundary,
})

UNITS = {
    "bars": {"amount_cny": "CNY", "volume_shares": "share", "OHLC": "CNY/share",
             "pre_close": "CNY/share", "factor": "ratio"},
    "benchmark": {"close": "points"},
    "shares": {"shares": "share", "a_shares": "share"},
    "annual": {"profit": "CNY", "roe": "percent", "ocfps": "CNY/share",
               "eps": "CNY/share", "bps": "CNY/share"},
    "quarters": {"profit": "CNY YTD", "report_shares": "share", "ocfps": "CNY/share YTD",
                 "bps": "CNY/share"},
    "dividends": {"div_per_share": "CNY/original share", "transfer_per_share": "share/share",
                  "bonus_per_share": "share/share", "PRETAX_BONUS_RMB": "CNY/10 shares"},
    "gap": {"volume_shares": "share", "OHLC": "CNY/share"},
    "boundary": {"amount": "10k_CNY", "amount_cny": "CNY", "volume": "share"},
    "status": {"amount": "CNY", "preclose": "CNY/share"},
    "industries": {"industry": "SW L1 group"},
}
UNITS = MappingProxyType({kind: MappingProxyType(units) for kind, units in UNITS.items()})


def _fixture(kind):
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
        "dividends": dict(code=code, ex_date=date, available_date=date,
                          div_per_share=.1, needs_review=False),
    }
    row = rows[kind]
    if kind in PIT_TABLES:
        row.update(pit_risk=False, revision_id="fixture-v1", verified_at=date.tz_localize("UTC"))
    return pd.DataFrame([row])


def synthetic_batch(kind):
    """Only built-in fixtures can originate synthetic batches."""
    require(kind in COLUMNS, "KIND")
    return _issue(kind, Window(mode="SYNTHETIC"))


def read(kind: str, window: Window) -> Batch:
    require(kind in ADAPTERS or kind in {"bars", "changes"}, "SOURCE")
    require(type(window) is Window and window.mode == "RESEARCH", "MODE")
    return _issue(kind, window)


def _research(kind, window):
    store = Archive(window)
    if kind == "bars":
        require(len(window.years()) == 1, "PARTITION_BY_YEAR")
        frame = market.bars(store, window.years()[0])
    elif kind == "changes":
        frame = market.identity_events(window)
    else:
        frame = ADAPTERS[kind](store)
    return frame, store.trace(kind)


def _issue(kind, window):
    # This entry point takes no caller-supplied data, mode tags or evidence.
    if window.mode == "SYNTHETIC":
        frame = _fixture(kind)
        request = dict(kind=kind, start=window.start, end=window.end, mode=window.mode, version="fixture-v1")
        trace = dict(request=request, request_id=fingerprint(request), delivery=False)
    else:
        frame, trace = _research(kind, window)
        if kind in COLUMNS:
            require(bool(trace["inputs"]), "SOURCE_EVIDENCE")
    if "mode" in frame.attrs:
        require(frame.attrs["mode"] == window.mode, "MODE")
    trace["units"] = dict(UNITS.get(kind, {}))
    trace["rows"] = len(frame)
    trace["observation_time"] = "collected_at" if "collected_at" in frame and (
        frame.collected_at.notna().any()) else "unverified"
    frame.attrs.update(mode=window.mode, delivery=False)
    batch = Batch(frame, trace)
    if kind in COLUMNS:
        require(bool(trace["units"]), "SOURCE_EVIDENCE")
        key = id(frame)
        _issued[key] = (weakref.ref(frame, lambda _: _issued.pop(key, None)),
                        weakref.ref(batch), trace, fingerprint(trace), _frame_digest(frame))
    return batch
