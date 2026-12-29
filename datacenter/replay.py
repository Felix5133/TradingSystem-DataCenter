"""Bounded, local research API. One in-memory batch per call."""
from dataclasses import dataclass

import pandas as pd

from . import filings, market
from .archive import Archive
from .model import Window, require

ADAPTERS = {
    "benchmark": market.benchmark, "calendar": market.calendar,
    "shares": filings.shares, "annual": filings.annual, "quarters": filings.quarters,
    "industries": market.industries, "dividends": filings.dividends,
    "status": market.broker_status, "securities": market.security_history,
    "gap": market.tencent_gap, "boundary": market.boundary,
}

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
}


@dataclass(frozen=True)
class Batch:
    frame: pd.DataFrame
    trace: dict


def read(kind: str, window: Window) -> Batch:
    require(kind in ADAPTERS or kind in {"bars", "changes"}, "SOURCE")
    store = Archive(window)
    if kind == "bars":
        require(len(window.years()) == 1, "PARTITION_BY_YEAR")
        frame = market.bars(store, window.years()[0])
    elif kind == "changes":
        frame = market.identity_events(window)
    else:
        frame = ADAPTERS[kind](store)
    trace = store.trace(kind)
    trace["units"] = dict(UNITS.get(kind, {}))
    trace["rows"] = len(frame)
    trace["observation_time"] = "collected_at" if "collected_at" in frame and (
        frame.collected_at.notna().any()) else "unverified"
    frame.attrs.update(mode=window.mode, delivery=False)
    return Batch(frame, trace)
