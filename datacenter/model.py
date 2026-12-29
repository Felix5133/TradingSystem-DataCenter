"""D1 in-memory contracts and deterministic checks."""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from hashlib import sha256
import json
import re

import numpy as np
import pandas as pd


class Invalid(ValueError):
    """Stable error codes, without paths, credentials or response bodies."""


def require(condition, code):
    if not condition:
        raise Invalid(code)


def fingerprint(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Window:
    start: str = "2020-01-01"
    end: str = "2025-12-31"
    mode: str = "RESEARCH"

    def __post_init__(self):
        require(self.mode in ("RESEARCH", "SYNTHETIC"), "MODE")
        for value in (self.start, self.end):
            require(type(value) is str and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value), "DATE")
            try:
                date.fromisoformat(value)
            except ValueError as exc:
                raise Invalid("DATE") from exc
        require("2020-01-01" <= self.start <= self.end <= "2025-12-31", "WINDOW")

    def contains(self, dates):
        return dates.between(pd.Timestamp(self.start), pd.Timestamp(self.end))

    def years(self):
        return range(int(self.start[:4]), int(self.end[:4]) + 1)


def validate_keys(frame, keys, window, day):
    require(set(keys + [day]) <= set(frame.columns), "COLUMNS")
    require(not frame[keys].isna().any().any(), "NULL_KEY")
    require(not frame.duplicated(keys).any(), "DUPLICATE")
    require(window.contains(frame[day]).all(), "WINDOW")
    require(frame[day].eq(frame[day].dt.normalize()).all(), "TIME")
    if "code" in keys:
        require(frame.code.str.fullmatch(r"[036]\d{5}").all(), "IDENTITY")
    return frame


def quantity(value, *, provider, asset, code, unit):
    """Return standardized count and whether the original reported rounded lots."""
    require(asset in {"stock", "etf"} and re.fullmatch(r"\d{6}", code), "IDENTITY")
    if provider == "tencent_day":
        lots = asset == "etf" or not code.startswith(("688", "689"))
    else:
        require(provider in {"local_daily", "boundary", "ths_day"}, "SOURCE")
        lots = False
    expected = "lot" if lots else ("share" if asset == "stock" else "fund_unit")
    require(unit == expected, "VOLUME_UNIT")
    number = Decimal(str(value))
    require(number.is_finite() and number >= 0, "VOLUME")
    count = number * (100 if lots else 1)
    require(count == count.to_integral_value(), "FRACTION")
    return int(count), lots


def money(values, provider, unit):
    units = {"local_daily": "CNY", "baostock": "CNY", "boundary": "10k_CNY",
             "tencent_day": "10k_CNY", "ths_day": "CNY"}
    require(provider in units and units[provider] == unit, "AMOUNT_UNIT")
    require(np.isfinite(values).all() and (values >= 0).all(), "AMOUNT")
    return values * (10000 if unit == "10k_CNY" else 1)


def band(close, total_shares):
    require(np.isfinite(close).all() and np.isfinite(total_shares).all()
            and (close > 0).all() and (total_shares > 0).all(), "MARKET_CAP")
    return pd.cut(close * total_shares / 1e8, [20, 50, 100, 200, 500], right=False,
                  labels=["20-50", "50-100", "100-200", "200-500"])


COLUMNS = {
    "bars": "date code open high low close amount factor pre_close tradable st delisted",
    "benchmark": "date close",
    "shares": "code end_date available_date shares",
    "annual": "code report_date available_date roe ocfps eps bps profit",
    "quarters": "code report_date available_date profit ocfps bps report_shares",
    "industries": "code available_date industry",
    "dividends": "code ex_date div_per_share",
}

PIT_TABLES = {"shares", "annual", "quarters", "industries", "dividends"}


@dataclass(frozen=True)
class Batch:
    frame: pd.DataFrame
    trace: dict


def _frame_digest(frame):
    schema = [(key, str(dtype)) for key, dtype in frame.dtypes.items()]
    rows = pd.util.hash_pandas_object(frame, index=True)
    return fingerprint([schema, sha256(rows.to_numpy().tobytes()).hexdigest()])


# The registration belongs to the exact live frame, never to copyable pandas attrs.
_issued = {}


def _original(kind, source, window):
    frame = source.frame if type(source) is Batch else source
    require(type(frame) is pd.DataFrame and type(window) is Window, "SOURCE")
    mode = frame.attrs.get("mode")
    require(type(mode) is str and mode == window.mode, "MODE")
    record = _issued.get(id(frame))
    require(record is not None and record[0]() is frame, "UNTRUSTED_SOURCE")
    _, owner, trace, trace_digest, frame_digest = record
    require(source is frame or owner() is source, "UNTRUSTED_BATCH")
    try:
        unchanged = fingerprint(trace) == trace_digest
    except (ValueError, TypeError) as exc:
        raise Invalid("TRACE_DRIFT") from exc
    require(unchanged, "TRACE_DRIFT")
    request = trace["request"]
    require(request["mode"] == mode and frame.attrs.get("delivery") is False, "MODE")
    require(request["kind"] == kind and request["start"] == window.start
            and request["end"] == window.end, "REQUEST")
    require(frame.columns.is_unique, "COLUMNS")
    require(set(COLUMNS[kind].split()) <= set(frame), "COLUMNS")
    if kind == "dividends":
        validate_keys(frame, ["code", "ex_date"], window, "ex_date")
        _explicit_false(frame, "needs_review", "UNRESOLVED_EVENT")
    if kind in PIT_TABLES or "pit_risk" in frame:
        _explicit_false(frame, "pit_risk", "UNVERIFIED_PIT")
    require(_frame_digest(frame) == frame_digest, "FRAME_DRIFT")
    if kind in PIT_TABLES:
        _version_evidence(frame, kind)
    return frame


def _explicit_false(frame, name, error):
    require(name in frame, error)
    flags = frame[name]
    require(flags.dtype in (np.dtype(bool), pd.BooleanDtype()) and
            not flags.isna().any() and flags.eq(False).all(), error)


def _version_evidence(frame, kind):
    require({"revision_id", "verified_at", "available_date"} <= set(frame), "PIT_EVIDENCE")
    require(frame.revision_id.map(lambda value: isinstance(value, str) and bool(value.strip())).all(),
            "PIT_EVIDENCE")
    stamp = frame.verified_at
    require(isinstance(stamp.dtype, pd.DatetimeTZDtype) and stamp.notna().all(),
            "PIT_EVIDENCE")
    proof_day = stamp.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize()
    require((proof_day <= frame.available_date).all(), "PIT_EVIDENCE")
    if kind == "dividends":
        require((frame.available_date <= frame.ex_date).all(), "PIT_EVIDENCE")


def floor(period, kind):
    require(period.dt.is_quarter_end.all(), "PERIOD")
    if kind == "annual":
        require(period.dt.is_year_end.all(), "ANNUAL_PERIOD")
    return pd.to_datetime(dict(year=period.dt.year + 1 + period.dt.is_year_end.astype(int),
                               month=period.dt.quarter.map({1: 4, 2: 8, 3: 10, 4: 5}),
                               day=period.dt.quarter.map({1: 30, 2: 31, 3: 31, 4: 1})))


def asof(frame, kind, decision, *, per_period=False):
    """Use only versions known before decision. Retain all periods for TTM if requested."""
    require(kind in ("annual", "quarters", "shares"), "KIND")
    Window(decision, decision)
    period = "end_date" if kind == "shares" else "report_date"
    required = {period, "notice_date", "available_date", "code", "revision_id",
                "collected_at", "verified_at", "update_date"}
    require(required <= set(frame), "PIT_COLUMNS")
    x = frame.copy()
    for name in ("verified_at", "collected_at"):
        require(isinstance(x[name].dtype, pd.DatetimeTZDtype), "TIMEZONE")
    # verified_at is independent evidence for this exact version. Without it
    # the earliest provable observation is the local capture, never the period.
    proof = x.verified_at.fillna(x.collected_at)
    x["proof_day"] = proof.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize()
    times = [period, "notice_date", "available_date", "update_date", "proof_day"]
    if "entry_date" in x:
        times.append("entry_date")
    require(not x[["code", period, "notice_date", "available_date",
                   "revision_id", "proof_day"]].isna().any().any(), "PIT_MISSING")
    if kind != "shares":
        require((x.notice_date > x[period]).all(), "PREMATURE")
        x["embargo"] = floor(x[period], kind)
        times.append("embargo")
    x["available_date"] = x[times].max(axis=1)
    x = x[x.available_date < pd.Timestamp(decision)]
    require(not x.duplicated(["code", period, "revision_id"]).any(), "REVISION")
    require(not x.duplicated(["code", period, "available_date"]).any(), "AMBIGUOUS")
    keys = ["code", period] if per_period else ["code"]
    return x.sort_values(["code", period, "available_date"]).drop_duplicates(keys, keep="last")


def validate_benchmark(frame, window):
    require(frame.date.is_monotonic_increasing, "INDEX_ORDER")
    validate_keys(frame, ["date"], window, "date")
    require(np.isfinite(frame.close).all() and (frame.close > 0).all(), "PRICE")


def projection(kind, frame, window):
    """Compatibility view only. Never creates delivery files or authorizes use."""
    require(kind in COLUMNS, "KIND")
    frame = _original(kind, frame, window)
    names = COLUMNS[kind].split()
    x = frame[names].copy()
    if kind != "bars":
        require(not x.isna().any().any(), "INCOMPLETE")
    if kind == "benchmark":
        validate_benchmark(x, window)
    elif kind == "bars":
        validate_keys(x, ["date", "code"], window, "date")
        require(all(x[k].dtype == bool for k in ["tradable", "st", "delisted"]), "FLAG")
        active = x[x.tradable]
        require(not active.isna().any().any(), "INCOMPLETE")
        require(not active.delisted.any(), "DELISTED")
        require(active.open.between(active.low, active.high).all()
                and active.close.between(active.low, active.high).all(), "OHLC")
        prices = active[names[2:9]]
        require(np.isfinite(prices).all().all() and (prices > 0).all().all(), "PRICE")
    elif kind == "dividends":
        require(np.isfinite(x.div_per_share).all() and x.div_per_share.ge(0).all(), "DIVIDEND")
    else:
        key = names[1]
        validate_keys(x, ["code", key], window, key)
        require(window.contains(x.available_date).all(), "AVAILABILITY")
        if kind == "shares":
            require(x.shares.gt(0).all() and np.isfinite(x.shares).all()
                    and (x.end_date <= x.available_date).all(), "SHARES")
        if kind in ("annual", "quarters"):
            require(np.isfinite(x[names[3:]]).all().all(), "FINANCIAL")
            require((x.available_date >= floor(x.report_date, kind)).all(), "EMBARGO")
            if kind == "quarters":
                require(x.report_shares.gt(0).all(), "SHARES")
    x.attrs = {"mode": window.mode, "delivery": False}
    return x
