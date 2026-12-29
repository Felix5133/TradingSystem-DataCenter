"""Offline disclosure pages, with version and observation time kept separate."""
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd

from .archive import check_bytes, decode
from .model import floor, require, validate_keys

REPORTS = {
    "annual": ("RPT_LICO_FN_CPD", "REPORTDATE"),
    "f10": ("RPT_F10_FINANCE_MAINFINADATA", "REPORT_DATE"),
    "shares": ("RPT_F10_EH_EQUITY", "END_DATE"),
    "dividends": ("RPT_SHAREBONUS_DET", "EX_DIVIDEND_DATE"),
}


def page_set(documents, kind, year):
    report, event = REPORTS[kind]
    require(bool(documents), "NO_RESPONSE")
    rows, seen, counts = [], set(), set()
    for position, raw in enumerate(documents, 1):
        obj = decode(raw)
        url = urlsplit(obj["url"])
        query = parse_qs(url.query)
        require(url.hostname == "datacenter-web.eastmoney.com" and
                query["reportName"] == [report], "SOURCE")
        subset = query["filter"][0]
        require(str(year) in subset and event in subset, "FILTER")
        number = int(query["pageNumber"][0])
        require(number == (1 if kind == "f10" else position), "PAGE_NUMBER")
        check_bytes(obj["body"].encode(), obj["sha256"])
        result = decode(obj["body"])["result"]
        require(isinstance(result, dict) and isinstance(result.get("data"), list), "NO_RESPONSE")
        count = result["count"]
        expected = 1 if kind == "f10" else len(documents)
        require(result["pages"] == expected, "PAGE_COUNT")
        counts.add(count)
        if kind == "f10":
            require(subset not in seen and len(result["data"]) == count, "SUBSET")
            seen.add(subset)
        stamp = pd.Timestamp(obj["retrieved"])
        require(stamp.tz is not None, "TIMEZONE")
        for row in result["data"]:
            require(str(row[event])[:4] == str(year), "MISDATED_PAGE")
            rows.append(dict(row, collected_at=stamp.tz_convert("UTC"),
                             page=number, group_no=position, body_sha256=obj["sha256"]))
    if kind != "f10":
        require(counts == {len(rows)}, "TRUNCATED")
    return rows


def pages(store, kind):
    prefix = "r6_dividend/" if kind == "dividends" else "financial/" + kind + "/"
    if kind == "dividends":
        keys = [prefix + p for p in store.manifest("r6_dividend")["files"]]
    else:
        keys = list(store.manifest("quarter")["files"])
    all_rows = []
    for year in store.window.years():
        files = sorted(p for p in keys if p.startswith(prefix + str(year) + "-"))
        require(files == [f"{prefix}{year}-{i:03}.json" for i in range(1, len(files)+1)],
                "MISSING_PAGE")
        all_rows.extend(page_set([store.payload(f) for f in files], kind, year))
    raw = pd.DataFrame(all_rows)
    require(not raw.empty, "EMPTY_HISTORY")
    keep = raw.SECUCODE.str.fullmatch(r"(?:[03]\d{5}\.SZ|6\d{5}\.SH)")
    dates = pd.to_datetime(raw[REPORTS[kind][1]]).dt.normalize()
    x = raw[keep & store.window.contains(dates)].copy()
    x["code"] = x.SECUCODE.str[:6]
    x["source"] = REPORTS[kind][0]
    x["notice_date"] = pd.to_datetime(x.NOTICE_DATE).dt.normalize()
    x["revision_id"] = x.body_sha256 + ":" + x.SECUCODE + ":" + x[REPORTS[kind][1]].str[:10]
    x["verified_at"] = pd.Series(pd.NaT, index=x.index, dtype="datetime64[ns, UTC]")
    x["pit_risk"] = True
    return x, len(raw)


def dividends(store):
    x, received = pages(store, "dividends")
    require({"PRETAX_BONUS_RMB", "BONUS_RATIO", "IT_RATIO", "BONUS_IT_RATIO",
             "ASSIGN_PROGRESS", "REPORT_DATE"} <= set(x), "DIVIDEND_COLUMNS")
    require(x.ASSIGN_PROGRESS.eq("实施分配").all(), "NOT_IMPLEMENTED")
    x["report_date"] = pd.to_datetime(x.REPORT_DATE).dt.normalize()
    x["ex_date"] = pd.to_datetime(x.EX_DIVIDEND_DATE).dt.normalize()
    x["revision_id"] += ":" + x.REPORT_DATE.str[:10]
    x["available_date"] = x[["notice_date", "report_date"]].max(axis=1)
    x["div_per_share"] = pd.to_numeric(x.PRETAX_BONUS_RMB) / 10
    x["bonus_per_share"] = pd.to_numeric(x.BONUS_RATIO) / 10
    x["transfer_per_share"] = pd.to_numeric(x.IT_RATIO) / 10
    x["needs_review"] = (x.duplicated(["code", "ex_date"], keep=False)
                         | x.div_per_share.isna() | x.bonus_per_share.gt(0)
                         | x.transfer_per_share.gt(0) | x.notice_date.gt(x.ex_date))
    require(x.div_per_share.dropna().ge(0).all(), "DIVIDEND")
    validate_keys(x, ["code", "ex_date", "report_date"], store.window, "ex_date")
    x.attrs["raw_rows"] = received
    return x


def shares(store):
    x, _ = pages(store, "shares")
    x["end_date"] = pd.to_datetime(x.END_DATE).dt.normalize()
    x["available_date"] = x[["notice_date", "end_date"]].max(axis=1)
    x["shares"] = pd.to_numeric(x.TOTAL_SHARES)
    x["a_shares"] = pd.to_numeric(x.TOTAL_A_SHARES)
    x["update_date"] = pd.NaT
    require(x.shares.gt(0).all() and np.isfinite(x.shares).all(), "SHARES")
    return validate_keys(x, ["code", "end_date"], store.window, "end_date")


def annual(store):
    tables = []
    for kind in ["annual", "f10"]:
        x, _ = pages(store, kind)
        fields = (["WEIGHTAVG_ROE", "BASIC_EPS", "PARENT_NETPROFIT"] if kind == "annual"
                  else ["ROEJQ", "EPSJB", "PARENTNETPROFIT"])
        for target, original in zip(["roe", "eps", "profit", "bps", "ocfps"],
                                    fields + ["BPS", "MGJYXJJE"], strict=True):
            x[target] = pd.to_numeric(x[original])
        x["report_date"] = pd.to_datetime(x[REPORTS[kind][1]]).dt.normalize()
        x["update_date"] = pd.to_datetime(x.UPDATE_DATE).dt.normalize()
        x["entry_date"] = pd.to_datetime(x.EITIME).dt.normalize() if kind == "annual" else pd.NaT
        tables.append(x)
    a = pd.concat(tables, ignore_index=True)
    a["source_available"] = a[["notice_date", "update_date", "entry_date"]].max(axis=1)
    a["embargo"] = floor(a.report_date, "annual")
    a["available_date"] = a[["source_available", "embargo"]].max(axis=1)
    return validate_keys(a, ["code", "report_date"], store.window, "report_date")


def quarters(store):
    key = "quarter/quarter.parquet"
    x = store.table(key)
    observed = x[["notice_date", "update_date", "entry_date"]].max(axis=1)
    require(x.available_date.eq(observed).all() and (x.notice_date > x.report_date).all(),
            "QUARTER_TIME")
    x["source_available"] = x.available_date
    x["embargo"] = floor(x.report_date, "quarters")
    x["available_date"] = x[["source_available", "embargo"]].max(axis=1)
    x["collected_at"] = pd.Series(pd.NaT, index=x.index, dtype="datetime64[ns, UTC]")
    x["verified_at"] = x.collected_at
    x["revision_id"] = store.manifest("quarter")["sha256"] + ":" + x.code + ":" + x.report_date.dt.strftime("%Y-%m-%d")
    x["pit_risk"] = True
    return validate_keys(x, ["code", "report_date"], store.window, "report_date")
