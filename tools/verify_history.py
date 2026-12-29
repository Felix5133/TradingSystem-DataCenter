"""Independent acceptance check. No imports from datacenter or prior projects."""
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


LOCAL = Path(__file__).resolve().parents[1] / ".local"


def check(ok, what):
    if not ok:
        raise ValueError(what)


def safe(path):
    check(path.resolve(strict=True) == path and path.is_file()
          and path.stat().st_nlink == 1 and not str(path).startswith("\\\\"), "redirect")
    return path.read_bytes()


def load(path):
    return json.loads(safe(path))


def verified(path, expected):
    raw = safe(path)
    check(hashlib.sha256(raw).hexdigest() == expected, "source hash")
    return raw


def extract(raw):
    page = json.loads(raw)
    check(hashlib.sha256(page["body"].encode()).hexdigest() == page["sha256"], "body")
    return json.loads(page["body"], parse_float=Decimal)["result"]["data"]


def verify():
    a = safe(LOCAL / "audit-1.json")
    check(a == safe(LOCAL / "audit-2.json"), "runs differ")
    report = json.loads(a)
    body = json.dumps(report["result"], sort_keys=True, allow_nan=False, separators=(",", ":"))
    check(hashlib.sha256(body.encode()).hexdigest() == report["digest"], "report drift")
    metrics = report["result"]["metrics"]
    cfg = load(LOCAL / "sources.json")
    data = Path(cfg["data"])
    panel = Path(cfg["panel"])
    pins = cfg["checksums"]
    source = verified(panel / "history.parquet", pins["panel/history.parquet"])
    dates = [("date", ">=", pd.Timestamp("2020-01-01")), ("date", "<=", pd.Timestamp("2025-12-31"))]
    fields = ["date", "code", "tradable", "pre_close", "delisted", "st"]
    x = pq.read_table(io.BytesIO(source), columns=fields, filters=dates).to_pandas().reset_index()
    check(len(x) == 6849058 and x.date.nunique() == 1455, "historical universe")
    check(not x.duplicated(["code", "date"]).any(), "unique history")
    for year, rows in x.groupby(x.date.dt.year):
        entry = metrics["years"][str(year)]
        check([len(rows), rows.code.nunique(), rows.date.nunique(), rows.tradable.sum(),
               rows.delisted.sum(), (rows.tradable & rows.pre_close.isna()).sum()]
              == [entry[k] for k in ("rows", "codes", "sessions", "tradable", "delisted", "missing_pre")],
              "panel counts")
    active = x[x.tradable].set_index(["date", "code"])
    check(len(active) == 6841784 and active.pre_close.isna().sum() == 1627, "active")
    daily = json.loads(verified(data / "daily/manifest.json", pins["data/daily/manifest.json"]))
    raw = verified(data / "daily/daily-complete.parquet", daily["raw"]["daily-complete.parquet"])
    quotes = pq.read_table(io.BytesIO(raw), columns=["date", "stock_code", "high"],
                           filters=dates).to_pandas()
    keys = pd.MultiIndex.from_arrays([quotes.date, quotes.stock_code])
    missing = active.index.difference(keys[quotes.high.notna()], sort=False)
    check(len(missing) == 105342 == sum(y["missing_high"] for y in metrics["years"].values()),
          "missing high")
    del raw, source, quotes, active, keys

    manifest = json.loads(verified(data / "st/manifest.json", pins["data/st/manifest.json"]))
    rows = []
    for symbol, meta in manifest["files"].items():
        raw = verified(data / "st" / (symbol[3:] + ".csv"), meta["sha256"])
        for row in csv.DictReader(io.StringIO(raw.decode())):
            if "2020-01-01" <= row["date"] <= "2025-12-31":
                rows.append((pd.Timestamp(row["date"]), symbol[3:], int(row["isST"])))
    statuses = pd.DataFrame(rows, columns=["date", "code", "status"]).set_index(["date", "code"])
    aligned = x.set_index(["date", "code"]).st.reindex(statuses.index).dropna()
    check(len(aligned) == 130780 and np.count_nonzero(
        aligned.to_numpy() != statuses.status.loc[aligned.index].to_numpy()) == 20, "ST")
    del x, statuses, aligned

    files = json.loads(verified(data / "r6_dividend/manifest.json",
                                pins["data/r6_dividend/manifest.json"]))["files"]
    cash, entries, nulls = {}, 0, 0
    for key, expected in files.items():
        if not "2020" <= key[:4] <= "2025":
            continue
        for row in extract(verified(data / "r6_dividend" / key, expected)):
            symbol = row["SECUCODE"]
            if not ((symbol[0] in "03" and symbol.endswith(".SZ"))
                    or (symbol[0] == "6" and symbol.endswith(".SH"))):
                continue
            entries += 1
            amount = row["PRETAX_BONUS_RMB"]
            if amount is None:
                nulls += 1
                continue
            ident = (symbol[:6], row["EX_DIVIDEND_DATE"][:10])
            cash[ident] = cash.get(ident, Decimal(0)) + Decimal(amount) / 10
    check(entries == metrics["dividends"]["rows"] == 21928 and nulls == 191, "cash rows")
    check(len(cash) == 21734, "ex dates")
    for symbol, date, expected in [("000001", "2021-05-14", "0.18"), ("300750", "2023-04-26", "2.52"),
                                   ("600519", "2024-06-19", "30.876"), ("002594", "2025-07-29", "3.974")]:
        check(cash[(symbol, date)] == Decimal(expected), "event")
    metadata = json.loads(verified(data / "quarter/manifest.json", pins["data/quarter/manifest.json"]))
    q = verified(data / "quarter/quarter.parquet", metadata["sha256"])
    quarter = pq.read_table(io.BytesIO(q), columns=["report_date", "report_shares", "available_date"],
                            filters=[("report_date", op, value) for _, op, value in dates])
    check(quarter.num_rows == metrics["quarters"]["rows"] == 124447
          and quarter["report_shares"].null_count == metrics["quarters"]["missing_shares"] == 2313
          and (quarter["available_date"].to_pandas() >= "2026-01-01").sum() == 27048, "quarter")
    measured = {"shares": [0, 0], "annual": [0, 0]}
    for name, digest in metadata["files"].items():
        if not name.startswith("financial/") or not "2020" <= Path(name).name[:4] <= "2025":
            continue
        category = "shares" if name.startswith("financial/shares/") else "annual"
        for row in extract(verified(data / name, digest)):
            s = row["SECUCODE"]
            if not ((s[0] in "03" and s.endswith(".SZ")) or (s[0] == "6" and s.endswith(".SH"))):
                continue
            measured[category][0] += 1
            first, second = (("END_DATE", "NOTICE_DATE") if category == "shares"
                             else ("NOTICE_DATE", "UPDATE_DATE"))
            measured[category][1] += row[first][:10] < row[second][:10]
    for name, values in measured.items():
        check(values == [metrics[name]["rows"], metrics[name]["late"]], "filing counts")
    check(measured == {"shares": [72592, 43439], "annual": [31963, 26771]}, "baseline")
    print("Independent historical checks passed. Identical replay summaries.")


if __name__ == "__main__":
    verify()
