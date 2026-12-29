"""Pinned historical price and security-state adapters."""
from io import BytesIO
import struct
import zlib

import numpy as np
import pandas as pd

from .archive import decode
from .model import money, projection, require, validate_keys


def benchmark(store):
    x = store.table("index/000300.parquet")
    require(x.date.is_monotonic_increasing, "INDEX_ORDER")
    return projection("benchmark", x, store.window)


def calendar(store):
    sessions = benchmark(store)
    require((sessions.date.dt.dayofweek < 5).all(), "WEEKEND")
    return sessions[["date"]].assign(is_open=True, source="000300_observed", official=False)


def raw_bars(store, year):
    x = store.table("daily/daily-complete.parquet", year=year).rename(columns={"stock_code": "code"})
    x = x[x.code.str.fullmatch(r"[036]\d{5}")].copy()
    return validate_keys(x, ["date", "code"], store.window, "date")


def bars(store, year):
    panel = store.table("history.parquet", year=year)
    validate_keys(panel, ["date", "code"], store.window, "date")
    require(all(panel[k].dtype == bool for k in ["tradable", "st", "delisted"]), "FLAG")
    require(not (panel.tradable & panel.delisted).any(), "DELISTED")
    raw = raw_bars(store, year)
    x = panel.merge(raw[["date", "code", "high", "low", "volume"]],
                    on=["date", "code"], how="left", validate="1:1")
    x["amount_cny"] = money(x.amount.where(x.tradable, 0), "local_daily", "CNY").where(x.tradable)
    x["volume_shares"] = x.volume
    x["price_basis"] = "raw"
    x["missing_ohlcv"] = x.tradable & x[["high", "low", "volume"]].isna().any(axis=1)
    x["outside_range"] = x.tradable & ((x.low > np.minimum(x.open, x.close))
                                        | (x.high < np.maximum(x.open, x.close)))
    return x


def broker_status(store):
    meta = store.manifest("st")
    require(meta["adjustflag"] == "3" and meta["provider"] == "BaoStock", "ST_SOURCE")
    tables = []
    for symbol, expected in meta["files"].items():
        raw = store.payload("st/" + symbol + ".csv")
        x = pd.read_csv(BytesIO(raw), parse_dates=["date"], dtype={"code": str})
        require(",".join(x.columns) == meta["fields"] and len(x) == expected["rows"], "ST_SCHEMA")
        require(x.code.eq(symbol).all() and x.date.between(meta["start"], meta["end"]).all(),
                "ST_IDENTITY")
        require(x.isST.isin([0, 1]).all() and x.tradestatus.isin([0, 1]).all(), "FLAG")
        x["code"] = symbol[3:]
        x["st"] = x.isST.astype(bool)
        x["suspended"] = x.tradestatus.eq(0)
        tables.append(x[store.window.contains(x.date)])
    result = pd.concat(tables, ignore_index=True)
    return validate_keys(result, ["date", "code"], store.window, "date")


def security_history(store):
    w = store.window
    x = pd.read_parquet(BytesIO(store.payload("daily/stock_basic.parquet")),
                        columns=["stock_code", "exchange", "ipo_date", "out_date"])
    x = x.rename(columns={"stock_code": "code"})
    x["ipo_date"] = pd.to_datetime(x.ipo_date)
    x["out_date"] = pd.to_datetime(x.out_date)
    start, end = pd.Timestamp(w.start), pd.Timestamp(w.end)
    x = x[(x.ipo_date <= end) & (x.out_date.isna() | (x.out_date >= start))].copy()
    x["out_date"] = x.out_date.where(x.out_date <= end)
    require(not x.code.duplicated().any() and (x.out_date.isna() |
            (x.ipo_date <= x.out_date)).all(), "LIFETIME")
    x["pit_risk"] = True
    return x


def identity_events(window):
    # Explicitly scoped exception documented by the archived historical rebuild.
    x = pd.DataFrame([dict(old_code="300114", new_code="302132",
                           effective_date=pd.Timestamp("2025-02-17"),
                           source="historical_reconstruction", pit_risk=True)])
    return x[window.contains(x.effective_date)]


def tencent_gap(store):
    rows = []
    for leaf, info in store.manifest("gap").items():
        item = decode(store.payload("gap/" + leaf))
        require(item["code"] == 0, "GAP_RESPONSE")
        symbol = leaf[:8]
        days = (item["data"] or {}).get(symbol, {}).get("day", [])
        require(len(days) == info["count"], "GAP_COUNT")
        start, end = info["url"].split(",")[2:4]
        require("2020-01-01" <= start <= end <= "2025-12-31", "GAP_WINDOW")
        for fields in days:
            require(len(fields) >= 6 and start <= fields[0] <= end, "GAP_DATE")
            if store.window.start <= fields[0] <= store.window.end:
                rows.append([symbol[2:], *fields[:6]])
    names = ["code", "date", "open", "close", "high", "low", "volume_raw"]
    x = pd.DataFrame(rows, columns=names)
    x["date"] = pd.to_datetime(x.date)
    for field in names[2:]:
        x[field] = pd.to_numeric(x[field])
    validate_keys(x, ["code", "date"], store.window, "date")
    lots = ~x.code.str.startswith(("688", "689"))
    x["volume_shares"] = x.volume_raw * np.where(lots, 100, 1)
    x["volume_rounded"] = lots
    return x


def boundary(store):
    shards = []
    for label in store.manifest("boundary"):
        day = pd.Timestamp(label)
        if not store.window.start <= day.date().isoformat() <= store.window.end:
            continue
        x = store.table("boundary/" + label + ".parquet")
        require(not x.empty and x.time.dt.normalize().eq(day).all(), "BOUNDARY_DATE")
        x["code"] = x.symbol.str[:6]
        x["date"] = x.time.dt.normalize()
        x = x[x.code.str.fullmatch(r"[036]\d{5}")].copy()
        x["amount_cny"] = money(x.amount, "boundary", "10k_CNY")
        shards.append(x)
    if not shards:
        return pd.DataFrame(columns=["date", "code", "amount_cny", "amount", "volume", "close"])
    return validate_keys(pd.concat(shards, ignore_index=True), ["date", "code"], store.window, "date")


def industry_members(payload):
    # A pinned range of local ZIP entries without a central directory. Never extract to disk.
    members = {}
    while payload:
        require(payload[:4] == b"PK\x03\x04" and len(payload) >= 30, "ZIP")
        method = struct.unpack_from("<H", payload, 8)[0]
        crc, size, uncompressed, length, extra = struct.unpack_from("<IIIHH", payload, 14)
        offset = 30 + length + extra
        require(method == 8 and offset + size <= len(payload) and uncompressed <= 2**22, "ZIP_SIZE")
        key = payload[30:30+length].decode()
        decoder = zlib.decompressobj(-15)
        data = decoder.decompress(payload[offset:offset+size], uncompressed + 1)
        require(decoder.eof and key not in members and len(data) == uncompressed
                and zlib.crc32(data) == crc, "ZIP_INTEGRITY")
        members[key] = data
        payload = payload[offset+size:]
    return members


def industries(store):
    members = industry_members(store.payload("industry/qlib.zip.range"))
    labels = decode(members["cn_data/industry_names.json"])["names"]
    groups = {"煤炭": "能源", "石油石化": "能源", "农林牧渔": "农业", "基础化工": "化工",
              "有色金属": "金属", "钢铁": "金属", "家用电器": "家电", "食品饮料": "食品饮料",
              "纺织服饰": "消费制造", "轻工制造": "消费制造", "美容护理": "消费制造",
              "医药生物": "医药", "公用事业": "公用环保", "环保": "公用环保",
              "交通运输": "交通", "房地产": "地产", "商贸零售": "商贸服务", "社会服务": "商贸服务",
              "建筑材料": "建筑建材", "建筑装饰": "建筑建材", "国防军工": "军工",
              "计算机": "信息传媒", "传媒": "信息传媒", "通信": "信息传媒",
              "银行": "金融", "非银金融": "金融", "汽车": "汽车机械", "机械设备": "汽车机械",
              "电子": "电子", "综合": "综合", "电力设备": "电力设备"}
    require(set(labels.values()) == set(groups), "INDUSTRY_CLASSIFICATION")
    pieces = []
    for idx, label in labels.items():
        records = pd.read_csv(BytesIO(members["cn_data/industry/" + idx + ".txt"]), sep="\t",
                              names=["symbol", "start", "end"], parse_dates=["start", "end"])
        pieces.append(records.assign(detail=label, industry_code=idx, industry=groups[label]))
    x = pd.concat(pieces, ignore_index=True)
    require(len(x) == store.manifest("industry")["intervals"] and (x.start <= x.end).all(),
            "INDUSTRY_INTERVAL")
    x["code"] = x.symbol.str[:6]
    x = x[x.symbol.str.fullmatch(r"(?:[03]\d{5}\.SZ|6\d{5}\.SH)")]
    snapshots = []
    for day in pd.date_range(store.window.start, store.window.end, freq="MS"):
        prior = day - pd.Timedelta(days=1)
        active = x[(x.start <= prior) & (x.end >= prior)].drop(columns="end")
        require(not active.empty, "INDUSTRY_EMPTY")
        snapshots.append(active.assign(available_date=day, pit_risk=True,
                                       classification="SW2014/SW2021 L1"))
    if not snapshots:
        return pd.DataFrame(columns=["code", "available_date", "industry"])
    return validate_keys(pd.concat(snapshots, ignore_index=True),
                         ["code", "available_date"], store.window, "available_date")
