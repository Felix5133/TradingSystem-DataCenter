"""D0 observations are regression references, never D3 eligibility rules."""
import numpy as np
import pandas as pd

from . import filings, market
from .archive import Archive, decode
from .model import Window, require


CASES = (
    ("000001", "2021-05-14", 0.18, 0, 0),
    ("300750", "2023-04-26", 2.52, 0, 8),
    ("600519", "2024-06-19", 30.876, 0, 0),
    ("002594", "2025-07-29", 3.974, 8, 12),
)


def disclosures(store):
    x = filings.dividends(store)
    multi = x[x.duplicated(["code", "ex_date"], keep=False)]
    groups = set(zip(multi.code, multi.ex_date.dt.strftime("%Y-%m-%d")))
    require(groups == {("600720", "2024-06-13"), ("601966", "2024-06-14"),
                       ("300760", "2025-05-29")} and len(multi) == 6, "MULTI_EVENT")
    for code, day, dps, bonus, transfer in CASES:
        selected = x[(x.code == code) & (x.ex_date == day)]
        require(len(selected) == 1, "CASE_MISSING")
        row = selected.iloc[0]
        require(abs(row.div_per_share - dps) < 1e-12
                and selected.BONUS_RATIO.fillna(0).iloc[0] == bonus
                and selected.IT_RATIO.fillna(0).iloc[0] == transfer, "CASH_CASE")
    dividends = dict(raw=x.attrs["raw_rows"], rows=len(x), positive=int(x.div_per_share.gt(0).sum()),
                     missing=int(x.div_per_share.isna().sum()), bonus=int(x.BONUS_RATIO.gt(0).sum()),
                     transfer=int(x.IT_RATIO.gt(0).sum()), multi=len(groups), cases=len(CASES))
    s = filings.shares(store)
    shares = dict(rows=len(s), late=int((s.notice_date > s.end_date).sum()),
                  outside=int((s.available_date > store.window.end).sum()),
                  a_missing=int(s.a_shares.isna().sum()),
                  a_different=int((s.a_shares.notna() & s.shares.ne(s.a_shares)).sum()),
                  flag_zero=int(s.IS_USE.astype(str).eq("0").sum()))
    financial = {}
    for name, fn in [("annual", filings.annual), ("quarters", filings.quarters)]:
        t = fn(store)
        financial[name] = dict(rows=len(t), late=int((t.update_date > t.notice_date).sum()),
                               no_entry=int(t.entry_date.isna().sum()),
                               outside=int(t.source_available.gt(store.window.end).sum()),
                               after_embargo=int(t.available_date.gt(store.window.end).sum()))
        if name == "quarters":
            financial[name]["missing_shares"] = int(t.report_shares.isna().sum())
    return dict(dividends=dividends, shares=shares, **financial)


def prices(store):
    days = market.calendar(store)
    st = market.broker_status(store)
    gap = market.tencent_gap(store)
    boundary = market.boundary(store)
    totals, switches, ratios = {}, [], []
    for year in store.window.years():
        annual = store.table(f"daily/{year}.parquet")
        require(not annual.duplicated(["date", "code"]).any(), "DAILY_KEY")
        for code, day, cash, bonus, transfer in CASES:
            if not day.startswith(str(year)):
                continue
            case = annual[(annual.code == code) & (annual.date <= day)].sort_values("date")
            require(len(case) >= 2 and case.iloc[-1].date == pd.Timestamp(day), "CASE_PRICE")
            ref = (case.iloc[-2].close - cash) / (1 + (bonus + transfer) / 10)
            switches.append(round(float(abs(ref-case.iloc[-1].pre_close)), 6))
        panel = market.bars(store, year)
        sessions = days[days.date.dt.year == year]
        require(set(panel.date) == set(sessions.date), "SESSION_MISMATCH")
        active = panel[panel.tradable]
        missing = active[active.high.isna()]
        keys = ["date", "code"]
        patch = missing[keys+["open", "close", "amount"]].merge(gap, on=keys, validate="1:1")
        mismatch = (patch.open_x-patch.open_y).abs().gt(.005) | (patch.close_x-patch.close_y).abs().gt(.005)
        flags = panel[keys+["st", "tradable"]].merge(st, on=keys, validate="1:1")
        rounded = (active.low.round(2) > np.minimum(active.open, active.close).round(2)) | (
            active.high.round(2) < np.maximum(active.open, active.close).round(2))
        totals[str(year)] = dict(
            daily=len(annual), sessions=len(sessions), rows=len(panel), codes=panel.code.nunique(),
            tradable=len(active), missing_pre=int(active.pre_close.isna().sum()),
            missing_high=len(missing), range_errors=int(active.outside_range.sum()),
            rounded=int(rounded.sum()), delisted=int(panel.delisted.sum()),
            st_pairs=len(flags), st_diff=int(flags.st_x.ne(flags.st_y).sum()),
            trading_diff=int(flags.tradable.ne(flags.tradestatus).sum()),
            gap_pairs=len(patch), gap_diff=int(mismatch.sum()))
        raw = market.raw_bars(store, year)
        joined = raw[raw.date.isin(boundary.date)].merge(boundary, on=keys, validate="1:1")
        for col in ("volume_x", "volume_y", "amount_x", "amount_y", "close_x", "close_y"):
            joined = joined[joined[col] > 0]
        ratios.append(pd.DataFrame(dict(star=joined.code.str.startswith(("688", "689")),
                                        volume=joined.volume_x/joined.volume_y,
                                        amount=joined.amount_x/joined.amount_y,
                                        turnover=joined.amount_x/joined.volume_x/joined.close_x)))
    units = {}
    for star, group in pd.concat(ratios).groupby("star"):
        units["star" if star else "other"] = dict(rows=len(group), **{
            col: round(float(group[col].median()), 6) for col in ("volume", "amount", "turnover")})
    etf = {}
    for symbol in ("510300", "510500", "512100"):
        data = decode(store.payload(f"etf/{symbol}-2022-12-01-2024-12-31-raw.json"))
        ticks = data["data"]["sh"+symbol]["day"]
        require(all("2022-12-01" <= r[0] <= "2024-12-31" for r in ticks), "ETF_WINDOW")
        etf[symbol] = [len(ticks), len(ticks[0])]
    ref = store.table("cap_check.parquet")
    return dict(years=totals, units=units, etf=etf, max_ex_error=max(switches),
                broker_rows=len(st), gap_rows=len(gap), boundary_days=boundary.date.nunique(),
                cap=dict(rows=len(ref), missing=int(ref.reference_mv.isna().sum()),
                         different=int((ref.reference_mv.notna() & ~ref.same_band).sum())))


def replay():
    store = Archive(Window())
    result = disclosures(store)
    result.update(prices(store))
    members = market.industries(store)
    identities = market.security_history(store)
    result["industries"] = dict(rows=len(members), snapshots=members.available_date.nunique(),
                                codes=members.code.nunique())
    result["identities"] = dict(rows=len(identities), exits=int(identities.out_date.notna().sum()),
                                changes=len(market.identity_events(store.window)))
    trace = store.trace("audit")
    trace["files"] = len(trace.pop("inputs"))
    return dict(metrics=result, trace=trace)
