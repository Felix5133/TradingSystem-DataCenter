"""Local, pinned, read-only archive access."""
import hashlib
import io
import json
from pathlib import Path
import re
import stat

import pandas as pd

from .model import Invalid, Window, fingerprint, require


PROFILE = Path(__file__).resolve().parents[1] / ".local" / "sources.json"
MANIFESTS = {"daily", "quarter", "boundary", "gap", "r6_dividend", "industry", "st", "index"}


def checked_path(path):
    require(path.is_absolute() and not str(path).startswith(("//", "\\\\"))
            and ".." not in path.parts, "PATH")
    require(path.resolve(strict=True) == path, "REDIRECT")
    for part in [path, *path.parents]:
        info = part.lstat()
        require(not (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
                and not part.is_symlink(), "REDIRECT")
    require(path.is_file() and path.stat().st_nlink == 1, "PATH")
    return path


def check_bytes(raw, expected):
    require(hashlib.sha256(raw).hexdigest() == expected, "HASH")
    return raw


def unique(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, "DUPLICATE_JSON_KEY")
        result[k] = v
    return result


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique)


class Archive:
    def __init__(self, window):
        require(type(window) is Window and window.mode == "RESEARCH", "MODE")
        self.window = window
        cfg = decode(checked_path(PROFILE).read_bytes())
        self._roots = {key: Path(cfg[key]) for key in ["data", "panel"]}
        self._pins = cfg["checksums"]
        self._manifests = {}
        self.evidence = {}

    def _read(self, group, key, digest):
        require(re.fullmatch(r"[a-zA-Z0-9_./-]+", key) and ".." not in key
                and not key.startswith("/"), "PATH")
        path = checked_path(self._roots[group] / key)
        raw = check_bytes(path.read_bytes(), digest)
        self.evidence[group + "/" + key] = digest
        return raw

    def _pinned(self, group, key):
        expected = self._pins.get(group + "/" + key)
        require(expected is not None, "UNREGISTERED")
        return self._read(group, key, expected)

    def manifest(self, name):
        require(name in MANIFESTS, "SOURCE")
        if name not in self._manifests:
            self._manifests[name] = decode(self._pinned("data", name + "/manifest.json"))
        return self._manifests[name]

    def payload(self, key):
        root, _, leaf = key.partition("/")
        if key in ("history.parquet", "cap_check.parquet"):
            return self._pinned("panel", key)
        if key == "index/000300.parquet" or re.fullmatch(
                r"etf/(510300|510500|512100)-2022-12-01-2024-12-31-raw.json", key):
            return self._pinned("data", key)
        if key in {"daily/daily-complete.parquet", "daily/stock_basic.parquet"}:
            digest = self.manifest(root)["raw"][leaf]
        elif key in {"industry/qlib.zip.range", "quarter/quarter.parquet"}:
            digest = self.manifest(root)["sha256"]
        elif re.fullmatch(r"daily/202[0-5]\.parquet", key):
            digest = self.manifest(root)["years"][leaf[:4]]
        elif re.fullmatch(r"financial/(annual|shares|f10)/202[0-5]-\d{3}\.json", key):
            digest = self.manifest("quarter")["files"][key]
        elif re.fullmatch(r"r6_dividend/202[0-5]-\d{3}\.json", key):
            digest = self.manifest(root)["files"][leaf]
        elif re.fullmatch(r"boundary/202[0-5]\d{4}\.parquet", key):
            digest = self.manifest(root)[leaf[:8]]["sha256"]
        elif re.fullmatch(r"gap/(sh|sz)\d{6}-202[0-5]-\d\d-\d\d\.json", key):
            digest = self.manifest(root)[leaf]["sha256"]
        elif re.fullmatch(r"st/(sh|sz)\.[036]\d{5}\.csv", key):
            digest = self.manifest(root)["files"][leaf[:-4]]["sha256"]
            key = "st/" + leaf[3:]
        else:
            raise Invalid("UNREGISTERED")
        return self._read("data", key, digest)

    def table(self, key, *, year=None, columns=None):
        window = self.window
        if year is not None:
            require(year in window.years(), "WINDOW")
            window = Window(max(window.start, f"{year}-01-01"), min(window.end, f"{year}-12-31"))
        day = "report_date" if key.startswith("quarter/") else "date"
        if key.startswith("boundary/"):
            day = "time"
        require(key.endswith(".parquet") and key != "daily/stock_basic.parquet", "SOURCE")
        predicates = [(day, ">=", pd.Timestamp(window.start)), (day, "<=", pd.Timestamp(window.end))]
        table = pd.read_parquet(io.BytesIO(self.payload(key)), columns=columns, filters=predicates)
        if day not in table:
            table = table.reset_index()
        require(window.contains(table[day]).all(), "WINDOW")
        return table

    def trace(self, kind):
        request = dict(kind=kind, mode=self.window.mode, start=self.window.start,
                       end=self.window.end, market="CN-SH-SZ", prices="raw", version="D1")
        return dict(request=request, request_id=fingerprint(request), inputs=dict(self.evidence),
                    inputs_digest=fingerprint(self.evidence), delivery=False)
