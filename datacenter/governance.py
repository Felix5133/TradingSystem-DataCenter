"""Read only frozen public evidence, inventory markers and prior approved delta."""
import csv
import hashlib
from pathlib import Path
import re

from .archive import PROFILE, checked_path, decode
from .model import fingerprint, require


def matches(path, expected, *, text=False):
    data = checked_path(path).read_bytes()
    if text:
        data = data.replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() == expected, "GOVERNANCE_DRIFT")
    return data


def verify():
    cfg = decode(checked_path(PROFILE.with_name("governance.json")).read_bytes())
    frozen = Path(cfg["frozen"])
    summary = decode(checked_path(frozen / "evidence/RC1.json").read_bytes())
    require(fingerprint(summary["body"]) == cfg["lock"] == summary["lock_sha256"], "RC1")
    pins = summary["body"]["settings"]["sha256"]
    for key, expected in pins.items():
        require(not Path(key).is_absolute() and ".." not in Path(key).parts, "PATH")
        matches(frozen / key, expected, text=True)
    raw = matches(frozen / "evidence/runs.csv", cfg["inventory"], text=True)
    records = list(csv.DictReader(raw.decode().splitlines()))
    require(set(cfg["roots"]) == {r["source"] for r in records}, "INVENTORY")
    counts, delta, failed = {}, 0, 0
    for name, directory in cfg["roots"].items():
        folder = Path(directory) / "experiments"
        require(folder.resolve(strict=True) == folder, "REDIRECT")
        actual = {entry.name for entry in folder.iterdir() if entry.is_dir()}
        rows = [r for r in records if r["source"] == name]
        expected = {r["run"] for r in rows}
        require(len(rows) == len(expected) and expected <= actual, "LOST_RUN")
        counts[name] = len(actual)
        for row in rows:
            require(re.fullmatch(r"[0-9a-f]{32}", row["run"]), "RUN_ID")
            run = folder / row["run"]
            matches(run / ("request.json" if name == "original" else "protocol.json"),
                    row["protocol_sha256"])
            terminal = "failed.json" if row["status"] == "failed" else "complete.json"
            markers = {k for k in ("failed.json", "complete.json") if (run / k).exists()}
            require(markers == ({terminal} if row["marker_sha256"] else set()), "TERMINAL")
            if markers:
                matches(run / terminal, row["marker_sha256"])
        extra = actual - expected
        delta += len(extra)
        if name == "2.0":
            require(set(cfg["delta"]) <= extra, "DELTA_MISSING")
            for run, hashes in cfg["delta"].items():
                require(re.fullmatch(r"[0-9a-f]{32}", run)
                        and set(hashes) in ({"protocol.json", "failed.json"},
                                            {"protocol.json", "complete.json"}), "DELTA")
                directory = folder / run
                require({k for k in ("failed.json", "complete.json") if (directory / k).exists()}
                        == set(hashes) - {"protocol.json"}, "TERMINAL")
                for key, digest in hashes.items():
                    data = matches(directory / key, digest)
                    if key == "protocol.json":
                        p = decode(data)
                        require(p["id"] == run and p["deployable"] is False
                                and p["holdout_promoted"] is False, "PROTOCOL")
                failed += int("failed.json" in hashes)
    return dict(locked=len(pins), baseline=len(records), directories=counts,
                extra=delta, reviewed=len(cfg["delta"]), failed=failed,
                unreviewed=delta-len(cfg["delta"]), holdout_allowed=False)
