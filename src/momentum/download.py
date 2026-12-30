"""Fetch the contest data from COMAP's site: python -m momentum.download"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
BASE = "https://www.contest.comap.com/undergraduate/contests/mcm/contests/2024/problems/"
FILES = {
    "Wimbledon_featured_matches.csv": "b1788d0ea169b65629b0e9fb0f91d007507b306e404507bbf90bd5f700a3c229",
    "data_dictionary.csv": "372805a92957f9e4956c6e75503f7a9de57e8e95c1ab56133be0613a500a2a75",
}


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        target = RAW / name
        if not target.exists():
            request = urllib.request.Request(BASE + name, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                target.write_bytes(response.read())
        same = hashlib.sha256(target.read_bytes()).hexdigest() == expected
        print(f"{name}: {'ok' if same else 'differs from the copy used for the README results'}")


if __name__ == "__main__":
    main()
