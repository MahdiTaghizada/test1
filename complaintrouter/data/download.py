"""Download the CFPB complaints with narratives (CC0) into one zip that prepare.py reads.

    python -m complaintrouter.data.download --out data/raw

On 14 Aug 2026 the CFPB stopped publishing complaint narratives: the live database export
(files.consumerfinance.gov/ccdb/complaints.csv.zip) no longer has the "Consumer complaint
narrative" column. The narratives stay public in the CFPB's FOIA reading room as the
"Consumer Complaint Database Narratives Archive": 21 zip files covering complaints received
1 Dec 2011 - 14 Aug 2026, in the same CSV format as the old export.

This downloads those parts (about 1.4 GB) to <out>/archive/ and joins them into
<out>/complaints.csv.zip with one header, so the rest of the pipeline is unchanged.
Finished parts are kept, so an interrupted run continues where it stopped.
"""
from __future__ import annotations

import argparse
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

ARCHIVE_PAGE = ("https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/"
                "cfpb-consumer-complaint-database-narratives-archive/")
ARCHIVE_BASE = "https://files.consumerfinance.gov/f/documents/"
ARCHIVE_PARTS = [
    "CCDB_Export_1_December_2011_through_April_2018",
    "CCDB_Export_2_May_2018_through_April_2021",
    "CCDB_Export_3_May_2021_through_October_2022",
    "CCDB_Export_4_November_2022_through_August_2023",
    "CCDB_Export_5_September_2023_through_March_2024",
    "CCDB_Export_6_April_2024_through_July_2024",
    "CCDB_Export_7_August_2024_through_October_2024",
    "CCDB_Export_8_November_2024_through_December_2024",
    "CCDB_Export_9_January_2025_through_February_2025",
    "CCDB_Export_10_March_2025_through_April_2025",
    "CCDB_Export_11_May_2025_through_June_2025",
    "CCDB_Export_12_July_2025_through_August_2025",
    "CCDB_Export_13_September_2025_through_October_2025",
    "CCDB_Export_14_November_2025_through_December_2025",
    "CCDB_Export_15_January_2026_through_February_2026",
    "CCDB_Export_16_March_2026",
    "CCDB_Export_17_April_2026",
    "CCDB_Export_18_May_2026",
    "CCDB_Export_19_June_2026",
    "CCDB_Export_20_July_2026",
    "CCDB_Export_21_August_2026",
]
NARRATIVE = "Consumer complaint narrative"


def download(url: str, dest: Path) -> Path:
    """Download url to dest, skipping it if dest already exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"{dest.name}: already downloaded")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    # Default urllib User-Agent: files.consumerfinance.gov answers 403 to custom ones.
    with urllib.request.urlopen(urllib.request.Request(url)) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while chunk := resp.read(1 << 22):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r{dest.name}: {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    shutil.move(tmp, dest)
    return dest


def _csv_member(zf: zipfile.ZipFile) -> str:
    names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
    if len(names) != 1:
        raise SystemExit(f"{zf.filename}: expected one CSV inside, found {names}")
    return names[0]


def combine(parts: list[Path], dest: Path) -> Path:
    """Join the CSVs inside the part zips into one zipped CSV with a single header."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    header = None
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as out_zip, \
            out_zip.open("complaints.csv", "w", force_zip64=True) as out:
        for part in parts:
            with zipfile.ZipFile(part) as zf, zf.open(_csv_member(zf)) as src:
                first = src.readline()
                if header is None:
                    header = first
                    if NARRATIVE.encode() not in header:
                        raise SystemExit(f"{part.name} has no '{NARRATIVE}' column")
                    out.write(header)
                elif first.strip() != header.strip():
                    raise SystemExit(f"{part.name}: columns differ from the first part")
                last = b"\n"
                while block := src.read(1 << 22):
                    out.write(block)
                    last = block[-1:]
                if last != b"\n":
                    out.write(b"\n")
            print(f"added {part.name}", flush=True)
    shutil.move(tmp, dest)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    args = ap.parse_args()

    dest = args.out / "complaints.csv.zip"
    if dest.exists() and dest.stat().st_size > 0:
        with zipfile.ZipFile(dest) as zf, zf.open(_csv_member(zf)) as f:
            if NARRATIVE in io.TextIOWrapper(f, encoding="utf-8").readline():
                print(f"{dest} already exists, skipping download")
                return
        print(f"{dest} has no narratives (the post-Aug-2026 export): rebuilding it from the archive")
        dest.unlink()

    print(f"source: {ARCHIVE_PAGE}")
    parts = [download(ARCHIVE_BASE + name + ".zip", args.out / "archive" / f"{name}.zip")
             for name in ARCHIVE_PARTS]
    combine(parts, dest)
    print(f"saved to {dest} ({dest.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
