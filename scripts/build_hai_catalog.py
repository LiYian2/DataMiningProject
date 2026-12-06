#!/usr/bin/env python3
"""Extract the HAI 23.05 event catalog from the pinned official manual."""
import argparse
import csv
from datetime import date, timedelta
import hashlib
from pathlib import Path
import re
import subprocess

MANUAL_SHA256 = "0668345c4e80331b918fe17c81f8f363b13bd22886831d286e761bc62b71a556"
FIELDS = ("attack_id", "record", "start_minute", "manual_duration_seconds", "manual_targets", "notes")
EVENT = re.compile(r"^\s*(\d+)\s+(A\d{3})\s+(.*?)\s+(\d{1,2}:\d{2})\s+(\d+)\s*$")
COMPONENT = re.compile(r"^\s*A[PE]\d+\s+\S+\s+(.+?)\s*$")


def target_names(text):
    # The date column may occupy the same text line as the targets.
    return [name.strip() for name in re.split(r"\s{2,}", text.strip())[0].split(",") if name.strip()]


def catalog(text):
    lines = text.splitlines()
    rows = []
    day, previous = None, None
    for i, line in enumerate(lines):
        match = EVENT.fullmatch(line)
        if match is None:
            continue
        ordinal, event_id, body, clock, duration = match.groups()
        if int(ordinal) != len(rows) + 1:
            raise ValueError(f"Missing or out-of-order event row near {event_id}")
        record = int(event_id[1])
        hour, minute = map(int, clock.split(":"))
        minute_of_day = 60 * hour + minute
        if event_id in {"A101", "A201"}:
            day = date(2022, 8, 12 if record == 1 else 17)
        elif minute_of_day < previous:
            day += timedelta(days=1)
        previous = minute_of_day
        if body and body != "Aug.":
            targets = target_names(body.split(None, 2)[2])
        else:
            # The two rows of a combined event flank its ID/time/duration row.
            components = [COMPONENT.fullmatch(lines[j]) for j in (i - 1, i + 1)]
            if not all(components):
                raise ValueError(f"Expected two component rows for {event_id}")
            targets = [name for component in components for name in target_names(component[1])]
        # Retain the earlier transcription's visible spelling for this
        # non-scored setpoint. Poppler exposes the clipped leading characters.
        if event_id == "A232":
            targets = ["_B4002" if name == "P1_B4002" else name for name in targets]
        rows.append(dict(attack_id=event_id, record=record,
                         start_minute=f"{day} {hour:02d}:{minute:02d}",
                         manual_duration_seconds=int(duration),
                         manual_targets=";".join(targets), notes=""))
    expected = [f"A{n}" for n in (*range(101, 115), *range(201, 239))]
    if [row["attack_id"] for row in rows] != expected:
        raise ValueError("Extracted event IDs do not match the HAI 23.05 table")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manual", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with args.manual.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MANUAL_SHA256:
            raise ValueError("Expected the pinned HAI manual linked in README.md")
    text = subprocess.check_output(
        ["pdftotext", "-layout", "-f", "32", "-l", "33", str(args.manual), "-"],
        text=True, encoding="utf-8",
    )
    rows = catalog(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} events to {args.out}")


if __name__ == "__main__":
    main()
