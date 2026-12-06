#!/usr/bin/env python3
"""Resume the SO UPS hourly generation archive in the CSV beside this script."""

import argparse
import csv
import fcntl
import json
import math
import os
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "ural_generation_hourly.csv"
STATE = ROOT / ".ural-download"
SPOOL = STATE / "pages"
SOURCE = (
    "https://www.so-ups.ru/functioning/ees/oes-ural/"
    "oes-ural-indicators/oes-ural-gen-consump-hour/"
)
START, END = date(2024, 1, 1), date(2026, 12, 1)
DATES = [START + timedelta(days=i) for i in range((END - START).days)]
FIELDS = ("timestamp_msk", "generation_mw", "snapshot")


def url_for(day, full_form=False):
    query = {}
    if full_form:
        query.update({"tx_mscdugraph_pi[controller]": "Graph", "tx_mscdugraph_pi[action]": "fullview"})
    query["tx_mscdugraph_pi[viewDate]"] = str(day)
    return SOURCE + "?" + urlencode(query)


class HourlyChart(HTMLParser):
    def __init__(self):
        super().__init__()
        self.charts = []

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if tag == "div" and "big-chart" in attrs.get("class", "").split() and attrs.get("data-type") == "4":
            self.charts.append(attrs)


def parse_day(html, day):
    parser = HourlyChart()
    parser.feed(html)
    if len(parser.charts) != 1:
        raise ValueError("expected one hourly chart")
    chart = parser.charts[0]
    if chart.get("data-date") != str(day) or chart.get("data-source") != "ОЭС УРАЛА":
        raise ValueError("wrong date or region")
    labels = chart["data-datax"].split(",")
    values = chart["data-datay1"].split(",")
    expected = [f"{day} {hour}:00" for hour in range(24)]
    if len(labels) != 24 or len(values) != 24 or set(labels) != set(expected):
        raise ValueError("expected 24 distinct hourly observations")
    power = dict(zip(labels, map(float, values)))
    if not all(math.isfinite(value) for value in power.values()):
        raise ValueError("nonfinite power")
    return [power[label] for label in expected]


def load_days():
    if not CSV.exists():
        return {}
    values = defaultdict(dict)
    snapshots = {}
    with CSV.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            stamp = datetime.fromisoformat(row["timestamp_msk"])
            day, hour = stamp.date(), stamp.hour
            value = float(row["generation_mw"])
            if (
                hour in values[day] or stamp.minute or stamp.second or stamp.microsecond
                or stamp.utcoffset() != timedelta(hours=3) or not math.isfinite(value)
            ):
                raise ValueError(f"invalid or duplicate CSV record at {stamp}")
            values[day][hour] = value
            if snapshots.setdefault(day, row["snapshot"]) != row["snapshot"]:
                raise ValueError(f"inconsistent CSV snapshot for {day}")
    return {day: ([hours[h] for h in range(24)], snapshots[day]) for day, hours in values.items()}


def save_days(days):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=ROOT, delete=False) as temp:
        writer = csv.writer(temp, lineterminator="\n")
        writer.writerow(FIELDS)
        for day, (values, snapshot) in sorted(days.items()):
            writer.writerows(
                (f"{day}T{hour:02d}:00:00+03:00", format(value, ".15g"), snapshot)
                for hour, value in enumerate(values)
            )
        os.fchmod(temp.fileno(), 0o644)
    os.replace(temp.name, CSV)


class Pace:
    def __init__(self, gap):
        self.gap = gap
        self.rejected = 0.0
        self.successes = 0
        self.failures = 0

    def success(self):
        self.failures = 0
        self.successes += 1
        if self.successes < 6:
            return
        self.successes = 0
        target = (self.gap + self.rejected) / 2 if self.rejected else self.gap * 0.7
        if self.gap - target >= 0.05:
            self.gap = max(0.1, round(target, 2))

    def failure(self, limited):
        self.successes = 0
        self.failures += 1
        if limited or self.failures >= 2:
            self.rejected = min(self.gap, 29.8)
            self.gap = min(30.0, round(self.gap * 1.8 + 0.1, 2))
            self.failures = 0


def retry_after(value):
    if not value:
        return 0
    try:
        return max(0, int(value))
    except ValueError:
        try:
            return max(0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError):
            return 0


def download(days, gap):
    pace = Pace(gap)
    for pass_number in (1, 2):
        wanted = [day for day in DATES if day not in days]
        print(f"Проход {pass_number}, осталось {len(wanted)} суток", flush=True)
        for day in wanted:
            for full_form in (False, True):
                sleep(pace.gap)
                try:
                    with urlopen(url_for(day, full_form), timeout=15) as response:
                        values = parse_day(response.read().decode("utf-8"), day)
                except HTTPError as error:
                    print(f"{day} HTTP {error.code}, пауза {pace.gap:.2f} с", flush=True)
                    if error.code == 403:
                        raise SystemExit("Сервер отклонил доступ (403).")
                    if error.code in (429, 500, 502, 503, 504):
                        pace.failure(error.code == 429)
                        sleep(retry_after(error.headers.get("Retry-After")))
                except (URLError, TimeoutError, ValueError, KeyError) as error:
                    print(f"{day} {error}, пауза {pace.gap:.2f} с", flush=True)
                    pace.failure(False)
                    if pace.gap >= 30 and isinstance(error, URLError):
                        raise SystemExit("Сеть недоступна на нескольких попытках подряд.")
                else:
                    days[day] = (values, "archive")
                    save_days(days)
                    pace.success()
                    print(f"{day} OK | {len(days)}/{len(DATES)} суток | пауза {pace.gap:.2f} с", flush=True)
                    break


def prepare(days, limit, full_form):
    wanted = [day for day in DATES if day not in days]
    if limit is not None:
        wanted = wanted[:limit]
    config = STATE / "requests.curl"
    with config.open("w", encoding="utf-8") as output:
        for day in wanted:
            output.write(f"url = {json.dumps(url_for(day, full_form))}\n")
            output.write(f"output = {json.dumps(str(SPOOL / f'{day}.html'))}\n")
    print(f"{len(wanted)} запросов в {config}", flush=True)


def collect(days, idle_seconds):
    last_progress = monotonic()
    print(f"Сборщик CSV запущен | {len(days)}/{len(DATES)} суток", flush=True)
    while monotonic() - last_progress < idle_seconds or idle_seconds == 0:
        imported = []
        for path in sorted(SPOOL.glob("????-??-??.html")):
            day = date.fromisoformat(path.stem)
            if day in days:
                path.unlink(missing_ok=True)
                continue
            try:
                values = parse_day(path.read_text(encoding="utf-8"), day)
            except (OSError, ValueError, KeyError):
                continue
            days[day] = (values, "archive")
            imported.append(path)
        if imported:
            save_days(days)
            for path in imported:
                path.unlink(missing_ok=True)
            last_progress = monotonic()
            print(f"+{len(imported)} суток | всего {len(days)}/{len(DATES)}", flush=True)
        if all(day in days for day in DATES) or idle_seconds == 0:
            break
        sleep(2)
    print(f"Сборщик завершился | {len(days)}/{len(DATES)} суток", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("download", "prepare", "collect"), nargs="?", default="download")
    parser.add_argument("--gap", type=float, default=2.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--full-form", action="store_true")
    parser.add_argument("--idle-seconds", type=float, default=600)
    args = parser.parse_args()
    SPOOL.mkdir(parents=True, exist_ok=True)
    if args.mode == "prepare":
        prepare(load_days(), args.limit, args.full_form)
        return
    with (STATE / "writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("CSV уже обновляется другим процессом.")
        days = load_days()
        if args.mode == "collect":
            collect(days, args.idle_seconds)
        else:
            download(days, min(30, max(0.1, args.gap)))


if __name__ == "__main__":
    main()
