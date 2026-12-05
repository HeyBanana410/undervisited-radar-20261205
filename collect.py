"""Collect daily public Roblox universe metrics. Run once per UTC day with the same IDs."""
import argparse
import datetime as dt
import json
import urllib.request
from pathlib import Path
from main import slope


def collect(ids, history, output):
    today = dt.datetime.now(dt.timezone.utc).date()
    saved = json.loads(history.read_text()) if history.exists() else {}
    games = []
    for offset in range(0, len(ids), 50):
        batch = ",".join(map(str, ids[offset:offset + 50]))
        with urllib.request.urlopen("https://games.roblox.com/v1/games?universeIds=" + batch, timeout=20) as response:
            records = json.load(response)["data"]
        for row in records:
            key = str(row["id"])
            series = saved.setdefault(key, {})
            visits, favs = row["visits"], row["favoritedCount"]
            series[today.isoformat()] = [visits, favs]
            recent = []
            for lag in range(15):
                day = (today - dt.timedelta(days=lag)).isoformat()
                if day not in series:
                    break
                recent.append(series[day])
            recent.reverse()
            if len(recent) < 2:
                continue
            games.append(dict(id=key, name=row["name"], creator=row["creator"]["name"],
                              visits=visits, favorites=favs, avg_session_min=None,
                              days_since_release=max(1,(today-dt.date.fromisoformat(row["created"][:10])).days+1),
                              daily_visits=[max(0,b[0]-a[0]) for a,b in zip(recent,recent[1:])],
                              conversion_slope=slope([(f+4)/(v+100) for v,f in recent])))
    temporary = history.with_suffix(".tmp")
    temporary.write_text(json.dumps(saved))
    temporary.replace(history)
    output.write_text(json.dumps(dict(snapshot_date=today.isoformat(), games=games)), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", type=int, nargs="+")
    parser.add_argument("--history", type=Path, default=Path("history.json"))
    parser.add_argument("--output", type=Path, default=Path("snapshot.in"))
    args = parser.parse_args()
    collect(sorted(set(args.ids)), args.history, args.output)
