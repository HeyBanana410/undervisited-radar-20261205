"""Rank one week's candidates using only observations available at its cutoff."""
import json
import math
import os
import heapq
from pathlib import Path
from statistics import median, mean


def slope(values):
    center = (len(values) - 1) / 2
    variance = sum((i - center) ** 2 for i in range(len(values)))
    return sum((i - center) * v for i, v in enumerate(values)) / variance if variance else 0


def rank(games, training=False):
    drift = []
    candidates = {}
    for game in games:
        if not isinstance(game, dict):
            continue
        visits = game.get("visits")
        days = game.get("daily_visits")
        if type(visits) != int or visits < 0 or not days or not isinstance(days, list):
            continue
        if any(type(v) != int or v < 0 for v in days):
            continue
        if visits >= 25000:
            drift.append(math.log((1 + sum(days[-3:])) / (1 + sum(days[:3]))))
            continue
        ident = game.get("id")
        if not isinstance(ident, str) or not ident:
            continue
        age = game.get("days_since_release") or len(days)
        if type(age) != int or age < 1:
            continue
        active = days[-age:]
        volume = sum(active)
        if not visits or not volume:
            continue
        logs = [math.log1p(v) for v in active]
        growth = .75 * slope(logs) + .25 * slope(logs[-7:])
        confidence = volume / (volume + len(active))
        growth = max(-.13, min(.19, growth)) * min(1, (len(logs)-1)/6) * confidence
        conversion = ((game.get("favorites") or 0) + 4) / (visits + 100)
        quality = min(.15, conversion) * 11 + (game.get("avg_session_min") or 0) * .057
        rate_change = max(-.01, min(.01, game.get("conversion_slope") or 0))
        launch = max(0, 1 - age / 12) * (1 - visits / 25000)
        features = [mean(logs[-3:]), growth, quality, launch, conversion, game.get("avg_session_min") or 0,
                    math.log1p(age), math.log1p(visits), slope(logs[-7:]), slope(logs),
                    max(logs)-mean(logs[-3:]), max(logs)-median(logs), mean(logs), logs[-1]]
        candidates[ident] = (features, rate_change)
    trend = median(drift) if len(drift) >= 8 else 0
    count = 0 if trend < -.18 else 3 if trend < -.035 else 10 if trend > .12 else 7
    rows = {key: (values + [trend], change) for key, (values, change) in candidates.items()}
    if training:
        return rows
    def forecast(key):
        values, change = rows[key]
        total = 25 * change
        for tree in forest:
            while isinstance(tree, list):
                column, threshold, left, right = tree
                tree = left if values[column] <= threshold else right
            total += tree
        return -total, key
    return heapq.nsmallest(count, rows, key=forecast)


if __name__ == "__main__":
    forest = json.loads(Path(__file__).with_name("weights.json").read_text())
    out = Path(os.getenv("MAKEFUN_OUTPUT_DIR", "/output"))
    for case in Path(os.getenv("MAKEFUN_INPUT_DIR", "/input")).glob("*.in"):
        games = json.loads(case.read_text(encoding="utf-8-sig")).get("games") or []
        (out / case.with_suffix(".out").name).write_text(json.dumps({"ranked": rank(games)}), encoding="utf-8")


