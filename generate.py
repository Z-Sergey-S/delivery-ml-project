import random
from common import C, R, Path, sha, save


def snapshot(events, at):
    seen = [e for e in events if e["event"] < at and e["arrival"] < at]
    return max(seen, key=lambda e: e["event"])["load"]


def generate():
    rng = random.Random(C["seed"])
    start = 1767225600  # 01.01.2026 UTC
    splits, audit, i = {}, {}, 0
    for name, days in C["period_days"].items():
        rows = []
        end = start + days * 86400
        for j in range(days * C["daily"]):
            i += 1
            at = start + j * 86400 // C["daily"]
            km = rng.uniform(*C["distance_uniform"])
            if name == "stream" and j // C["daily"] in (3, 4):
                km = 800 + km / 5
            rain = rng.random() < C["rain_probability"]
            events = [dict(event=at-60, arrival=at-30, load=rng.uniform(*C["load_uniform"])),
                      dict(event=at-10, arrival=at+5, load=rng.random())]
            load = snapshot(events, at)
            y = 12 + .04*km + 18*load + 6*rain + rng.gauss(0, C["noise_sd"])
            y = min(168, max(1, y))
            delivered = at + y*3600
            rows.append(dict(id=i, user=i, at=at, events=events, km=km,
                             weather="rain" if rain else "dry", hours=y,
                             delivered=delivered, available=delivered+rng.randint(1,3600)))
        path = Path("generated") / (name+".json")
        save(path, rows)
        closed = [r for r in rows if mature(r, end)]
        audit[name] = dict(start=start, end_exclusive=end, rows=len(rows), ready=len(closed),
                           excluded=len(rows)-len(closed), sha256=sha(path))
        splits[name] = rows if name == "stream" else closed
        start = end
    save(R/"data.json", audit)
    return splits


def mature(r, cutoff):
    day_end = (r["at"]//86400+1)*86400
    return day_end + C["horizon_hours"]*3600 <= cutoff and r["available"] <= cutoff


def features(r):
    return [r["km"], snapshot(r["events"], r["at"]), int(r["weather"]=="rain")]
