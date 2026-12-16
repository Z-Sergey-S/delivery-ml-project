import hashlib
import csv
import time
from common import C, R, A, json, save
from benchmark import percentile
from generate import mature
from service import load, forecast, payload, store


def bucket(user):
    return int.from_bytes(hashlib.sha256(str(user).encode()).digest()[:8],"big") < 2**62


def check(version, n, errors, p95, degraded):
    if n < 50:
        return version, "hold"
    if errors/n > .01 or p95 > C["p95_ms"] or degraded/n > .05:
        return "v1", "rollback" if version != "v1" else "investigate"
    return version, "pass"


def switch(version):
    model = load(version)
    temp = A/"active.tmp"
    temp.write_text(version)
    temp.replace(A/"active.txt")
    return model


def replay(rows, allow=True):
    stable = switch("v1")
    candidate = load("v2")
    phase = "shadow"
    lookup = store(rows)
    logs, windows, cohorts = [], [], []
    for day in range(1,21):
        part = rows[(day-1)*C["daily"]:day*C["daily"]]
        far = sum(r["km"] >= C["far"] for r in part)
        drift = far/len(part) > .4
        stats = {"v1":[], "v2":[]}
        actual = []
        for r in part:
            selected = phase=="canary" and bucket(r["user"])
            versions = [candidate] if selected else [stable]
            if phase=="shadow":
                versions.append(candidate)
            for i,m in enumerate(versions):
                body = payload(r)
                if day == 6 and m["version"]=="v2":
                    del body["weather"]
                start = time.perf_counter_ns()
                try:
                    output = forecast(m,body,lookup)
                    json.dumps(output)
                    error = 0
                except ValueError:
                    output = dict(hours=None,degraded=False,reason="missing_weather")
                    error = 1
                ms = (time.perf_counter_ns()-start)/1e6
                record = dict(day=day,id=r["id"],version=m["version"],shadow=bool(i),
                              error=error,ms=ms,degraded=output["degraded"],
                              reason=output["reason"],prediction=output["hours"])
                stats[m["version"]].append(record)
                logs.append(record)
                if not i:
                    actual.append((r,record))
        before = phase
        window = dict(day=day,phase=phase,far=far,n=len(part),
                      drift=drift,action="audit_inputs" if drift else "observe")
        for version, group in stats.items():
            if not group:
                continue
            n = len(group)
            errors = sum(x["error"] for x in group)
            missing = sum(x["reason"] is not None for x in group)
            p95 = percentile([x["ms"] for x in group])
            target, result = check(version,n,errors,p95,sum(x["degraded"] for x in group))
            window[version] = dict(n=n,errors=errors,missing=missing,p95=p95,decision=result)
            if result=="rollback":
                stable = switch(target)
                phase = "restored"
                window["action"] = "rollback"
        if before=="shadow" and allow and all(window[v]["decision"]=="pass" for v in stats):
            phase = "canary"
            window["action"] = "start_25pct"
        window["next"] = phase
        windows.append(window)
        for days in (20,29):
            cutoff = rows[0]["at"]+days*86400
            known = sum(r["available"]<=cutoff for r,_ in actual)
            closed = all(mature(r,cutoff) for r,_ in actual)
            losses = [abs(r["hours"]-x["prediction"]) for r,x in actual
                      if closed and not x["error"]]
            cohorts.append(dict(day=day,as_of=cutoff,n=len(part),known=known,
                                coverage=known/len(part),ready=closed,scored=len(losses),
                                mae=sum(losses)/len(losses) if losses else None))
    save(R/"windows.json",windows)
    for name, data in [("requests", logs),("cohorts",cohorts)]:
        with (R/(name+".csv")).open("w",newline="") as out:
            writer = csv.DictWriter(out,fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    return windows


if __name__ == "__main__":
    from generate import generate
    from benchmark import passes
    bench = json.loads((R/"benchmark.json").read_text())
    print(replay(generate()["stream"], passes(bench["v2"]))[:7])
