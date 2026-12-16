from common import C, R, A, save, json, sha
from generate import generate, features, mature
from train import train, bundle, persist
from model import eligible, evaluate, calibrate, metrics, predict
from benchmark import measure, passes
from replay import replay, switch
from service import load


def main():
    d = generate()
    base, m, fast = train(d)
    bench = {}
    for model in (m,fast):
        bench[model["version"]] = measure(model,d["valid"],d["valid"])
    save(R/"benchmark.json",bench)
    parity = max(abs(predict(m,features(r))-predict(fast,features(r))) for r in d["valid"])
    assert passes(bench["v1"]) and eligible(bench["v1"]["quality"])
    allow = passes(bench["v2"]) and parity < 1e-9 and eligible(bench["v2"]["quality"])
    save(R/"freeze.json",dict(version="v1",candidate_allowed=allow,parity=parity,
                              sha256=sha(A/"v1.json")))
    save(R/"test.json",evaluate(base,m,d["test"]))
    replay(d["stream"],allow)
    retrain(d)


def retrain(d):
    audit = json.loads((R/"data.json").read_text())
    cutoff = audit["update_cal"]["start"]
    recent = [r for r in d["stream"] if mature(r,cutoff)]
    data = {k:audit[k]["sha256"] for k in ("train","valid","cal","stream","update_cal")}
    rows = d["train"]+d["valid"]+d["cal"]+recent
    new = calibrate(bundle(rows,1,"v3",data),d["update_cal"])
    persist(new)
    old = load((A/"active.txt").read_text())
    before = metrics(old,d["update_eval"])
    bench = measure(new,d["valid"],d["update_eval"])
    after = bench["quality"]
    accept = eligible(after) and passes(bench) and before["mae"]-after["mae"] > C["min_gain"]
    if accept:
        switch("v3")
    save(R/"update.json",dict(train=len(rows),recent=len(recent),old=before,
                             candidate=bench,accepted=accept,active=(A/"active.txt").read_text()))


if __name__ == "__main__":
    main()
