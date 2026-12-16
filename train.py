import statistics as st
from common import A, R, C, save, sha, code_id, json
from generate import features
from model import fit, calibrate, metrics, predict


def bundle(rows, degree, version, data):
    return dict(version=version, mode="full", schema=["km","load","rain"],
                transform="km/1000, load, weather==rain", degree=degree,
                coef=fit(rows,degree), fallback=st.median(features(r)[1] for r in rows),
                data=data, code=code_id(), radius=0)


def persist(m):
    dest = A/(m["version"]+".json")
    save(dest,m)
    path = A/"manifest.json"
    hashes = json.loads(path.read_text()) if path.exists() else {}
    hashes[m["version"]] = sha(dest)
    save(path,hashes)


def train(d):
    audit = json.loads((R/"data.json").read_text())
    data = {k:audit[k]["sha256"] for k in ("train","valid","cal")}
    ladder = [bundle(d["train"],i,"v1",data) for i in range(3)]
    scores = [metrics(m,d["valid"])["mae"] for m in ladder]
    best = 0
    for i in (1,2):
        if scores[i] + C["min_gain"] < scores[best]:
            best = i
    save(R/"choice.json",dict(valid_mae=scores,degree=best,code=code_id()))
    base = calibrate(ladder[0],d["cal"])
    m = calibrate(ladder[best],d["cal"])
    persist(m)
    if best != 1:
        raise ValueError("Linear folding requires a linear winner")
    weights = m["coef"].copy()
    weights[1] /= 1000
    fast = dict(m,version="v2",mode="compact",transform="km, load, weather==rain",coef=weights)
    persist(fast)
    return base,m,fast
