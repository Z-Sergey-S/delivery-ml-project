import math
import statistics as st
import random
from generate import features
from common import C


def basis(x, degree):
    km, load, rain = x
    a = [1., km/1000, load, rain]
    if degree == 2:
        a.extend([a[1]**2, load**2, a[1]*load, a[1]*rain, load*rain])
    return a


def solve(matrix):
    # Нормальные уравнения с выбором ведущей строки.
    for i in range(len(matrix)):
        j = max(range(i,len(matrix)), key=lambda k: abs(matrix[k][i]))
        matrix[i], matrix[j] = matrix[j], matrix[i]
        pivot = matrix[i][i]
        matrix[i] = [v/pivot for v in matrix[i]]
        for j, row in enumerate(matrix):
            if j != i:
                matrix[j] = [a-row[i]*b for a,b in zip(row,matrix[i])]
    return [r[-1] for r in matrix]


def fit(rows, degree):
    if not degree:
        return [st.median(r["hours"] for r in rows)]
    design = [basis(features(r), degree)+[r["hours"]] for r in rows]
    cols = list(zip(*design))
    return solve([[math.sumprod(x,y) for y in cols] for x in cols[:-1]])


def predict(m, x):
    if m["mode"] == "compact":
        return math.sumprod(m["coef"], [1., *x])
    return math.sumprod(m["coef"], basis(x, m["degree"])[:len(m["coef"])])


def calibrate(m, rows):
    errors = sorted(abs(predict(m, features(r))-r["hours"]) for r in rows)
    m["radius"] = errors[math.ceil(.9*(len(errors)+1))-1]
    return m


def bounds(m, p):
    return max(1, p-m["radius"]), min(168, p+m["radius"])


def metrics(m, rows):
    errors, widths, covered = [], [], 0
    for r in rows:
        p = predict(m, features(r))
        lo, hi = bounds(m, p)
        errors.append(r["hours"]-p)
        widths.append(hi-lo)
        covered += lo <= r["hours"] <= hi
    late = [e for e in errors if e > 0]
    return dict(n=len(rows), mae=st.mean(map(abs,errors)), late=len(late),
                late_mean=st.mean(late) if late else 0, shortfall=sum(late)/len(rows),
                rain=sum(r["weather"]=="rain" for r in rows),
                coverage=covered/len(rows), covered=covered, width=st.mean(widths))


def evaluate(base, m, rows):
    groups = dict(all=rows, far=[r for r in rows if r["km"]>=C["far"]],
                  rain=[r for r in rows if r["weather"]=="rain"],
                  busy=[r for r in rows if features(r)[1]>=C["busy"]])
    result = {}
    rng = random.Random(C["seed"])
    for key, group in groups.items():
        diff = [abs(predict(base,features(r))-r["hours"])-abs(predict(m,features(r))-r["hours"]) for r in group]
        draws = sorted(sum(rng.choices(diff,k=len(diff)))/len(diff) for _ in range(C["resamples"]))
        result[key] = dict(baseline=metrics(base,group), selected=metrics(m,group),
                           gain=st.mean(diff), ci95=[draws[int(len(draws)*q)] for q in (.025,.975)])
    return result


def eligible(q):
    return q["mae"] <= C["max_mae"] and q["coverage"] >= C["min_coverage"] and q["width"] <= C["max_width"]
