import csv
import json
import time
import platform
import threading
import tracemalloc
from http.client import HTTPConnection
from concurrent.futures import ThreadPoolExecutor
from common import C, A, R
from model import predict, metrics
from generate import features
from service import server, payload


def percentile(values, q=.95):
    import math
    return sorted(values)[math.ceil(len(values)*q)-1]


def summary(ms):
    return dict(median_ms=percentile(ms,.5), p95_ms=percentile(ms))


def measure(m, rows, quality):
    name = m["version"]
    path = A/(name+".json")
    tracemalloc.start()
    copy = json.loads(path.read_bytes())
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert m == copy
    api = server(m,rows)
    thread = threading.Thread(target=api.serve_forever,daemon=True)
    thread.start()
    url = api.server_address
    clock = time.perf_counter

    def request(i, due):
        conn = HTTPConnection(*url, timeout=2)
        start = clock()
        try:
            conn.request("POST","/predict",json.dumps(payload(rows[i])))
            response = conn.getresponse()
            body = json.loads(response.read())
            end = clock()
            ok = response.status == 200 and not body["degraded"] and body["version"] == name
            if ok:
                assert abs(body["hours"]-predict(m,features(rows[i]))) < 1e-9
            return [i, (start-due)*1000,(end-start)*1000,(end-due)*1000,int(not ok)]
        except OSError:
            return [i,(start-due)*1000,(clock()-start)*1000,(clock()-due)*1000,1]
        finally:
            conn.close()

    raw, micro, runs = [], [], []
    try:
        for i in range(10):
            request(i,clock())
        with ThreadPoolExecutor(4) as clients:
            for run in range(3):
                futures = []
                t0 = clock()
                for i in range(40):
                    due = t0+i/C["qps"]
                    time.sleep(max(0,due-clock()))
                    futures.append(clients.submit(request,run*40+i,due))
                sample = [f.result() for f in futures]
                elapsed = clock()-t0
                raw.extend([[run,*s] for s in sample])
                runs.append(dict(seconds=elapsed,completed=len(sample),errors=sum(s[-1] for s in sample),
                                 **summary([s[3] for s in sample])))
    finally:
        api.shutdown()
        api.server_close()
        thread.join()
    x = [features(r) for r in rows[:120]]
    for _ in range(20):
        predict(m,x[0])
    for repeat in range(3):
        for i,v in enumerate(x):
            start = time.perf_counter_ns()
            predict(m,v)
            micro.append([repeat,i,time.perf_counter_ns()-start])
    for suffix,header,values in [("http","run,index,lag_ms,http_ms,total_ms,error",raw),
                                 ("model","run,index,ns",micro)]:
        with (R/f"{name}_{suffix}.csv").open("w",newline="") as out:
            writer = csv.writer(out)
            writer.writerow(header.split(","))
            writer.writerows(values)
    return dict(runs=runs,bytes=path.stat().st_size,heap_bytes=current,peak_load_bytes=peak,
                model=summary([s[-1]/1e6 for s in micro]),http=summary([s[4] for s in raw]),
                errors=sum(s[-1] for s in raw),quality=metrics(m,quality),
                os=platform.platform(),cpu=platform.processor(),python=platform.python_version())


def passes(report):
    return all(r["p95_ms"] <= C["p95_ms"] and r["errors"]/r["completed"] <= .01
               for r in report["runs"])
