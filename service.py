import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from common import A, C, Path, sha
from generate import snapshot
from model import predict, bounds

pool = ThreadPoolExecutor(4)


def load(version):
    path = A/(version+".json")
    if sha(path) != json.loads((A/"manifest.json").read_text())[version]:
        raise ValueError("Bundle checksum mismatch")
    m = json.loads(path.read_text())
    if m["schema"] != ["km","load","rain"] or m["version"] != version:
        raise ValueError("Bundle mismatch")
    return m


def payload(r):
    return dict(order_id=r["id"], km=r["km"], weather=r["weather"])


def store(rows):
    index = {r["id"]: (r["events"],r["at"]) for r in rows}
    return lambda key: snapshot(*index[key])


def forecast(m, body, lookup):
    if not isinstance(body,dict) or set(body) != {"order_id","km","weather"}:
        raise ValueError("fields")
    km, weather, key = body["km"], body["weather"], body["order_id"]
    if (type(km) not in (int,float) or not 0 <= km <= 1000 or
            weather not in ("dry","rain") or type(key) is not int or key < 1):
        raise ValueError("invalid input")
    reason = None
    task = pool.submit(lookup,key)
    try:
        value = task.result(timeout=.020)
        if not 0 <= value <= 1:
            raise ValueError("load")
    except (TimeoutError, KeyError, OSError, ValueError, TypeError) as exc:
        task.cancel()
        reason = "timeout" if isinstance(exc,TimeoutError) else "missing_load"
        value = m["fallback"]
    p = predict(m,[km,value,int(weather=="rain")])
    return dict(order_id=key, version=m["version"], hours=p, interval=bounds(m,p),
                degraded=bool(reason), reason=reason)


def server(m, rows, port=0):
    lookup = store(rows)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def do_POST(self):
            if self.path != "/predict":
                return self.send_error(404)
            try:
                n = int(self.headers.get("Content-Length",0))
                if not 0 < n <= 2048:
                    raise ValueError("size")
                result = forecast(m,json.loads(self.rfile.read(n)),lookup)
                status = 200
            except ValueError:
                status, result = 422, {"error":"invalid input"}
            data = json.dumps(result,allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return ThreadingHTTPServer(("127.0.0.1",port),Handler)


if __name__ == "__main__":
    rows = json.loads(Path("generated/stream.json").read_text())
    m = load((A/"active.txt").read_text().strip())
    print("POST http://127.0.0.1:8000/predict",payload(rows[0]),flush=True)
    server(m,rows,8000).serve_forever()
