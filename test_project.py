import unittest
import time
import json
import threading
from http.client import HTTPConnection
from generate import snapshot, features, mature
from service import server, forecast, payload
from replay import check, bucket, switch
from common import A, save, sha, Path
from model import predict
from tempfile import TemporaryDirectory
from unittest.mock import patch


class Contract(unittest.TestCase):
    def setUp(self):
        self.m = dict(version="v1", schema=["km","load","rain"], mode="full", degree=1,
                      coef=[12,40,18,6], radius=5, fallback=.5)
        self.r = dict(id=1, at=100, km=100, weather="dry",
                      events=[dict(event=90,arrival=91,load=.5)])
        self.body = payload(self.r)

    def test_past(self):
        expected = predict(self.m,features(self.r))
        self.r["events"].extend([dict(event=99,arrival=101,load=1),
                                 dict(event=101,arrival=99,load=0)])
        self.assertEqual(predict(self.m,features(self.r)),expected)

    def test_maturity(self):
        r = dict(at=0,available=9000)
        self.assertFalse(mature(r,193*3600-1))
        self.assertTrue(mature(r,193*3600))

    def test_timeout(self):
        out = forecast(self.m,self.body,lambda k: time.sleep(.1))
        self.assertEqual(out["reason"],"timeout")
        self.assertEqual(out["hours"],25)

    def test_http(self):
        with server(self.m,[self.r]) as api:
            threading.Thread(target=api.serve_forever,daemon=True).start()
            for body,code in [(dict(reversed(list(self.body.items()))),200),
                              (dict(self.body,weather="fog"),422),({},422)]:
                conn = HTTPConnection(*api.server_address,timeout=2)
                conn.request("POST","/predict",json.dumps(body))
                response = conn.getresponse()
                self.assertEqual(response.status,code)
                data = json.loads(response.read())
                if code==200:
                    self.assertEqual(data["hours"],predict(self.m,features(self.r)))
                conn.close()
            api.shutdown()

    def test_gate(self):
        self.assertEqual(check("v2",49,3,200,0)[1],"hold")
        self.assertEqual(check("v2",100,1,100,5)[1],"pass")
        self.assertEqual(check("v2",100,0,101,0)[0],"v1")
        self.assertEqual(check("v2",100,0,20,6)[0],"v1")

    def test_rollback(self):
        with TemporaryDirectory() as tmp, patch("service.A",Path(tmp)), patch("replay.A",Path(tmp)):
            files = {}
            for v in ("v1","v2"):
                path = Path(tmp)/(v+".json")
                save(path,dict(self.m,version=v,data=v, fallback=.5 if v=="v1" else .7))
                files[v] = sha(path)
            save(Path(tmp)/"manifest.json",files)
            switch("v2")
            restored = switch(check("v2",100,2,50,0)[0])
            self.assertEqual(restored,dict(self.m,data="v1"))
            self.assertEqual((Path(tmp)/"active.txt").read_text(),"v1")
            path.write_text("{}")
            with self.assertRaises(ValueError):
                switch("v2")
            self.assertEqual((Path(tmp)/"active.txt").read_text(),"v1")
