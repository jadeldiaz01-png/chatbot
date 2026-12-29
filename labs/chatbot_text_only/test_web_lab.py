import asyncio,html,json,re,unittest
from urllib.parse import urlencode
from web_lab import create_app
ORIGIN="https://lab.invalid"
def request(app,method,path,headers=(),body=b""):
    async def run():
        outgoing=[]; done=False
        async def receive():
            nonlocal done
            if done:return {"type":"http.disconnect"}
            done=True;return {"type":"http.request","body":body,"more_body":False}
        async def send(m):outgoing.append(m)
        scope={"type":"http","asgi":{"version":"3.0"},"http_version":"1.1","method":method,"scheme":"https","path":path,"raw_path":path.encode(),"query_string":b"","root_path":"","headers":[(b"host",b"lab.invalid")]+[(k.encode(),v.encode()) for k,v in headers],"client":("127.0.0.1",12345),"server":("lab.invalid",443)}
        await app(scope,receive,send)
        start=next(m for m in outgoing if m["type"]=="http.response.start")
        raw=b"".join(m.get("body",b"") for m in outgoing if m["type"]=="http.response.body")
        return start["status"],dict((k.decode(),v.decode()) for k,v in start["headers"]),raw.decode()
    return asyncio.run(run())
class WebTest(unittest.TestCase):
    def setUp(self):
        self.calls=[];self.app=create_app(lambda **kw:(self.calls.append(kw) or "respuesta <b>literal</b>"),enabled=True,model="gpt-5.6-luna")
    def start(self,app=None):
        status,h,s=request(app or self.app,"GET","/")
        self.assertEqual(status,200)
        self.assertIn("httponly",h["set-cookie"].lower())
        self.assertIn("samesite=strict",h["set-cookie"].lower())
        self.assertIn("secure",h["set-cookie"].lower())
        self.assertEqual(h["cache-control"],"no-store")
        return h["set-cookie"].split(";")[0],html.unescape(re.search(r'name="csrf" value="([^"]+)"',s).group(1))
    def post(self,cookie,csrf,text,origin=ORIGIN,app=None):
        return request(app or self.app,"POST","/chat",[("cookie",cookie),("origin",origin),("content-type","application/x-www-form-urlencoded")],urlencode({"csrf":csrf,"message":text}).encode())
    def test_web_roundtrip(self):
        cookie,token=self.start()
        status,h,s=self.post(cookie,token,"hola")
        self.assertEqual(status,200);self.assertIn("respuesta &lt;b&gt;literal&lt;/b&gt;",s);self.assertNotIn("respuesta <b>literal</b>",s)
        self.assertEqual(h["cache-control"],"no-store")
        self.assertEqual(self.calls[0]["input"],[{"role":"user","content":"hola"}])
    def test_session_isolation(self):
        a,x=self.start();b,y=self.start();self.assertNotEqual(a,b)
        self.post(a,x,"uno");self.post(b,y,"dos")
        self.assertEqual(self.calls[-1]["input"],[{"role":"user","content":"dos"}])
    def test_reject_wrong_origin_and_invalid_token(self):
        a,x=self.start();self.assertEqual(self.post(a,x,"hola","https://other.invalid")[0],403)
        self.assertEqual(self.post(a,"wrong","hola")[0],403);self.assertEqual(self.calls,[])
    def test_no_session_no_call(self):
        self.assertEqual(self.post("sid=unknown","x","hola")[0],403)
        self.assertEqual(self.calls,[])
    def test_overlong_body(self):
        a,x=self.start()
        self.assertEqual(self.post(a,x,"x"*4001)[0],400)
        self.assertEqual(self.post(a,x,"x"*30000)[0],413)
        self.assertEqual(self.calls,[])
    def test_off_default(self):
        app=create_app(lambda **kw:self.calls.append(kw))
        a,x=self.start(app)
        self.assertEqual(self.post(a,x,"hola",app=app)[0],503)
        self.assertEqual(self.calls,[])
    def test_capacity_bounded(self):
        app=create_app(lambda **kw:"ok",enabled=True,model="gpt-5.6-luna",session_limit=2)
        self.start(app);self.start(app);self.assertEqual(request(app,"GET","/")[0],503)
    def test_health_indicates_off_not_provider(self):
        status,h,s=request(self.app,"GET","/health")
        self.assertEqual(status,200);self.assertEqual(json.loads(s),{"status":"LAB_ONLY","provider":"SIMULATED","production":False})
    def test_method_and_nonform(self):
        a,x=self.start()
        self.assertEqual(request(self.app,"POST","/chat",[("cookie",a),("origin",ORIGIN),("content-type","application/json")],b"{}")[0],415)
        self.assertEqual(self.calls,[])
if __name__=="__main__":unittest.main()
