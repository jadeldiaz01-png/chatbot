import asyncio,html,re,threading,unittest
from urllib.parse import urlencode
from web_lab import create_app
async def call(app,method,path,headers=(),body=b""):
    messages=[];done=False
    async def receive():
        nonlocal done
        if done:return {"type":"http.disconnect"}
        done=True;return {"type":"http.request","body":body,"more_body":False}
    async def send(m):messages.append(m)
    await app({"type":"http","asgi":{"version":"3.0"},"http_version":"1.1","method":method,"scheme":"https","path":path,"raw_path":path.encode(),"query_string":b"","root_path":"","headers":[(b"host",b"lab.invalid")]+[(k.encode(),v.encode()) for k,v in headers],"client":("127.0.0.1",12345),"server":("lab.invalid",443)},receive,send)
    start=next(m for m in messages if m["type"]=="http.response.start")
    return start["status"],dict((k.decode(),v.decode()) for k,v in start["headers"]),b"".join(m.get("body",b"") for m in messages if m["type"]=="http.response.body").decode()
async def session(app):
    status,h,body=await call(app,"GET","/")
    assert status==200
    return h["set-cookie"].split(";")[0],html.unescape(re.search(r'name="csrf" value="([^"]+)"',body).group(1))
async def submit(app,s,text):
    c,t=s
    return await call(app,"POST","/chat",[("cookie",c),("origin","https://lab.invalid"),("content-type","application/x-www-form-urlencoded")],urlencode({"csrf":t,"message":text}).encode())

class Concurrency(unittest.IsolatedAsyncioTestCase):
    async def test_busy_and_health(self):
        started=threading.Event();release=threading.Event();calls=[]
        def fake(**kw):
            calls.append(kw);started.set();release.wait(.5);return "simulado"
        app=create_app(fake,enabled=True,model="gpt-5.6-luna")
        s=await session(app); first=asyncio.create_task(submit(app,s,"uno"))
        try:
            for _ in range(30):
                if started.is_set():break
                await asyncio.sleep(.005)
            self.assertTrue(started.is_set())
            self.assertFalse(first.done(),"slow provider blocked the loop")
            self.assertEqual((await call(app,"GET","/health"))[0],200)
            self.assertEqual((await submit(app,s,"dos"))[0],503)
            self.assertEqual(len(calls),1)
        finally:release.set();await first
        self.assertEqual((await submit(app,s,"tres"))[0],200)
    async def test_global_limit_and_cancel(self):
        started=threading.Event();release=threading.Event();calls=[]
        def fake(**kw):
            calls.append(kw);started.set();release.wait(.5);return "simulado"
        app=create_app(fake,enabled=True,model="gpt-5.6-luna",work_limit=1)
        a=await session(app);b=await session(app)
        first=asyncio.create_task(submit(app,a,"uno"))
        try:
            for _ in range(30):
                if started.is_set():break
                await asyncio.sleep(.005)
            self.assertTrue(started.is_set());self.assertFalse(first.done())
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):await first
            self.assertEqual((await submit(app,b,"dos"))[0],503)
            self.assertEqual(len(calls),1)
        finally:release.set()
        for _ in range(30):
            await asyncio.sleep(.005)
            if (await submit(app,b,"tres"))[0]==200:break
        else:self.fail("capacity not released")
        self.assertEqual(len(calls),2)
