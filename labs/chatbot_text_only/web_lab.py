"""Private, in-process only web experiment; no network/provider loader or live key."""
import asyncio
import html
import re
import secrets
import time
from urllib.parse import parse_qs
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route
from core import Session

ORIGIN = "https://lab.invalid"
BODY_LIMIT = 24 * 1024
TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")
HEADERS = {
    "Cache-Control":"no-store",
    "Content-Security-Policy":"default-src 'none'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options":"nosniff",
    "Referrer-Policy":"no-referrer",
}
def create_app(fake_submit=None, *, enabled=False, model=None, session_limit=64, ttl_seconds=900, work_limit=4):
    if not 1<=session_limit<=256 or not 1<=ttl_seconds<=3600 or type(work_limit) is not int or not 1<=work_limit<=8:
        raise ValueError("invalid laboratory bounds")
    sessions={}
    busy=set()
    def purge():
        now=time.monotonic()
        for sid in list(sessions):
            if sid not in busy and now-sessions[sid][0]>=ttl_seconds:
                del sessions[sid]
    def page(entry, *, status=200, message=""):
        _,token,session=entry
        history="".join("<p><strong>"+html.escape(x["role"])+"</strong>: "+html.escape(x["content"])+"</p>" for x in session.messages)
        return HTMLResponse(
            '<!doctype html><html lang="es"><head><meta charset="utf-8"><title>Jadel Tech RD Assistant · Laboratorio</title></head>'
            '<body><main><h1>Jadel Tech RD Assistant</h1><p>Ensayo privado sin IA conectada.</p>'
            '<section aria-label="Conversación">'+history+'</section><p role="status">'+html.escape(message)+'</p>'
            '<form method="post" action="/chat"><input type="hidden" name="csrf" value="'+token+'">'
            '<label for="message">¿En qué proyecto necesitas ayuda?</label><textarea id="message" name="message" maxlength="4000" required></textarea><button type="submit">Enviar</button></form></main></body></html>',
            status_code=status,headers=HEADERS)
    def reject(status):
        return HTMLResponse("Solicitud no disponible en el laboratorio.",status_code=status,headers=HEADERS)
    async def home(request):
        purge();sid=request.cookies.get("sid","")
        if sid not in sessions:
            if len(sessions)>=session_limit:return reject(503)
            sid=secrets.token_urlsafe(32);token=secrets.token_urlsafe(32)
            sessions[sid]=(time.monotonic(),token,Session(fake_submit,enabled=enabled is True and callable(fake_submit),model=model))
        if sid in busy:return reject(503)
        response=page(sessions[sid]);response.set_cookie("sid",sid,secure=True,httponly=True,samesite="strict",max_age=ttl_seconds)
        return response
    async def chat(request):
        purge();sid=request.cookies.get("sid","")
        if request.headers.get("origin")!=ORIGIN or sid not in sessions:return reject(403)
        if request.headers.get("content-type","").split(";",1)[0].strip().lower()!="application/x-www-form-urlencoded":return reject(415)
        body=bytearray()
        async for chunk in request.stream():
            if len(body)+len(chunk)>BODY_LIMIT:return reject(413)
            body.extend(chunk)
        try:
            fields=parse_qs(body.decode("ascii"),keep_blank_values=True,strict_parsing=True,max_num_fields=2,errors="strict")
        except (ValueError,UnicodeError):
            return reject(400)
        if set(fields)!={"csrf","message"} or any(len(v)!=1 for v in fields.values()):return reject(400)
        entry=sessions[sid];token=fields["csrf"][0]
        if not TOKEN.fullmatch(token) or not secrets.compare_digest(token,entry[1]):return reject(403)
        if sid in busy or len(busy)>=work_limit:return reject(503)
        busy.add(sid)
        task=asyncio.create_task(asyncio.to_thread(entry[2].ask,fields["message"][0]))
        def release(_):
            busy.discard(sid)
        try:
            status,answer=await asyncio.shield(task)
        finally:
            if task.done():release(task)
            else:task.add_done_callback(release)
        if status=="INVALID":return page(entry,status=400,message="Mensaje no válido.")
        if status=="OFF":return page(entry,status=503,message="Asistente desactivado.")
        return page(entry,status=200)
    async def health(request):
        return JSONResponse({"status":"LAB_ONLY","provider":"SIMULATED","production":False},headers=HEADERS)
    return Starlette(debug=False,routes=[Route("/",home),Route("/chat",chat,methods=["POST"]),Route("/health",health)])
