"""브라우저 식별(쿠키)과 쓰기 요청 속도 제한."""
import hashlib
import ipaddress
import re
import secrets
import time
from collections import deque

from fastapi.responses import JSONResponse


def add_identity(api):
    # 속도 제한 기록은 앱마다 따로 가진다(create_app을 여러 번 불러도 섞이지 않는다).
    limits = {}

    @api.middleware("http")
    async def identity(request, call_next):
        cookie = request.cookies.get("dc_browser", "")
        fresh = not re.fullmatch(r"[a-f0-9]{64}", cookie)
        if fresh:
            cookie = secrets.token_hex(32)
        request.state.viewer = hashlib.sha256(cookie.encode()).hexdigest()
        host = request.client.host if request.client else ""
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = None
        request.state.prefix = ".".join(str(ip).split(".")[:2]) if ip and ip.version == 4 else None
        if request.method in ("POST", "DELETE", "PUT"):
            now = time.monotonic()
            key = (hashlib.sha256(host.encode()).digest(), request.method)
            for old in [k for k, v in limits.items() if v[-1] <= now - 60]:
                del limits[old]
            times = limits.setdefault(key, deque())
            while times and times[0] <= now - 60:
                times.popleft()
            if len(times) >= (10 if request.method == "DELETE" else 30):
                return JSONResponse({"detail": "잠시 후 다시 시도해 주세요."}, status_code=429)
            times.append(now)
        response = await call_next(request)
        if fresh:
            response.set_cookie("dc_browser", cookie, max_age=31536000, httponly=True,
                                samesite="lax", secure=request.url.scheme == "https")
        return response
