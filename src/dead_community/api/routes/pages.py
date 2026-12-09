"""브라우저가 여는 화면. 모두 같은 index.html을 돌려준다."""
from fastapi.responses import FileResponse

from .. import STATIC


def add_routes(api):
    @api.get("/")
    @api.get("/write")
    @api.get("/members")
    @api.get("/notifications")
    @api.get("/guide")
    @api.get("/posts/{post}")
    def page():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})
