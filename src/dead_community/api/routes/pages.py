"""게시판과 위키의 브라우저 화면을 제공한다."""
from fastapi.responses import FileResponse, RedirectResponse

from .. import STATIC


def add_routes(api):
    @api.get("/")
    @api.get("/write")
    @api.get("/notifications")
    @api.get("/guide")
    @api.get("/posts/{post}")
    def page():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @api.get("/wiki", include_in_schema=False)
    def wiki_home():
        return FileResponse(STATIC / "wiki-index.html", headers={"Cache-Control": "no-cache"})

    @api.get("/wiki/{post}/{reply}/{source_id}")
    @api.get("/wiki/doc/{doc_id}")
    def wiki():
        return FileResponse(STATIC / "wiki.html", headers={"Cache-Control": "no-cache"})

    @api.get("/members")
    def members():
        return RedirectResponse("/guide")
