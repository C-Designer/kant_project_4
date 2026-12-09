"""브라우저 ES 모듈(static/board.js, static/js/*.js)의 import 경로와 캐시 번호를 확인한다.

모듈은 ?v= 까지 같아야 같은 모듈로 취급된다. 한 파일만 번호를 올리면 같은 모듈이 두 벌 떠서
공유 상태(community, detail 등)가 갈라진다. ?v= 를 올릴 때는 index.html과 모든 import를 함께 올린다.
"""

import re
from pathlib import Path

from fastapi.testclient import TestClient

from src.dead_community.app import create_app

STATIC = Path("src/dead_community/static")
IMPORT = re.compile(r'^import (?:.+ from )?"(\./[^"]+)";$', re.MULTILINE)


def entry_version():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    return re.search(r'<script type="module" src="/static/board\.js\?v=(\d+)"></script>', html).group(1)


def module_imports():
    """(가져오는 파일, import 경로) 목록."""
    files = [STATIC / "board.js", *sorted((STATIC / "js").glob("*.js"))]
    return [(path, spec) for path in files for spec in IMPORT.findall(path.read_text(encoding="utf-8"))]


def test_every_module_import_uses_the_entry_version():
    version = entry_version()
    imports = module_imports()
    assert imports
    wrong = [(path.name, spec) for path, spec in imports if not spec.endswith(f"?v={version}")]
    assert not wrong, f"index.html은 ?v={version}인데 다른 번호를 쓰는 import: {wrong}"


def test_every_imported_module_is_served_as_javascript(tmp_path):
    with TestClient(create_app(tmp_path / "board.db", worker=False)) as client:
        urls = {"/static/board.js?v=" + entry_version()}
        for path, spec in module_imports():
            base = "/static/" if path.parent == STATIC else "/static/js/"
            urls.add(base + spec.removeprefix("./"))
        for url in sorted(urls):
            response = client.get(url)
            assert response.status_code == 200, url
            assert "javascript" in response.headers["content-type"], url
