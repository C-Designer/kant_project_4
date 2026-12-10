"""화면별 라우트. 공유 상태(store, wake, prompt)는 request.app.state에서 읽는다."""
from . import feed, notifications, pages, posts, wiki


def add_routes(api):
    for module in (feed, notifications, posts, pages, wiki):
        module.add_routes(api)
