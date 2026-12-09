"""알림 조회와 읽음 처리."""
from fastapi import Request

from ..schemas import ReadNotifications


def add_routes(api):
    @api.get("/api/notifications")
    def notifications(request: Request):
        return request.app.state.store.notifications(request.state.viewer)

    @api.post("/api/notifications/read")
    def read_notifications(data: ReadNotifications, request: Request):
        request.app.state.store.read_notifications(request.state.viewer, data.last_id)
        return {"read": True}

    @api.post("/api/notifications/{entry}/read")
    def read_notification(entry: int, request: Request):
        request.app.state.store.read_notification(request.state.viewer, entry)
        return {"read": True}
