"""예외를 JSON 응답으로 바꾸는 처리기."""
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ..board.store import BoardError


def add_error_handlers(api):
    @api.exception_handler(BoardError)
    async def board_error(request, exc):
        return JSONResponse({"detail": exc.message}, status_code=exc.status)

    @api.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"detail": "필수 입력과 글자 수를 확인해 주세요."}, status_code=422)
