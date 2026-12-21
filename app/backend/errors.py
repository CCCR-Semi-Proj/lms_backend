import re
from secrets import token_hex

from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel


class ApiErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class ApiError(HTTPException):
    def __init__(self, status_code: int, code: str, message: str, headers: dict[str, str] | None = None):
        super().__init__(status_code, {"code": code, "message": message}, headers)


def get_request_id(request: Request) -> str:
    request_id = getattr(request.state, "request_id", None)
    if request_id is None:
        supplied = request.headers.get("X-Request-Id", "")
        request_id = supplied if re.fullmatch(r"[!-~]{1,255}", supplied) else f"req_{token_hex(8)}"
        request.state.request_id = request_id
    return request_id


class ApiRoute(APIRoute):
    def get_route_handler(self):
        route_handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                return await route_handler(request)
            except ApiError as exc:
                return JSONResponse(
                    {**exc.detail, "request_id": get_request_id(request)},
                    status_code=exc.status_code,
                    headers=exc.headers,
                )

        return handle
