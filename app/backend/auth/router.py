from secrets import token_hex
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import InvalidTokenError
from pydantic import BaseModel, StringConstraints

from app.backend.auth.accounts import AuthDatabase, User, get_active_user
from app.backend.auth.security import issue_access_token, read_access_token, verify_password


class LoginRequest(BaseModel):
    email: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    password: Annotated[str, StringConstraints(min_length=1)]


class LoginResponse(BaseModel):
    token: str
    user: User


class AuthErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class AuthError(HTTPException):
    def __init__(self, code: str, message: str):
        super().__init__(401, {"code": code, "message": message}, {"WWW-Authenticate": "Bearer"})


class AuthRoute(APIRoute):
    def get_route_handler(self):
        route_handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                return await route_handler(request)
            except AuthError as exc:
                request_id = request.headers.get("X-Request-Id") or f"req_{token_hex(8)}"
                return JSONResponse(
                    {**exc.detail, "request_id": request_id},
                    status_code=exc.status_code,
                    headers=exc.headers,
                )

        return handle


router = APIRouter(
    prefix="/auth", tags=["auth"], route_class=AuthRoute, responses={401: {"model": AuthErrorBody}}
)
bearer = HTTPBearer(auto_error=False)


def unauthorized() -> AuthError:
    return AuthError("UNAUTHORIZED", "다시 로그인해 주세요.")


def get_token_subject(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> str:
    if credentials is None:
        raise unauthorized()
    try:
        return read_access_token(credentials.credentials)
    except InvalidTokenError:
        raise unauthorized() from None


def get_current_user(user_id: Annotated[str, Depends(get_token_subject)], db: AuthDatabase) -> User:
    user = get_active_user(db, user_id)
    if user is None:
        raise unauthorized()
    return user


@router.post("/login", response_model=LoginResponse)
def login(body: LoginRequest, db: AuthDatabase, response: Response) -> LoginResponse:
    credentials = db.execute(
        "SELECT user_id, password_hash FROM users WHERE email = %s AND active",
        (body.email,),
    ).fetchone()
    encoded_hash = credentials["password_hash"] if credentials else None
    password_matches = verify_password(body.password, encoded_hash)
    invalid_credentials = AuthError("INVALID_CREDENTIALS", "이메일 또는 비밀번호가 올바르지 않습니다.")
    if credentials is None or not password_matches:
        raise invalid_credentials

    updated = db.execute(
        """
        UPDATE users SET last_login_at = now()
        WHERE user_id = %s AND active AND password_hash = %s
        RETURNING user_id
        """,
        (credentials["user_id"], encoded_hash),
    ).fetchone()
    if updated is None:
        raise invalid_credentials

    user = get_active_user(db, updated["user_id"])
    if user is None:
        raise invalid_credentials

    response.headers["Cache-Control"] = "no-store"
    return LoginResponse(token=issue_access_token(user.id), user=user)


@router.get("/me", response_model=User)
def me(user: Annotated[User, Depends(get_current_user)]) -> User:
    return user
