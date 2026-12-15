"""Request limits, counted per client address."""
from limits import parse
from slowapi import Limiter
from starlette.requests import Request
from starlette.responses import JSONResponse

from backend.core.config import get_settings


def client_key(request: Request) -> str:
    """The caller's address. Behind a reverse proxy, set TRUSTED_PROXY_HOPS to the
    number of proxies in front of the app so the address they added is used."""
    hops = get_settings().TRUSTED_PROXY_HOPS
    if hops > 0:
        chain = [part.strip() for part in request.headers.get("x-forwarded-for", "").split(",") if part.strip()]
        if len(chain) >= hops:
            return chain[-hops]
    return request.client.host if request.client else "unknown"


def login_limit() -> str:
    return get_settings().RATE_LIMIT_LOGIN


def chat_limit() -> str:
    return get_settings().RATE_LIMIT_CHAT


limiter = Limiter(key_func=client_key)


def too_many_requests(request: Request, exc: Exception = None) -> JSONResponse:
    message = "Too many requests. Wait a minute and try again."
    return JSONResponse(status_code=429, headers={"Retry-After": "60"}, content={"success": False, "message": message, "data": None, "error": message})


class DefaultLimitMiddleware:
    """RATE_LIMIT_DEFAULT across all requests from one address. The stricter
    per-route limits are declared on the routes themselves."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] != "OPTIONS":
            request = Request(scope)
            if not limiter.limiter.hit(parse(get_settings().RATE_LIMIT_DEFAULT), "default", client_key(request)):
                return await too_many_requests(request)(scope, receive, send)
        await self.app(scope, receive, send)
