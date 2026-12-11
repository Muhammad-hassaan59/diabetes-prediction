import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app import __version__
from backend.app.config import Settings
from backend.app.schemas import (
    HealthResponse,
    MetadataResponse,
    PredictionRequest,
    PredictionResponse,
    VersionResponse,
)
from backend.app.service import PredictionService
from ml.feature_spec import FEATURE_NAMES

logger = logging.getLogger("diabetes.requests")
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.INFO)
logger.propagate = False


class BodyLimitMiddleware:
    def __init__(self, app, limit):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "PATCH"}:
            return await self.app(scope, receive, send)
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if len(body) > self.limit:
                return await JSONResponse(
                    status_code=413,
                    content={
                        "error": {
                            "code": "request_too_large",
                            "message": "Request exceeds the size limit.",
                        }
                    },
                )(scope, receive, send)
            if not message.get("more_body", False):
                break
        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


def create_app(settings: Settings | None = None):
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app):
        app.state.service = PredictionService(settings)
        yield
        app.state.service = None

    app = FastAPI(
        title="Diabetes Prediction Research API",
        version=__version__,
        lifespan=lifespan,
        root_path=settings.root_path,
        description="Historical survey classification, calibrated scores and base-model Tree SHAP. Not a diagnostic service.",
    )
    app.add_middleware(BodyLimitMiddleware, limit=settings.max_body_bytes)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request.state.request_id = str(uuid.uuid4())
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            # No input, output, raw exception, query string, client address or request body in logs.
            response = JSONResponse(
                status_code=500,
                content={
                    "error": {
                        "code": "internal_error",
                        "message": "Prediction could not be completed.",
                        "request_id": request.state.request_id,
                    }
                },
            )
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        route = request.scope.get("route")
        logger.info(
            json.dumps(
                {
                    "event": "http_request",
                    "request_id": request.state.request_id,
                    "route": getattr(route, "path", "unmatched"),
                    "status": response.status_code,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                }
            )
        )
        return response

    # Outer CORS layer also decorates sanitized error responses.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        expose_headers=["X-Request-ID"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        errors = []
        for error in exc.errors():
            field = (
                str(error["loc"][-1])
                if error["loc"] and str(error["loc"][-1]) in FEATURE_NAMES
                else "request"
            )
            # Use fixed messages: Pydantic's raw error text can contain submitted values.
            errors.append(
                {
                    "field": field,
                    "code": error["type"],
                    "message": "Required answer missing."
                    if error["type"] == "missing"
                    else "Invalid value; use the field's specified number or category.",
                }
            )
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "request_id": request.state.request_id,
                    "fields": errors,
                }
            },
        )

    @app.get("/health", response_model=HealthResponse)
    def health():
        return {
            "status": "ok",
            "service_version": __version__,
            "artifacts_loaded": bool(getattr(app.state, "service", None)),
        }

    @app.get("/ready", response_model=HealthResponse)
    def ready():
        if not getattr(app.state, "service", None):
            raise HTTPException(status_code=503, detail="Model is not ready.")
        return health()

    @app.get("/metadata", response_model=MetadataResponse)
    def metadata():
        return app.state.service.metadata()

    @app.get("/version", response_model=VersionResponse)
    def version():
        service = app.state.service
        return {
            "service_version": __version__,
            **{
                k: service.meta[k]
                for k in ["model_version", "created_at", "schema_sha256", "target"]
            },
            "evaluation": service.bundle["metrics"],
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest, request: Request):
        service = app.state.service
        if not service.capacity.acquire(blocking=False):
            raise HTTPException(
                status_code=503,
                detail="Inference is busy. Retry shortly.",
                headers={"Retry-After": "2"},
            )
        try:
            return service.predict(payload.model_dump(), request.state.request_id)
        finally:
            service.capacity.release()

    return app


app = create_app()
