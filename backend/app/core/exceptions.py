"""Custom exceptions and FastAPI exception handlers."""

from typing import Any, Dict, Optional
from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from app.core.logging import get_logger

logger = get_logger("fireline.exceptions")


class FirelineError(Exception):
    """Base exception for FIRELINE backend."""

    def __init__(
        self,
        message: str,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str = "INTERNAL_ERROR",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details or {}


class EngineUnavailableError(FirelineError):
    """Raised when an external ML or simulation engine is not loaded or unavailable."""

    def __init__(
        self,
        engine_name: str,
        reason: str = "Engine is not loaded or not yet integrated.",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message=f"{engine_name} is unavailable: {reason}",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="ENGINE_UNAVAILABLE",
            details={"engine": engine_name, "reason": reason, **(details or {})},
        )


class DatasetValidationError(FirelineError):
    """Raised when uploaded or mapped dataset fails validation."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="DATASET_VALIDATION_ERROR",
            details=details or {},
        )


class ContractValidationError(FirelineError):
    """Raised when grid shapes, units, or simulation contracts are violated."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            error_code="CONTRACT_VALIDATION_ERROR",
            details=details or {},
        )


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers on the FastAPI app."""

    @app.exception_handler(FirelineError)
    async def fireline_error_handler(request: Request, exc: FirelineError) -> JSONResponse:
        logger.warning(
            exc.message,
            extra={"extra_data": {"error_code": exc.error_code, "path": str(request.url)}},
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.error_code,
                "message": exc.message,
                "details": exc.details,
            },
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "REQUEST_VALIDATION_ERROR",
                "message": "Request payload failed schema validation.",
                "details": {"errors": jsonable_encoder(exc.errors())},
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error", extra={"extra_data": {"path": str(request.url)}})
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected internal error occurred.",
            },
        )
