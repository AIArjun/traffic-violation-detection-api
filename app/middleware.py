"""
Rate Limiting Middleware
========================
Simple in-memory rate limiter to protect the API from abuse.
Limits requests per IP address within a configurable time window.

Author: Arjun Ponnaganti
"""

import time
import logging
from collections import defaultdict
from typing import Callable

from fastapi import Request, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

logger = logging.getLogger("traffic-api.ratelimit")


class RateLimiter(BaseHTTPMiddleware):
    """
    Token bucket rate limiter per client IP.

    Args:
        app: FastAPI application instance.
        max_requests: Maximum requests allowed per window.
        window_seconds: Time window in seconds.
    """

    def __init__(self, app, max_requests: int = 30, window_seconds: int = 60):
        super().__init__(app)
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.clients: dict[str, list[float]] = defaultdict(list)
        logger.info(
            f"Rate limiter initialized: {max_requests} requests per {window_seconds}s"
        )

    async def dispatch(self, request: Request, call_next: Callable):
        # Skip rate limiting for health checks and docs
        if request.url.path in ("/health", "/docs", "/redoc", "/openapi.json", "/"):
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        now = time.time()

        # Clean old entries outside the window
        self.clients[client_ip] = [
            t for t in self.clients[client_ip]
            if now - t < self.window_seconds
        ]

        # Check if rate limit exceeded
        if len(self.clients[client_ip]) >= self.max_requests:
            logger.warning(f"Rate limit exceeded for {client_ip}")
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Rate limit exceeded. Please try again later.",
                    "retry_after_seconds": self.window_seconds,
                },
            )

        # Record this request
        self.clients[client_ip].append(now)
        response = await call_next(request)

        # Add rate limit headers
        remaining = self.max_requests - len(self.clients[client_ip])
        response.headers["X-RateLimit-Limit"] = str(self.max_requests)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Window"] = f"{self.window_seconds}s"

        return response
