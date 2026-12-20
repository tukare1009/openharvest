"""Errors the API reports: what failed and what to do, never a stack trace."""

from __future__ import annotations


class ApiError(Exception):
    """A failure a client can act on.

    ``code`` is a stable machine name, ``message`` says what failed and
    ``action`` what to do about it. ``status`` is the HTTP status.
    """

    def __init__(self, status: int, code: str, message: str, action: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.action = status, code, message, action


def not_found(what: str, action: str) -> ApiError:
    return ApiError(404, "not_found", what, action)


def not_ready(what: str, action: str) -> ApiError:
    return ApiError(409, "not_ready", what, action)


def bad_request(what: str, action: str) -> ApiError:
    return ApiError(400, "bad_request", what, action)
