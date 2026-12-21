"""Bound HTTP response reads by elapsed time and response size."""

from __future__ import annotations

import time
from typing import Any, Iterator


class ResponseDeadlineExceeded(TimeoutError):
    """The complete response did not arrive before its absolute deadline."""


class ResponseTooLarge(ValueError):
    """A response body exceeded its configured byte limit."""


def iter_response_chunks(
    response: Any,
    *,
    deadline: float,
    max_bytes: int | None = None,
    chunk_size: int = 65_536,
) -> Iterator[bytes]:
    """Yield body chunks while enforcing a wall-clock response deadline.

    ``urllib``'s timeout is an inactivity timeout: a peer that sends whitespace
    keepalives can otherwise keep response reading alive indefinitely. Before
    each body socket read, shorten its timeout to the remaining absolute time.
    Connection and response-header reads remain bounded by urllib's idle timeout.
    """

    size = 0
    read_chunk = getattr(response, "read1", None)
    if not callable(read_chunk):
        remaining = _remaining(deadline)
        _set_socket_timeout(response, remaining)
        read = getattr(response, "read", None)
        if not callable(read):
            raise TypeError("HTTP response does not provide a body reader")
        try:
            chunk = read(chunk_size if max_bytes is None else max_bytes + 1)
        except TimeoutError as exc:
            raise ResponseDeadlineExceeded(
                "HTTP response exceeded its total time limit"
            ) from exc
        _check_deadline(deadline)
        if chunk:
            size = len(chunk)
            _check_size(size, max_bytes)
            yield chunk
        return

    while True:
        remaining = _remaining(deadline)
        _set_socket_timeout(response, remaining)
        try:
            chunk = read_chunk(chunk_size)
        except TimeoutError as exc:
            raise ResponseDeadlineExceeded(
                "HTTP response exceeded its total time limit"
            ) from exc
        _check_deadline(deadline)
        if not chunk:
            return
        size += len(chunk)
        _check_size(size, max_bytes)
        yield chunk


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ResponseDeadlineExceeded("HTTP response exceeded its total time limit")
    return remaining


def _check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise ResponseDeadlineExceeded("HTTP response exceeded its total time limit")


def _check_size(size: int, max_bytes: int | None) -> None:
    if max_bytes is not None and size > max_bytes:
        raise ResponseTooLarge(
            f"HTTP response exceeded its {max_bytes}-byte size limit"
        )


def _set_socket_timeout(response: Any, timeout: float) -> None:
    """Apply the remaining wall-clock budget to urllib's underlying socket."""

    file_pointer = getattr(response, "fp", None)
    raw_stream = getattr(file_pointer, "raw", None)
    sock = getattr(raw_stream, "_sock", None)
    settimeout = getattr(sock, "settimeout", None)
    if callable(settimeout):
        settimeout(max(timeout, 0.001))
