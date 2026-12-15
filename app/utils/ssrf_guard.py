"""
SSRF (Server-Side Request Forgery) protection utilities for outbound HTTP calls.

Validates destination URLs and resolved IP addresses before making outbound HTTP
requests, and enforces streaming size caps + validated redirect hopping.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from typing import Dict, Iterable, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse

import httpx

from app.core.logger import get_logger

logger = get_logger()

_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_DEFAULT_MAX_BYTES = 5 * 1024 * 1024
_DEFAULT_MAX_REDIRECTS = 3


class SSRFBlockedError(ValueError):
    """Raised when an outbound URL targets a forbidden or unsafe destination."""


def _get_env_allowed_hosts(extra_env_var: Optional[str] = None) -> Set[str]:
    hosts: Set[str] = set()
    if extra_env_var:
        raw = os.getenv(extra_env_var, "")
        for item in raw.split(","):
            h = item.strip().lower()
            if h:
                hosts.add(h)
    return hosts


def _is_forbidden_ip(ip_obj: ipaddress._BaseAddress) -> bool:
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        return True
    if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _CGNAT_NETWORK:
        return True
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return _is_forbidden_ip(ip_obj.ipv4_mapped)
    return False


def validate_outbound_url(
    url: str,
    allow_http: bool = True,
    allowed_hosts: Optional[Iterable[str]] = None,
) -> str:
    """
    Validate an outbound URL and ensure none of its resolved IPs are internal/reserved.

    Args:
        url: Destination URL to validate.
        allow_http: If False, only ``https://`` URLs are permitted.
        allowed_hosts: Optional explicit hostnames allowed to bypass private-IP blocks
            (e.g. from ``CALLBACK_ALLOWED_HOSTS``).

    Returns:
        Normalized URL string if safe.

    Raises:
        SSRFBlockedError: If the URL scheme, host, or resolved IP is disallowed.
    """
    if not url or not isinstance(url, str):
        raise SSRFBlockedError("Empty or non-string URL")

    stripped = url.strip()
    parsed = urlparse(stripped)
    allowed_schemes = {"https", "http"} if allow_http else {"https"}
    if parsed.scheme.lower() not in allowed_schemes:
        raise SSRFBlockedError(f"Disallowed URL scheme: {parsed.scheme!r}")

    if not parsed.netloc or not parsed.hostname:
        raise SSRFBlockedError("URL is missing hostname")

    if parsed.username or parsed.password:
        raise SSRFBlockedError("Credentials in URL authority are not allowed")

    hostname = parsed.hostname.lower().rstrip(".")
    allowlist = {h.lower().rstrip(".") for h in (allowed_hosts or ())}
    if hostname in allowlist:
        return stripped

    # Block obvious localhost names upfront
    if hostname in {"localhost", "metadata.google.internal", "169.254.169.254"}:
        raise SSRFBlockedError(f"Blocked internal hostname: {hostname}")

    # Direct IP literal check
    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_forbidden_ip(ip_literal):
            raise SSRFBlockedError(f"Blocked internal IP address: {ip_literal}")
        return stripped

    # Resolve hostname and reject if any returned address is private/internal
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise SSRFBlockedError(f"Failed to resolve host {hostname!r}: {exc}") from exc

    if not addr_infos:
        raise SSRFBlockedError(f"Host resolved to no addresses: {hostname!r}")

    for info in addr_infos:
        raw_ip = info[4][0].split("%")[0]
        try:
            ip_obj = ipaddress.ip_address(raw_ip)
        except ValueError as exc:
            raise SSRFBlockedError(f"Invalid resolved IP {raw_ip!r}") from exc
        if _is_forbidden_ip(ip_obj):
            raise SSRFBlockedError(
                f"Host {hostname!r} resolved to forbidden IP {ip_obj}"
            )

    return stripped


def safe_http_get_bytes(
    url: str,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    timeout: float = 10.0,
    headers: Optional[Dict[str, str]] = None,
    allow_http: bool = True,
    max_redirects: int = _DEFAULT_MAX_REDIRECTS,
) -> Tuple[bytes, Dict[str, str]]:
    """
    Synchronous SSRF-safe HTTP GET returning bounded response bytes and headers.

    Re-validates every redirect hop and aborts before reading more than ``max_bytes``.
    """
    current_url = validate_outbound_url(url, allow_http=allow_http)

    with httpx.Client(timeout=timeout, follow_redirects=False) as client:
        for _ in range(max_redirects + 1):
            with client.stream("GET", current_url, headers=headers) as resp:
                if resp.is_redirect:
                    location = resp.headers.get("location")
                    if not location:
                        raise SSRFBlockedError("Redirect response missing Location header")
                    next_url = urljoin(current_url, location)
                    current_url = validate_outbound_url(next_url, allow_http=allow_http)
                    continue

                resp.raise_for_status()
                content_length = resp.headers.get("content-length")
                if content_length:
                    try:
                        if int(content_length) > max_bytes:
                            raise SSRFBlockedError(
                                f"Response Content-Length {content_length} exceeds cap {max_bytes}"
                            )
                    except ValueError:
                        pass

                chunks = []
                total = 0
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        raise SSRFBlockedError(
                            f"Response body exceeded maximum {max_bytes} bytes"
                        )
                    chunks.append(chunk)

                return b"".join(chunks), dict(resp.headers)

    raise SSRFBlockedError(f"Exceeded maximum redirects ({max_redirects})")


async def async_safe_http_get_bytes(
    url: str,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    timeout: float = 10.0,
    headers: Optional[Dict[str, str]] = None,
    allow_http: bool = True,
    max_redirects: int = _DEFAULT_MAX_REDIRECTS,
) -> Tuple[bytes, Dict[str, str]]:
    """
    Async SSRF-safe HTTP GET returning bounded response bytes and headers.
    """
    current_url = validate_outbound_url(url, allow_http=allow_http)

    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
        for _ in range(max_redirects + 1):
            async with client.stream("GET", current_url, headers=headers) as resp:
                if resp.is_redirect:
                    location = resp.headers.get("location")
                    if not location:
                        raise SSRFBlockedError("Redirect response missing Location header")
                    next_url = urljoin(current_url, location)
                    current_url = validate_outbound_url(next_url, allow_http=allow_http)
                    continue

                resp.raise_for_status()
                content_length = resp.headers.get("content-length")
                if content_length:
                    try:
                        if int(content_length) > max_bytes:
                            raise SSRFBlockedError(
                                f"Response Content-Length {content_length} exceeds cap {max_bytes}"
                            )
                    except ValueError:
                        pass

                chunks = []
                total = 0
                async for chunk in resp.aiter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        raise SSRFBlockedError(
                            f"Response body exceeded maximum {max_bytes} bytes"
                        )
                    chunks.append(chunk)

                return b"".join(chunks), dict(resp.headers)

    raise SSRFBlockedError(f"Exceeded maximum redirects ({max_redirects})")
