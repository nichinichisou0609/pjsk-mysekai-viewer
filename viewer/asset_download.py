from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import random
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable
from urllib.parse import unquote

from Crypto.Cipher import AES
from Crypto.Util.Padding import unpad
import msgpack


class AssetDownloadError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    attempts: int = 4
    initial_backoff_ms: int = 1000
    max_backoff_ms: int = 4000


class AssetDownloadCoordinator:
    def __init__(self, concurrency: int) -> None:
        self.semaphore = asyncio.Semaphore(max(1, int(concurrency)))
        self._locks: dict[str, asyncio.Lock] = {}

    @asynccontextmanager
    async def singleflight(self, key: str):
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            yield


def _status_code(response: Any) -> int:
    try:
        return int(response.status_code)
    except (AttributeError, TypeError, ValueError):
        return 200


def _retryable_status(status_code: int | None) -> bool:
    return status_code in {408, 429} or bool(status_code and status_code >= 500)


async def retry_async(
    operation: Callable[[], Awaitable[Any]],
    policy: RetryPolicy,
    *,
    label: str,
) -> Any:
    last_error: Exception | None = None
    attempts = max(1, int(policy.attempts))
    for attempt in range(attempts):
        try:
            return await operation()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            last_error = exc
            status_code = getattr(exc, "status_code", None)
            if isinstance(exc, AssetDownloadError):
                if status_code is None or not _retryable_status(status_code):
                    raise
            if attempt + 1 >= attempts:
                break
            base_ms = min(
                max(0, policy.max_backoff_ms),
                max(0, policy.initial_backoff_ms) * (2**attempt),
            )
            jitter_ms = random.uniform(0, min(250, base_ms * 0.25)) if base_ms else 0
            await asyncio.sleep((base_ms + jitter_ms) / 1000)
    raise AssetDownloadError(f"{label} failed after {attempts} attempts: {last_error}") from last_error


async def request_response(
    client: Any,
    method: str,
    url: str,
    *,
    timeout: float,
    headers: dict[str, str] | None,
    policy: RetryPolicy,
) -> Any:
    async def once() -> Any:
        request = getattr(client, method.lower())
        response = await request(url, timeout=timeout, headers=headers or {})
        status_code = _status_code(response)
        if not 200 <= status_code < 300:
            raise AssetDownloadError(
                f"HTTP {status_code} for {url}", status_code=status_code
            )
        return response

    return await retry_async(once, policy, label=f"{method.upper()} {url}")


def response_content(response: Any) -> bytes:
    return bytes(getattr(response, "content", b"") or b"")


def decode_mapping(payload: bytes, *, label: str) -> dict[str, Any]:
    value: Any = None
    if payload:
        try:
            value = msgpack.unpackb(payload, raw=False)
        except Exception:
            try:
                value = json.loads(payload.decode("utf-8"))
            except Exception:
                value = None
    if not isinstance(value, dict):
        raise AssetDownloadError(f"{label} is not a MessagePack/JSON map")
    return value


def decrypt_mapping(
    payload: bytes,
    *,
    aes_key: bytes,
    aes_iv: bytes,
    label: str,
) -> dict[str, Any]:
    if not payload or len(payload) % AES.block_size:
        raise AssetDownloadError(f"{label} has invalid encrypted length")
    try:
        decrypted = AES.new(aes_key, AES.MODE_CBC, aes_iv).decrypt(payload)
        return decode_mapping(unpad(decrypted, AES.block_size), label=label)
    except Exception as exc:
        if isinstance(exc, AssetDownloadError):
            raise
        raise AssetDownloadError(f"{label} decryption failed: {exc}") from exc


_SIGNED_COOKIE_NAMES = (
    "CloudFront-Policy",
    "CloudFront-Signature",
    "CloudFront-Key-Pair-Id",
)


def _set_cookie_values(headers: Any) -> list[str]:
    if headers is None:
        return []
    get_list = getattr(headers, "get_list", None)
    if callable(get_list):
        return [str(value) for value in get_list("set-cookie")]
    get_all = getattr(headers, "get_all", None)
    if callable(get_all):
        return [str(value) for value in get_all("set-cookie", [])]
    if isinstance(headers, dict):
        value = headers.get("set-cookie") or headers.get("Set-Cookie") or []
        if isinstance(value, (list, tuple)):
            return [str(item) for item in value]
        return [str(value)] if value else []
    value = getattr(headers, "get", lambda *_: None)("set-cookie")
    return [str(value)] if value else []


def extract_signed_cookie(headers: Any) -> str:
    pairs: dict[str, str] = {}
    for header in _set_cookie_values(headers):
        for segment in header.split(";"):
            pair = segment.strip()
            if "=" not in pair:
                continue
            name, value = pair.split("=", 1)
            if name in _SIGNED_COOKIE_NAMES and value:
                pairs[name] = value
    missing = [name for name in _SIGNED_COOKIE_NAMES if name not in pairs]
    if missing:
        raise AssetDownloadError(
            "signature response is missing cookies: " + ", ".join(missing)
        )
    return "; ".join(f"{name}={pairs[name]}" for name in _SIGNED_COOKIE_NAMES)


def signed_cookie_expiry(cookie: str, *, fallback_seconds: int = 20 * 3600) -> float:
    try:
        values = dict(
            segment.strip().split("=", 1)
            for segment in cookie.split(";")
            if "=" in segment
        )
        encoded = unquote(values["CloudFront-Policy"])
        encoded = encoded.replace("-", "+").replace("~", "/").replace("_", "=")
        raw = base64.b64decode(encoded + "=" * (-len(encoded) % 4))
        policy = json.loads(raw)
        expires = policy["Statement"][0]["Condition"]["DateLessThan"]["AWS:EpochTime"]
        return float(expires)
    except Exception:
        return time.time() + fallback_seconds


class CloudFrontCookieManager:
    def __init__(
        self,
        client: Any,
        *,
        bootstrap_url: str,
        initial_cookie: str,
        refresh_margin_seconds: int,
        retry_policy: RetryPolicy,
    ) -> None:
        self.client = client
        self.bootstrap_url = str(bootstrap_url or "").strip()
        self.refresh_margin_seconds = max(0, int(refresh_margin_seconds))
        self.retry_policy = retry_policy
        self._cookie = str(initial_cookie or "").strip()
        if "\r" in self._cookie or "\n" in self._cookie:
            raise AssetDownloadError("signed Cookie contains a newline")
        self._expires_at = signed_cookie_expiry(self._cookie) if self._cookie else 0.0
        self._lock = asyncio.Lock()

    async def get(self, *, force_refresh: bool = False) -> str:
        if (
            not force_refresh
            and self._cookie
            and time.time() < self._expires_at - self.refresh_margin_seconds
        ):
            return self._cookie
        observed_cookie = self._cookie
        async with self._lock:
            if (
                force_refresh
                and self._cookie
                and self._cookie != observed_cookie
                and time.time() < self._expires_at - self.refresh_margin_seconds
            ):
                return self._cookie
            if (
                not force_refresh
                and self._cookie
                and time.time() < self._expires_at - self.refresh_margin_seconds
            ):
                return self._cookie
            if not self.bootstrap_url:
                if self._cookie:
                    return self._cookie
                raise AssetDownloadError("signed Cookie bootstrap URL is not configured")
            headers = {
                "User-Agent": "ProductName/134 CFNetwork/1408.0.4 Darwin/22.5.0",
                "Accept": "*/*",
                "Connection": "keep-alive",
                "Accept-Language": "zh-CN,zh-Hans;q=0.9",
                "Accept-Encoding": "gzip, deflate, br",
                "X-Unity-Version": "2022.3.21f1",
            }
            response = await request_response(
                self.client,
                "POST",
                self.bootstrap_url,
                timeout=10,
                headers=headers,
                policy=self.retry_policy,
            )
            self._cookie = extract_signed_cookie(getattr(response, "headers", None))
            self._expires_at = signed_cookie_expiry(self._cookie)
            return self._cookie


def decode_bundle_bytes(data: bytes | bytearray | memoryview) -> bytes:
    raw = bytes(data)
    if raw.startswith(b"UnityFS"):
        return raw
    if raw.startswith(b"\x20\x00\x00\x00"):
        decoded = raw[4:]
    elif raw.startswith(b"\x10\x00\x00\x00"):
        body = bytearray(raw[4:])
        key = bytes((0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0))
        for index in range(min(128, len(body))):
            body[index] ^= key[index % len(key)]
        decoded = bytes(body)
    else:
        raise AssetDownloadError("bundle has an unsupported obfuscation header")
    if not decoded.startswith(b"UnityFS"):
        raise AssetDownloadError("bundle has invalid UnityFS magic")
    return decoded


class DecodedBundleWriter:
    def __init__(self, output: Any) -> None:
        self.output = output
        self.prefix = bytearray()
        self.mode = ""
        self.raw_size = 0
        self.decoded_size = 0
        self.sha256 = hashlib.sha256()

    def _write(self, data: bytes) -> None:
        if not data:
            return
        self.output.write(data)
        self.decoded_size += len(data)
        self.sha256.update(data)

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        self.raw_size += len(chunk)
        if self.mode:
            self._write(chunk)
            return
        self.prefix.extend(chunk)
        if self.prefix.startswith(b"UnityFS") and len(self.prefix) >= 7:
            self.mode = "plain"
            self._write(bytes(self.prefix))
            self.prefix.clear()
            return
        if self.prefix.startswith(b"\x20\x00\x00\x00") and len(self.prefix) >= 11:
            body = bytes(self.prefix[4:])
            if not body.startswith(b"UnityFS"):
                raise AssetDownloadError("bundle has invalid UnityFS magic")
            self.mode = "plain"
            self._write(body)
            self.prefix.clear()
            return
        if self.prefix.startswith(b"\x10\x00\x00\x00") and len(self.prefix) >= 132:
            body = bytearray(self.prefix[4:])
            key = bytes((0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0))
            for index in range(128):
                body[index] ^= key[index % len(key)]
            if not body.startswith(b"UnityFS"):
                raise AssetDownloadError("bundle has invalid UnityFS magic")
            self.mode = "plain"
            self._write(bytes(body))
            self.prefix.clear()
            return
        if len(self.prefix) >= 4 and not (
            self.prefix.startswith(b"UnityFS")
            or self.prefix.startswith(b"\x20\x00\x00\x00")
            or self.prefix.startswith(b"\x10\x00\x00\x00")
        ):
            raise AssetDownloadError("bundle has an unsupported obfuscation header")

    def finish(self) -> dict[str, Any]:
        if not self.mode:
            if self.prefix.startswith(b"\x10\x00\x00\x00"):
                decoded = decode_bundle_bytes(bytes(self.prefix))
                self._write(decoded)
                self.prefix.clear()
                self.mode = "plain"
            else:
                raise AssetDownloadError("bundle is truncated")
        return {
            "raw_size": self.raw_size,
            "decoded_size": self.decoded_size,
            "sha256": self.sha256.hexdigest(),
        }


def cache_is_valid(target: Path, metadata: Path, identity: dict[str, Any]) -> bool:
    try:
        value = json.loads(metadata.read_text(encoding="utf-8"))
        if value.get("schema") != 2:
            return False
        if any(value.get(key) != expected for key, expected in identity.items()):
            return False
        if target.stat().st_size != int(value.get("decoded_size") or -1):
            return False
        with target.open("rb") as handle:
            if handle.read(7) != b"UnityFS":
                return False
        return True
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    os.replace(temporary, path)


async def response_chunks(response: Any, chunk_size: int) -> AsyncIterator[bytes]:
    iterator = getattr(response, "aiter_bytes", None)
    if callable(iterator):
        async for chunk in iterator(chunk_size=chunk_size):
            yield bytes(chunk)
        return
    content = response_content(response)
    for offset in range(0, len(content), chunk_size):
        yield content[offset : offset + chunk_size]
