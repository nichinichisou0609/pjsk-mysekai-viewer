from __future__ import annotations

import asyncio
import copy
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import re
import string
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit
import uuid

from viewer.asset_download import (
    AssetDownloadCoordinator,
    AssetDownloadError,
    CloudFrontCookieManager,
    DecodedBundleWriter,
    RetryPolicy,
    atomic_write_json,
    cache_is_valid,
    decode_bundle_bytes,
    decrypt_mapping,
    request_response,
    response_chunks,
    response_content,
    retry_async,
)


class AssetUnavailable(RuntimeError):
    pass


def _asset_error(exc: Exception, label: str) -> AssetUnavailable:
    if isinstance(exc, AssetUnavailable):
        return exc
    return AssetUnavailable(f"{label}: {exc}")


def _cache_buster(url: str) -> str:
    parts = urlsplit(url)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    jst = timezone(timedelta(hours=9))
    query["t"] = datetime.now(jst).strftime("%Y%m%d%H%M%S")
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def _validate_raw_size(
    path: str, raw_size: int, expected_size: int, *, tolerance: int = 0,
) -> None:
    if expected_size and min(
        abs(raw_size - expected_size), abs(raw_size - expected_size - 4)
    ) > tolerance:
        raise AssetDownloadError(
            f"bundle size mismatch for {path}: expected {expected_size} or "
            f"{expected_size + 4}, got {raw_size}"
        )


class _BundleProviderBase:
    provider_name = "asset"

    def __init__(
        self,
        client: Any,
        *,
        aes_key: bytes,
        aes_iv: bytes,
        coordinator: AssetDownloadCoordinator | None,
        retry_policy: RetryPolicy | None,
        chunk_size: int,
    ) -> None:
        if len(aes_key) != 16 or len(aes_iv) != 16:
            raise AssetUnavailable("asset AES key and IV must be exactly 16 bytes")
        self.client = client
        self.aes_key = bytes(aes_key)
        self.aes_iv = bytes(aes_iv)
        self.coordinator = coordinator or AssetDownloadCoordinator(8)
        self.retry_policy = retry_policy or RetryPolicy()
        self.chunk_size = max(4096, int(chunk_size))

    async def _response(
        self,
        method: str,
        url: str,
        timeout: float,
        *,
        headers: dict[str, str] | None = None,
    ) -> Any:
        try:
            return await request_response(
                self.client,
                method,
                url,
                timeout=timeout,
                headers=headers,
                policy=self.retry_policy,
            )
        except Exception as exc:
            raise _asset_error(exc, f"{self.provider_name} request failed") from exc

    async def _stream_once(
        self,
        url: str,
        temporary: Path,
        *,
        headers: dict[str, str],
        expected_size: int,
        path: str,
        size_tolerance: int,
    ) -> dict[str, Any]:
        temporary.unlink(missing_ok=True)
        temporary.parent.mkdir(parents=True, exist_ok=True)
        try:
            async with self.coordinator.semaphore:
                stream = getattr(self.client, "stream", None)
                if callable(stream):
                    async with stream(
                        "GET", url, timeout=120, headers=headers
                    ) as response:
                        status_code = int(getattr(response, "status_code", 200))
                        if not 200 <= status_code < 300:
                            raise AssetDownloadError(
                                f"HTTP {status_code} for {url}",
                                status_code=status_code,
                            )
                        with temporary.open("wb") as output:
                            writer = DecodedBundleWriter(output)
                            async for chunk in response_chunks(response, self.chunk_size):
                                writer.feed(chunk)
                            result = writer.finish()
                else:
                    response = await self.client.get(
                        url, timeout=120, headers=headers
                    )
                    status_code = int(getattr(response, "status_code", 200))
                    if not 200 <= status_code < 300:
                        raise AssetDownloadError(
                            f"HTTP {status_code} for {url}", status_code=status_code
                        )
                    with temporary.open("wb") as output:
                        writer = DecodedBundleWriter(output)
                        writer.feed(response_content(response))
                        result = writer.finish()
            _validate_raw_size(
                path,
                int(result["raw_size"]),
                expected_size,
                tolerance=size_tolerance,
            )
            return result
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    async def _download_url(
        self,
        url: str,
        temporary: Path,
        *,
        headers_factory: Any,
        expected_size: int,
        path: str,
        size_tolerance: int,
    ) -> dict[str, Any]:
        async def once() -> dict[str, Any]:
            headers = await headers_factory()
            return await self._stream_once(
                url,
                temporary,
                headers=headers,
                expected_size=expected_size,
                path=path,
                size_tolerance=size_tolerance,
            )

        return await retry_async(
            once, self.retry_policy, label=f"download {self.provider_name} bundle {path}"
        )

    async def _publish_bundle(
        self,
        path: str,
        target: Path,
        metadata_path: Path,
        *,
        identity: dict[str, Any],
        urls: tuple[str, ...],
        headers_factory: Any,
        expected_size: int,
        size_tolerance: int = 0,
        refresh_signed_cookie: Any | None = None,
    ) -> None:
        key = str(target.resolve())
        async with self.coordinator.singleflight(key):
            if cache_is_valid(target, metadata_path, identity):
                return
            target.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)
            temporary = target.with_name(f".{target.name}.tmp-{uuid.uuid4().hex}")
            last_error: Exception | None = None
            for url in urls:
                if not url:
                    continue
                try:
                    try:
                        result = await self._download_url(
                            url,
                            temporary,
                            headers_factory=headers_factory,
                            expected_size=expected_size,
                            path=path,
                            size_tolerance=size_tolerance,
                        )
                    except AssetDownloadError as exc:
                        if exc.status_code != 403 or refresh_signed_cookie is None:
                            raise
                        await refresh_signed_cookie()
                        result = await self._download_url(
                            url,
                            temporary,
                            headers_factory=headers_factory,
                            expected_size=expected_size,
                            path=path,
                            size_tolerance=size_tolerance,
                        )
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(temporary, target)
                    atomic_write_json(
                        metadata_path,
                        {
                            "schema": 2,
                            **identity,
                            **result,
                            "expected_size": expected_size,
                        },
                    )
                    return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    last_error = exc
                    temporary.unlink(missing_ok=True)
            raise AssetUnavailable(
                f"{self.provider_name} bundle download failed for {path}: {last_error}"
            ) from last_error


class NuverseAssetBundleProvider(_BundleProviderBase):
    """Download CN MySekai bundles directly from the official CDN."""

    provider_name = "Nuverse"

    def __init__(
        self,
        client: Any,
        app_version: str,
        *,
        version_url: str,
        info_url: str,
        bundle_url: str,
        aes_key: bytes,
        aes_iv: bytes,
        coordinator: AssetDownloadCoordinator | None = None,
        retry_policy: RetryPolicy | None = None,
        chunk_size: int = 262144,
    ):
        super().__init__(
            client,
            aes_key=aes_key,
            aes_iv=aes_iv,
            coordinator=coordinator,
            retry_policy=retry_policy,
            chunk_size=chunk_size,
        )
        match = re.search(r"\d+\.\d+\.\d+", str(app_version or ""))
        if not match:
            raise AssetUnavailable(f"invalid Nuverse app version: {app_version}")
        self.app_version = match.group(0)
        self.version_url = str(version_url).rstrip("/")
        self.info_url = str(info_url).rstrip("/")
        self.bundle_url = str(bundle_url).rstrip("/")
        if not self.version_url or not self.info_url or not self.bundle_url:
            raise AssetUnavailable("asset CDN URLs are not configured")
        self.asset_version = ""
        self._manifest: dict[str, Any] | None = None
        self._manifest_lock = asyncio.Lock()

    async def _load_manifest(self) -> dict[str, Any]:
        response = await self._response(
            "GET", self.version_url.format(app_version=self.app_version), 30
        )
        asset_version = response_content(response).decode("utf-8", errors="replace").strip()
        if not re.fullmatch(r"[A-Za-z0-9._-]+", asset_version):
            raise AssetUnavailable(f"invalid Nuverse asset version: {asset_version!r}")
        response = await self._response(
            "GET",
            _cache_buster(self.info_url.format(
                app_version=self.app_version, asset_version=asset_version
            )),
            60,
        )
        try:
            manifest = decrypt_mapping(
                response_content(response),
                aes_key=self.aes_key,
                aes_iv=self.aes_iv,
                label="Nuverse AssetBundleInfo",
            )
        except Exception as exc:
            raise _asset_error(exc, "Nuverse AssetBundleInfo decoding failed") from exc
        if not isinstance(manifest.get("bundles"), dict):
            raise AssetUnavailable("Nuverse AssetBundleInfo has no bundles map")
        self.asset_version = asset_version
        self._manifest = manifest
        return manifest

    async def _ensure_manifest(self) -> dict[str, Any]:
        if self._manifest is not None:
            return self._manifest
        async with self._manifest_lock:
            if self._manifest is None:
                await self._load_manifest()
        return self._manifest

    @staticmethod
    def _path(raw_path: str) -> str:
        value = str(raw_path or "").replace("\\", "/").strip("/")
        if not value or ".." in value.split("/"):
            raise AssetUnavailable(f"invalid Nuverse bundle path: {value!r}")
        return value

    async def bundle_entry(self, raw_path: str) -> dict[str, Any]:
        raw_path = self._path(raw_path)
        manifest = self._manifest or await self._ensure_manifest()
        entry = (manifest.get("bundles") or {}).get(raw_path)
        if not isinstance(entry, dict):
            raise AssetUnavailable(f"Nuverse manifest has no bundle: {raw_path}")
        return copy.deepcopy(entry)

    def _bundle_mapping(self, raw_path: str, entry: dict[str, Any]) -> tuple[str, str]:
        bundle_name = str(entry.get("bundleName") or "").replace("\\", "/").strip("/")
        download_path = str(entry.get("downloadPath") or "").strip("/")
        if bundle_name != raw_path or not download_path or ".." in download_path.split("/"):
            raise AssetUnavailable(f"Nuverse manifest has invalid bundle mapping: {raw_path}")
        return bundle_name, download_path

    async def fetch_bundle(self, raw_path: str) -> bytes:
        path = self._path(raw_path)
        entry = await self.bundle_entry(path)
        bundle_name, download_path = self._bundle_mapping(path, entry)
        response = await self._response(
            "GET",
            self.bundle_url.format(
                app_version=self.app_version,
                asset_version=self.asset_version,
                download_path=download_path,
                bundle_name=bundle_name,
                bundle_path=f"{download_path}/{bundle_name}",
            ),
            120,
        )
        raw = response_content(response)
        _validate_raw_size(path, len(raw), max(0, int(entry.get("fileSize") or 0)))
        try:
            return decode_bundle_bytes(raw)
        except Exception as exc:
            raise _asset_error(exc, "Nuverse bundle decoding failed") from exc

    async def download_bundle(self, raw_path: str, target: Path, metadata: Path) -> None:
        path = self._path(raw_path)
        entry = await self.bundle_entry(path)
        bundle_name, download_path = self._bundle_mapping(path, entry)
        expected_size = max(0, int(entry.get("fileSize") or 0))
        crc = str(entry.get("crc") if entry.get("crc") is not None else "")
        identity = {
            "provider": "nuverse",
            "region": "cn",
            "path": path,
            "app_version": self.app_version,
            "asset_version": self.asset_version,
            "crc": crc,
        }
        url = self.bundle_url.format(
            app_version=self.app_version,
            asset_version=self.asset_version,
            download_path=download_path,
            bundle_name=bundle_name,
            bundle_path=f"{download_path}/{bundle_name}",
        )

        async def headers() -> dict[str, str]:
            return {}

        await self._publish_bundle(
            path,
            target,
            metadata,
            identity=identity,
            urls=(url,),
            headers_factory=headers,
            expected_size=expected_size,
        )


class ColorfulPaletteAssetBundleProvider(_BundleProviderBase):
    """Download JP bundles using Colorful Palette's AppInfo and manifest APIs."""

    provider_name = "Colorful Palette"

    def __init__(
        self,
        client: Any,
        *,
        app_version: str,
        app_hash: str,
        asset_version: str,
        asset_hash: str,
        app_info_url: str,
        info_url: str,
        bundle_url: str,
        secondary_bundle_url: str = "",
        os_name: str = "ios",
        cookie: str = "",
        cookie_bootstrap_url: str = "",
        cookie_refresh_margin_seconds: int = 300,
        aes_key: bytes,
        aes_iv: bytes,
        coordinator: AssetDownloadCoordinator | None = None,
        retry_policy: RetryPolicy | None = None,
        chunk_size: int = 262144,
    ) -> None:
        super().__init__(
            client,
            aes_key=aes_key,
            aes_iv=aes_iv,
            coordinator=coordinator,
            retry_policy=retry_policy,
            chunk_size=chunk_size,
        )
        self.app_version = self._identifier("app version", app_version)
        self.app_hash = self._identifier("app hash", app_hash)
        self.asset_version = self._identifier("asset version", asset_version)
        self.asset_hash = self._identifier("asset hash", asset_hash)
        self.app_info_url = str(app_info_url).rstrip("/")
        self.info_url = str(info_url).rstrip("/")
        self.bundle_url = str(bundle_url).rstrip("/")
        self.secondary_bundle_url = str(secondary_bundle_url).rstrip("/")
        self.os_name = self._identifier("asset OS", os_name)
        if not self.app_info_url or not self.info_url or not self.bundle_url:
            raise AssetUnavailable("Colorful Palette asset URLs are not configured")
        self.cookie_manager = CloudFrontCookieManager(
            client,
            bootstrap_url=cookie_bootstrap_url,
            initial_cookie=cookie,
            refresh_margin_seconds=cookie_refresh_margin_seconds,
            retry_policy=self.retry_policy,
        )
        self._manifest: dict[str, Any] | None = None
        self._profile = ""
        self._assetbundle_host_hash = ""
        self._manifest_lock = asyncio.Lock()

    @property
    def cookie(self) -> str:
        return self.cookie_manager._cookie

    @staticmethod
    def _identifier(label: str, value: Any) -> str:
        normalized = str(value or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9._-]+", normalized):
            raise AssetUnavailable(f"invalid Colorful Palette {label}: {normalized!r}")
        return normalized

    @staticmethod
    def _path(raw_path: str) -> str:
        value = str(raw_path or "")
        decoded = unquote(value)
        segments = decoded.split("/")
        if (
            not value
            or value.startswith("/")
            or "\\" in decoded
            or any(segment in {"", ".", ".."} for segment in segments)
            or ":" in segments[0]
        ):
            raise AssetUnavailable(f"invalid Colorful Palette bundle path: {value!r}")
        return value

    @staticmethod
    def _url(template: str, allowed: set[str], **values: str) -> str:
        try:
            for _, field_name, format_spec, conversion in string.Formatter().parse(template):
                if field_name and (
                    field_name not in allowed or format_spec or conversion
                ):
                    raise ValueError(f"unsupported placeholder {field_name!r}")
            result = template.format(**values)
        except (KeyError, ValueError) as exc:
            raise AssetUnavailable(f"invalid Colorful Palette URL template: {exc}") from exc
        if not result.startswith(("https://", "http://")):
            raise AssetUnavailable("Colorful Palette URL must use HTTP(S)")
        return result

    async def _signed_response(self, url: str, timeout: float) -> Any:
        async def request(force_refresh: bool = False) -> Any:
            cookie = await self.cookie_manager.get(force_refresh=force_refresh)
            headers = self._client_headers()
            headers["Cookie"] = cookie
            return await request_response(
                self.client,
                "GET",
                url,
                timeout=timeout,
                headers=headers,
                policy=self.retry_policy,
            )

        try:
            return await request()
        except AssetDownloadError as exc:
            if exc.status_code != 403:
                raise _asset_error(exc, "Colorful Palette signed request failed") from exc
            try:
                return await request(force_refresh=True)
            except Exception as retry_exc:
                raise _asset_error(
                    retry_exc, "Colorful Palette signed request failed after Cookie refresh"
                ) from retry_exc

    async def _load_manifest(self) -> dict[str, Any]:
        app_info_url = self._url(
            self.app_info_url,
            {"app_version", "app_hash"},
            app_version=self.app_version,
            app_hash=self.app_hash,
        )
        response = await self._response("GET", _cache_buster(app_info_url), 30)
        try:
            app_info = decrypt_mapping(
                response_content(response),
                aes_key=self.aes_key,
                aes_iv=self.aes_iv,
                label="Colorful Palette AppInfo",
            )
        except Exception as exc:
            raise _asset_error(exc, "Colorful Palette AppInfo decoding failed") from exc
        self._profile = self._identifier("profile", app_info.get("profile"))
        self._assetbundle_host_hash = self._identifier(
            "assetbundle host hash", app_info.get("assetbundleHostHash")
        )

        values = {
            "profile": self._profile,
            "assetbundle_host_hash": self._assetbundle_host_hash,
            "asset_version": self.asset_version,
            "asset_hash": self.asset_hash,
            "os": self.os_name,
        }
        info_url = self._url(self.info_url, set(values), **values)
        response = await self._signed_response(_cache_buster(info_url), 60)
        try:
            manifest = decrypt_mapping(
                response_content(response),
                aes_key=self.aes_key,
                aes_iv=self.aes_iv,
                label="Colorful Palette AssetBundleInfo",
            )
        except Exception as exc:
            raise _asset_error(exc, "Colorful Palette AssetBundleInfo decoding failed") from exc
        if str(manifest.get("version") or "") not in {"", self.asset_version}:
            raise AssetUnavailable(
                "Colorful Palette AssetBundleInfo version does not match the version file"
            )
        bundles = manifest.get("bundles")
        if isinstance(bundles, list):
            bundles = {
                str(entry.get("bundleName")): entry
                for entry in bundles
                if isinstance(entry, dict) and entry.get("bundleName")
            }
            manifest["bundles"] = bundles
        if not isinstance(bundles, dict):
            raise AssetUnavailable("Colorful Palette AssetBundleInfo has no bundles map")
        self._manifest = manifest
        return manifest

    async def _ensure_manifest(self) -> dict[str, Any]:
        if self._manifest is not None:
            return self._manifest
        async with self._manifest_lock:
            if self._manifest is None:
                await self._load_manifest()
        return self._manifest

    async def bundle_entry(self, raw_path: str) -> dict[str, Any]:
        path = self._path(raw_path)
        manifest = self._manifest or await self._ensure_manifest()
        entry = (manifest.get("bundles") or {}).get(path)
        if not isinstance(entry, dict):
            raise AssetUnavailable(f"Colorful Palette manifest has no bundle: {path}")
        bundle_name = self._path(str(entry.get("bundleName") or ""))
        if bundle_name != path:
            raise AssetUnavailable(
                f"Colorful Palette manifest has invalid bundle mapping: {path}"
            )
        return copy.deepcopy(entry)

    def _bundle_url(self, template: str, bundle_path: str) -> str:
        values = {
            "profile": self._profile,
            "assetbundle_host_hash": self._assetbundle_host_hash,
            "asset_version": self.asset_version,
            "asset_hash": self.asset_hash,
            "os": self.os_name,
            "bundle_path": bundle_path,
            "bundle_name": bundle_path,
        }
        return self._url(template, set(values), **values)

    def _client_headers(self) -> dict[str, str]:
        platform = "iOS" if self.os_name.lower() == "ios" else self.os_name
        return {
            "Accept": "application/octet-stream",
            "Content-Type": "application/octet-stream",
            "Accept-Encoding": "deflate, gzip",
            "User-Agent": "UnityPlayer/2022.3.21f1 (UnityWebRequest/1.0)",
            "X-Platform": platform,
            "X-DeviceModel": "pjsk-mysekai-viewer",
            "X-OperatingSystem": platform,
            "X-Unity-Version": "2022.3.21f1",
            "X-App-Version": self.app_version,
            "X-App-Hash": self.app_hash,
        }

    async def _signed_headers(self) -> dict[str, str]:
        headers = self._client_headers()
        headers["Cookie"] = await self.cookie_manager.get()
        return headers

    async def fetch_bundle(self, raw_path: str) -> bytes:
        path = self._path(raw_path)
        entry = await self.bundle_entry(path)
        bundle_path = self._path(str(entry.get("downloadPath") or entry.get("bundleName") or ""))
        primary_url = self._bundle_url(self.bundle_url, bundle_path)
        secondary_url = (
            self._bundle_url(self.secondary_bundle_url, bundle_path)
            if self.secondary_bundle_url
            else ""
        )
        relocate = bool(entry.get("isRelocate"))
        urls = (
            (secondary_url, primary_url)
            if relocate and secondary_url
            else (primary_url, secondary_url)
        )
        last_error: Exception | None = None
        for url in urls:
            if not url:
                continue
            try:
                response = await self._signed_response(url, 120)
                raw = response_content(response)
                expected_size = max(0, int(entry.get("fileSize") or 0))
                _validate_raw_size(
                    path,
                    len(raw),
                    expected_size,
                    tolerance=max(512, int(expected_size * 0.02)),
                )
                return decode_bundle_bytes(raw)
            except Exception as exc:
                last_error = exc
        raise AssetUnavailable(f"Colorful Palette bundle fetch failed: {last_error}") from last_error

    async def download_bundle(self, raw_path: str, target: Path, metadata: Path) -> None:
        path = self._path(raw_path)
        entry = await self.bundle_entry(path)
        bundle_path = self._path(str(entry.get("downloadPath") or entry.get("bundleName") or ""))
        primary_url = self._bundle_url(self.bundle_url, bundle_path)
        secondary_url = (
            self._bundle_url(self.secondary_bundle_url, bundle_path)
            if self.secondary_bundle_url
            else ""
        )
        urls = (
            (secondary_url, primary_url)
            if bool(entry.get("isRelocate")) and secondary_url
            else (primary_url, secondary_url)
        )
        expected_size = max(0, int(entry.get("fileSize") or 0))
        bundle_hash = str(entry.get("hash") or entry.get("cacheFileName") or "")
        identity = {
            "provider": "colorful_palette",
            "region": "jp",
            "path": path,
            "app_version": self.app_version,
            "asset_version": self.asset_version,
            "asset_hash": self.asset_hash,
            "bundle_hash": bundle_hash,
        }

        async def refresh_cookie() -> None:
            await self.cookie_manager.get(force_refresh=True)

        await self._publish_bundle(
            path,
            target,
            metadata,
            identity=identity,
            urls=urls,
            headers_factory=self._signed_headers,
            expected_size=expected_size,
            size_tolerance=max(512, int(expected_size * 0.02)),
            refresh_signed_cookie=refresh_cookie,
        )


def decode_mysekai_bundle(data: bytes | bytearray | memoryview) -> bytes:
    try:
        return decode_bundle_bytes(data)
    except Exception as exc:
        raise _asset_error(exc, "MySekai bundle decoding failed") from exc
