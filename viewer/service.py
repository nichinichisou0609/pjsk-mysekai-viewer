from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from viewer.assets import (
    ColorfulPaletteAssetBundleProvider,
    NuverseAssetBundleProvider,
)
from viewer.asset_download import AssetDownloadCoordinator, RetryPolicy
from viewer.config import Settings
from viewer.game_api import GameApiClient
from viewer.gif import (
    GifRenderError,
    GifRenderSpec,
    NATIVE_RENDERER_VERSION,
    NativeRendererWorker,
    render_gif as render_native_gif,
    valid_gif,
)
from viewer.image import ImageRenderError, render_image as render_native_image, valid_jpeg
from viewer.home_layout import (
    HOME_RENDERER_VERSION,
    HOME_SITE_IDS,
    HomeLayout,
    normalize_home_layout,
)
from viewer.home_render_assets import (
    HOME_RENDER_ENVIRONMENT_COMMON_PATH,
    HOME_RENDER_FIELD_PATH,
    ensure_home_render_bundles,
    export_home_scene,
    export_outer_scene,
)
from viewer.masterdata import MasterdataStore
from viewer.native_scene import build_native_scene
from viewer.versions import VersionInfo, VersionResolver
from viewer.video_batch import build_video_batches


logger = logging.getLogger("uvicorn.error")


class RenderError(RuntimeError):
    pass


class SiteUnavailable(RenderError):
    """The requested room site is not present or cannot be rendered."""


class HomeRenderService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.version_resolvers = {
            region: VersionResolver(config.version_file)
            for region, config in settings.regions.items()
        }
        self.masterdata_stores = {
            region: MasterdataStore(
                settings.data_root / "masterdata" / region,
                config.masterdata_base_url,
            )
            for region, config in settings.regions.items()
        }
        self.version_resolver = self.version_resolvers["cn"]
        self.masterdata = self.masterdata_stores["cn"]
        self.game_api = GameApiClient(settings.game_api_target_home_url)
        self._asset_providers: dict[tuple[Any, ...], Any] = {}
        self._render_locks: dict[str, asyncio.Lock] = {}
        self._scene_locks: dict[str, asyncio.Lock] = {}
        self._render_slots = asyncio.Semaphore(settings.renderer_max_jobs)
        self._asset_downloads = AssetDownloadCoordinator(
            settings.asset_download_concurrency
        )
        self._asset_retry_policy = RetryPolicy(
            attempts=settings.asset_retry_attempts,
            initial_backoff_ms=settings.asset_retry_initial_backoff_ms,
            max_backoff_ms=settings.asset_retry_max_backoff_ms,
        )
        worker_count = min(settings.renderer_workers, settings.renderer_max_jobs)
        self.native_workers = [
            NativeRendererWorker(settings.native_renderer_binary)
            for _ in range(worker_count)
        ]
        self._worker_queue: asyncio.Queue[NativeRendererWorker] = asyncio.Queue()

    async def start(self) -> None:
        for worker in self.native_workers:
            await worker.start()
            self._worker_queue.put_nowait(worker)

    async def close(self) -> None:
        await asyncio.gather(*(worker.close() for worker in self.native_workers))

    @staticmethod
    def _lock(locks: dict[str, asyncio.Lock], path: Path) -> asyncio.Lock:
        key = str(path.resolve())
        return locks.setdefault(key, asyncio.Lock())

    @staticmethod
    def _valid_scene(path: Path, layout_hash: str) -> bool:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            return (
                value.get("layout_hash") == layout_hash
                and bool(value.get("meshes"))
                and bool(value.get("nodes"))
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return False

    @staticmethod
    def _safe(value: str) -> str:
        result = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-")
        if not result:
            raise RenderError("invalid cache key")
        return result

    @staticmethod
    def _sanitize_error(error: Any) -> str:
        return " ".join(str(error or "render failed").split())[:400]

    def _cached_error(self, path: Path) -> str | None:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if time.time() - float(value.get("created_at") or 0) >= self.settings.error_cache_seconds:
                return None
            return self._sanitize_error(value.get("error"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None

    def _asset_provider(
        self, client: Any, region: str, versions: VersionInfo,
    ) -> Any:
        config = self.settings.region(region)
        key = (
            id(client),
            region,
            versions.app_version,
            versions.app_hash,
            versions.asset_version,
            versions.asset_hash,
        )
        cached = self._asset_providers.get(key)
        if cached is not None:
            return cached
        provider_name = config.asset_provider.strip().lower()
        if provider_name == "nuverse":
            provider: Any = NuverseAssetBundleProvider(
                client,
                versions.app_version,
                version_url=config.asset_version_url,
                info_url=config.asset_info_url,
                bundle_url=config.asset_bundle_url,
                aes_key=self.settings.asset_aes_key,
                aes_iv=self.settings.asset_aes_iv,
                coordinator=self._asset_downloads,
                retry_policy=self._asset_retry_policy,
                chunk_size=self.settings.asset_download_chunk_size,
            )
        elif provider_name == "colorful_palette":
            provider = ColorfulPaletteAssetBundleProvider(
                client,
                app_version=versions.app_version,
                app_hash=versions.app_hash,
                asset_version=versions.asset_version,
                asset_hash=versions.asset_hash,
                app_info_url=config.asset_app_info_url,
                info_url=config.asset_info_url,
                bundle_url=config.asset_bundle_url,
                secondary_bundle_url=config.asset_secondary_bundle_url,
                os_name=config.asset_os or "ios",
                cookie=config.asset_cookie,
                cookie_bootstrap_url=config.asset_cookie_bootstrap_url,
                cookie_refresh_margin_seconds=(
                    config.asset_cookie_refresh_margin_seconds
                ),
                aes_key=self.settings.asset_aes_key,
                aes_iv=self.settings.asset_aes_iv,
                coordinator=self._asset_downloads,
                retry_policy=self._asset_retry_policy,
                chunk_size=self.settings.asset_download_chunk_size,
            )
        else:
            raise RenderError(
                f"unsupported asset provider for region {region}: {config.asset_provider!r}"
            )
        self._asset_providers[key] = provider
        return provider

    @staticmethod
    def _atomic_error(path: Path, error: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
        temporary.write_text(
            json.dumps({"created_at": time.time(), "error": str(error)}, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temporary, path)

    async def _ensure_scene(
        self,
        client: Any,
        *,
        layout: Any,
        region: str,
        app_version: str,
        app_hash: str,
        asset_version: str,
        asset_hash: str,
    ) -> Path:
        scene_dir = (
            self.settings.data_root
            / "scenes"
            / region
            / f"site{layout.site_id}"
            / self._safe(asset_version)
            / f"{layout.layout_hash}-{HOME_RENDERER_VERSION}"
        )
        manifest = scene_dir / "scene.json"
        if self._valid_scene(manifest, layout.layout_hash):
            return manifest
        lock = self._lock(self._scene_locks, scene_dir)
        async with lock:
            if self._valid_scene(manifest, layout.layout_hash):
                return manifest
            temporary = scene_dir.parent / f".tmp-{uuid.uuid4().hex}"
            shutil.rmtree(temporary, ignore_errors=True)
            temporary.mkdir(parents=True)
            try:
                logger.info(
                    "preparing scene on demand: site=%s layout=%s asset_version=%s",
                    layout.site_id,
                    layout.layout_hash,
                    asset_version,
                )
                bundles = await ensure_home_render_bundles(
                    client,
                    server_config_id=1,
                    server=region,
                    app_version=app_version,
                    asset_version=asset_version,
                    layout=layout,
                    root=self.settings.data_root / "assets" / region,
                    provider=self._asset_provider(
                        client,
                        region,
                        VersionInfo(
                            app_version,
                            "",
                            asset_version,
                            app_hash=app_hash,
                            asset_hash=asset_hash,
                        ),
                    ),
                )
                exported = await asyncio.to_thread(
                    export_home_scene,
                    layout,
                    bundles,
                    temporary,
                    asset_version=asset_version,
                    include_outer_scenery=False,
                )
                exported.write(temporary / "scene.json")
                await asyncio.to_thread(build_video_batches, temporary / "scene.json")
                await asyncio.to_thread(build_native_scene, temporary / "scene.json")
                if not self._valid_scene(temporary / "scene.json", layout.layout_hash):
                    raise RenderError("scene exporter produced invalid geometry")
                scene_dir.parent.mkdir(parents=True, exist_ok=True)
                if scene_dir.is_dir():
                    shutil.rmtree(scene_dir)
                os.replace(temporary, scene_dir)
            except BaseException:
                shutil.rmtree(temporary, ignore_errors=True)
                raise
            return manifest

    def _outer_scene_dir(
        self,
        *,
        region: str,
        asset_version: str,
        site_level: int,
    ) -> Path:
        return (
            self.settings.data_root
            / "outer_scenes"
            / region
            / self._safe(asset_version)
            / f"rank{int(site_level)}"
            / f"r{HOME_RENDERER_VERSION}"
        )

    def _outer_frame_cache_dir(
        self,
        *,
        region: str,
        asset_version: str,
        site_level: int,
        spec: GifRenderSpec,
    ) -> Path:
        return (
            self.settings.data_root
            / "outer_frames"
            / region
            / self._safe(asset_version)
            / f"rank{int(site_level)}"
            / (
                f"n{NATIVE_RENDERER_VERSION}-{spec.render_size}-"
                f"{spec.frame_count}-{spec.tilt_deg:g}"
            )
        )

    def _outer_static_frame_cache_dir(
        self,
        *,
        region: str,
        asset_version: str,
        site_level: int,
    ) -> Path:
        return (
            self.settings.data_root
            / "outer_frames"
            / region
            / self._safe(asset_version)
            / f"rank{int(site_level)}"
            / (
                f"n{NATIVE_RENDERER_VERSION}-static-"
                f"{self.settings.static_render_size}-4-50"
            )
        )

    async def _ensure_outer_scene(
        self,
        client: Any,
        *,
        layout: Any,
        region: str,
        versions: VersionInfo,
    ) -> Path:
        scene_dir = self._outer_scene_dir(
            region=region,
            asset_version=versions.asset_version,
            site_level=layout.site_level,
        )
        manifest = scene_dir / "scene.json"
        layout_hash = f"outer-rank{layout.site_level}"
        if self._valid_scene(manifest, layout_hash):
            return manifest
        lock = self._lock(self._scene_locks, scene_dir)
        async with lock:
            if self._valid_scene(manifest, layout_hash):
                return manifest
            temporary = scene_dir.parent / f".tmp-{uuid.uuid4().hex}"
            shutil.rmtree(temporary, ignore_errors=True)
            temporary.mkdir(parents=True)
            try:
                logger.info(
                    "preparing shared outdoor scenery: region=%s rank=%s asset_version=%s",
                    region,
                    layout.site_level,
                    versions.asset_version,
                )
                bundles = await ensure_home_render_bundles(
                    client,
                    server_config_id=1,
                    server=region,
                    app_version=versions.app_version,
                    asset_version=versions.asset_version,
                    layout=layout,
                    root=self.settings.data_root / "assets" / region,
                    provider=self._asset_provider(client, region, versions),
                    required_roots=(
                        HOME_RENDER_FIELD_PATH,
                        HOME_RENDER_ENVIRONMENT_COMMON_PATH,
                    ),
                )
                exported = await asyncio.to_thread(
                    export_outer_scene,
                    layout,
                    bundles,
                    temporary,
                    asset_version=versions.asset_version,
                )
                exported.write(temporary / "scene.json")
                await asyncio.to_thread(build_video_batches, temporary / "scene.json")
                await asyncio.to_thread(build_native_scene, temporary / "scene.json")
                if not self._valid_scene(temporary / "scene.json", layout_hash):
                    raise RenderError("outer scene exporter produced invalid geometry")
                scene_dir.parent.mkdir(parents=True, exist_ok=True)
                if scene_dir.is_dir():
                    shutil.rmtree(scene_dir)
                os.replace(temporary, scene_dir)
            except BaseException:
                shutil.rmtree(temporary, ignore_errors=True)
                raise
        return manifest

    @staticmethod
    def _outer_layout(
        masterdata: dict[str, Any],
        versions: VersionInfo,
        site_level: int,
    ) -> HomeLayout:
        level = next(
            (
                row
                for row in masterdata.get("mysekaiSiteLevels.json", ())
                if int(row.get("mysekaiSiteId") or 0) == 1
                and int(row.get("level") or 0) == site_level
            ),
            None,
        )
        if level is None:
            raise RenderError(f"masterdata has no outdoor Site Level {site_level}")
        level_id = int(level.get("id") or 0)
        floor = next(
            (
                row
                for row in masterdata.get("mysekaiSiteLayouts.json", ())
                if int(row.get("mysekaiSiteLevelId") or 0) == level_id
                and row.get("mysekaiLayoutType") == "floor"
            ),
            {},
        )
        return HomeLayout(
            layout_hash=f"outer-rank{site_level}",
            site_id=1,
            rank=site_level,
            site_level_id=level_id,
            site_level=site_level,
            width=float(floor.get("width") or 80),
            depth=float(floor.get("depth") or 80),
            height=float(floor.get("height") or 10),
            fixtures=(),
            surface_appearances=(),
            version_envelope=(
                ("app_version", versions.app_version),
                ("data_version", versions.data_version),
                ("asset_version", versions.asset_version),
            ),
        )

    async def prewarm_outer_scenery(self, client: Any) -> None:
        """Build Rank scenes and their raster layers without blocking startup."""
        for region in self.settings.outer_prerender_regions:
            try:
                versions = self.version_resolvers[region].load()
                masterdata = await self.masterdata_stores[region].get(
                    client,
                    versions.data_version,
                )
            except Exception:
                logger.exception("outer scenery prewarm setup failed: region=%s", region)
                continue
            for rank in range(1, 6):
                try:
                    layout = self._outer_layout(masterdata, versions, rank)
                    scene = await self._ensure_outer_scene(
                        client,
                        layout=layout,
                        region=region,
                        versions=versions,
                    )
                    spec = GifRenderSpec(
                        render_size=720,
                        output_size=720,
                        two_frame_pipeline=self.settings.renderer_two_frame_pipeline,
                    )
                    cache_dir = self._outer_frame_cache_dir(
                        region=region,
                        asset_version=versions.asset_version,
                        site_level=layout.site_level,
                        spec=spec,
                    )
                    worker = await self._worker_queue.get()
                    try:
                        async with self._render_slots:
                            await worker.prewarm_outer(
                                scene.with_name("native_scene.json"),
                                cache_dir,
                                spec,
                                compression_level=(
                                    self.settings.outer_frame_cache_compression_level
                                ),
                                timeout_seconds=self.settings.renderer_timeout_seconds,
                            )
                    finally:
                        self._worker_queue.put_nowait(worker)
                    logger.info(
                        "outer scenery prewarm complete: region=%s rank=%s",
                        region,
                        layout.site_level,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception(
                        "outer scenery prewarm failed: region=%s rank=%s",
                        region,
                        rank,
                    )

    async def render_gif(
        self,
        client: Any,
        *,
        region: str,
        target_user_id: str,
        site: str = "outside",
    ) -> Path:
        try:
            resolver = self.version_resolvers[region]
            masterdata_store = self.masterdata_stores[region]
        except KeyError as exc:
            raise RenderError(f"unsupported region: {region}") from exc
        versions = resolver.load()
        target_home, masterdata = await asyncio.gather(
            self.game_api.fetch_target_home(
                client, region=region, target_user_id=target_user_id
            ),
            masterdata_store.get(client, versions.data_version),
        )
        site_key = str(site or "outside").strip().lower()
        if site_key not in HOME_SITE_IDS:
            raise SiteUnavailable(f"unsupported MySekai site: {site}")
        try:
            layout = normalize_home_layout(
                target_home,
                masterdata,
                {},
                app_version=versions.app_version,
                data_version=versions.data_version,
                asset_version=versions.asset_version,
                site_id=HOME_SITE_IDS[site_key],
            )
        except ValueError as exc:
            raise SiteUnavailable(
                f"target user has no MySekai site for {site_key}"
            ) from exc
        gif_spec = GifRenderSpec(
            render_size=self.settings.indoor_render_size if layout.site_id != 1 else 720,
            output_size=self.settings.indoor_output_size if layout.site_id != 1 else 720,
            two_frame_pipeline=self.settings.renderer_two_frame_pipeline,
        )
        key = (
            f"site{layout.site_id}-{self._safe(versions.asset_version)}-{layout.layout_hash}-"
            f"r{HOME_RENDERER_VERSION}-g{NATIVE_RENDERER_VERSION}-"
            f"{gif_spec.render_size}-{gif_spec.output_size}-{gif_spec.fps}-"
            f"{gif_spec.orbit_duration_ms}-{gif_spec.tilt_deg:g}-"
            f"p{int(gif_spec.two_frame_pipeline)}"
        )
        render_dir = self.settings.data_root / "gifs" / region / target_user_id / key
        output = render_dir / "home.gif"
        if valid_gif(output):
            return output
        error_path = render_dir.parent / f"{render_dir.name}.error.json"
        if cached_error := self._cached_error(error_path):
            raise RenderError(cached_error)
        lock = self._lock(self._render_locks, render_dir)
        async with lock:
            if valid_gif(output):
                return output
            temporary = render_dir.parent / f".{render_dir.name}.tmp-{uuid.uuid4().hex}"
            shutil.rmtree(temporary, ignore_errors=True)
            temporary.mkdir(parents=True)
            worker = await self._worker_queue.get()
            try:
                outer_scene: Path | None = None
                outer_cache_dir: Path | None = None
                if layout.site_id == 1:
                    outer_manifest = await self._ensure_outer_scene(
                        client,
                        layout=layout,
                        region=region,
                        versions=versions,
                    )
                    outer_scene = outer_manifest.with_name("native_scene.json")
                    outer_cache_dir = self._outer_frame_cache_dir(
                        region=region,
                        asset_version=versions.asset_version,
                        site_level=layout.site_level,
                        spec=gif_spec,
                    )
                scene = await self._ensure_scene(
                    client,
                    layout=layout,
                    region=region,
                    app_version=versions.app_version,
                    app_hash=versions.app_hash,
                    asset_version=versions.asset_version,
                    asset_hash=versions.asset_hash,
                )
                async with self._render_slots:
                    await render_native_gif(
                        scene,
                        temporary / "home.gif",
                        gif_spec,
                        timeout_seconds=self.settings.renderer_timeout_seconds,
                        renderer_binary=self.settings.native_renderer_binary,
                        worker=worker,
                        outer_scene=outer_scene,
                        outer_cache_dir=outer_cache_dir,
                        outer_compression_level=(
                            self.settings.outer_frame_cache_compression_level
                        ),
                    )
                if not valid_gif(temporary / "home.gif"):
                    raise RenderError("native renderer produced an invalid GIF")
                logger.info(
                    "GIF render complete: target=%s size_bytes=%d resolution=%dx%d frames=%d",
                    target_user_id,
                    (temporary / "home.gif").stat().st_size,
                    gif_spec.output_size,
                    gif_spec.output_size,
                    gif_spec.frame_count,
                )
                render_dir.parent.mkdir(parents=True, exist_ok=True)
                if render_dir.is_dir():
                    shutil.rmtree(render_dir)
                os.replace(temporary, render_dir)
                error_path.unlink(missing_ok=True)
                return output
            except Exception as exc:
                shutil.rmtree(temporary, ignore_errors=True)
                await asyncio.to_thread(
                    self._atomic_error, error_path, self._sanitize_error(exc)
                )
                if isinstance(exc, (RenderError, GifRenderError)):
                    raise RenderError(self._sanitize_error(exc)) from exc
                raise RenderError(self._sanitize_error(exc)) from exc
            finally:
                self._worker_queue.put_nowait(worker)

    async def render_image(
        self,
        client: Any,
        *,
        region: str,
        target_user_id: str,
        site: str = "outside",
    ) -> Path:
        try:
            resolver = self.version_resolvers[region]
            masterdata_store = self.masterdata_stores[region]
        except KeyError as exc:
            raise RenderError(f"unsupported region: {region}") from exc
        versions = resolver.load()
        target_home, masterdata = await asyncio.gather(
            self.game_api.fetch_target_home(
                client, region=region, target_user_id=target_user_id
            ),
            masterdata_store.get(client, versions.data_version),
        )
        site_key = str(site or "outside").strip().lower()
        if site_key not in HOME_SITE_IDS:
            raise SiteUnavailable(f"unsupported MySekai site: {site}")
        try:
            layout = normalize_home_layout(
                target_home,
                masterdata,
                {},
                app_version=versions.app_version,
                data_version=versions.data_version,
                asset_version=versions.asset_version,
                site_id=HOME_SITE_IDS[site_key],
            )
        except ValueError as exc:
            raise SiteUnavailable(
                f"target user has no MySekai site for {site_key}"
            ) from exc
        if self.settings.static_output_size != self.settings.static_render_size * 2:
            raise RenderError("static image output size is not twice the render size")
        key = (
            f"site{layout.site_id}-{self._safe(versions.asset_version)}-{layout.layout_hash}-"
            f"r{HOME_RENDERER_VERSION}-g{NATIVE_RENDERER_VERSION}-"
            f"{self.settings.static_render_size}-{self.settings.static_output_size}-"
            f"q{self.settings.static_jpeg_quality}-t50"
        )
        render_dir = self.settings.data_root / "images" / region / target_user_id / key
        output = render_dir / "home.jpg"
        if valid_jpeg(output):
            return output
        error_path = render_dir.parent / f"{render_dir.name}.error.json"
        if cached_error := self._cached_error(error_path):
            raise RenderError(cached_error)
        lock = self._lock(self._render_locks, render_dir)
        async with lock:
            if valid_jpeg(output):
                return output
            temporary = render_dir.parent / f".{render_dir.name}.tmp-{uuid.uuid4().hex}"
            shutil.rmtree(temporary, ignore_errors=True)
            temporary.mkdir(parents=True)
            worker = await self._worker_queue.get()
            try:
                outer_scene: Path | None = None
                outer_cache_dir: Path | None = None
                if layout.site_id == 1:
                    outer_manifest = await self._ensure_outer_scene(
                        client,
                        layout=layout,
                        region=region,
                        versions=versions,
                    )
                    outer_scene = outer_manifest.with_name("native_scene.json")
                    outer_cache_dir = self._outer_static_frame_cache_dir(
                        region=region,
                        asset_version=versions.asset_version,
                        site_level=layout.site_level,
                    )
                scene = await self._ensure_scene(
                    client,
                    layout=layout,
                    region=region,
                    app_version=versions.app_version,
                    app_hash=versions.app_hash,
                    asset_version=versions.asset_version,
                    asset_hash=versions.asset_hash,
                )
                async with self._render_slots:
                    await render_native_image(
                        scene,
                        temporary / "home.jpg",
                        render_size=self.settings.static_render_size,
                        output_size=self.settings.static_output_size,
                        tilt_deg=50.0,
                        jpeg_quality=self.settings.static_jpeg_quality,
                        timeout_seconds=self.settings.renderer_timeout_seconds,
                        renderer_binary=self.settings.native_renderer_binary,
                        worker=worker,
                        outer_scene=outer_scene,
                        outer_cache_dir=outer_cache_dir,
                        outer_compression_level=(
                            self.settings.outer_frame_cache_compression_level
                        ),
                    )
                if not valid_jpeg(temporary / "home.jpg"):
                    raise RenderError("native renderer produced an invalid JPEG")
                logger.info(
                    "JPEG render complete: target=%s size_bytes=%d resolution=%dx%d",
                    target_user_id,
                    (temporary / "home.jpg").stat().st_size,
                    self.settings.static_output_size,
                    self.settings.static_output_size,
                )
                render_dir.parent.mkdir(parents=True, exist_ok=True)
                if render_dir.is_dir():
                    shutil.rmtree(render_dir)
                os.replace(temporary, render_dir)
                error_path.unlink(missing_ok=True)
                return output
            except Exception as exc:
                shutil.rmtree(temporary, ignore_errors=True)
                await asyncio.to_thread(
                    self._atomic_error, error_path, self._sanitize_error(exc)
                )
                if isinstance(exc, (RenderError, ImageRenderError)):
                    raise RenderError(self._sanitize_error(exc)) from exc
                raise RenderError(self._sanitize_error(exc)) from exc
            finally:
                self._worker_queue.put_nowait(worker)
