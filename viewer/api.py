from __future__ import annotations

from contextlib import asynccontextmanager
import asyncio
import hashlib
import logging
from pathlib import Path
from typing import Literal

import httpx
import setproctitle
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from viewer import __version__
from viewer.config import load_settings
from viewer.game_api import GameApiError
from viewer.gif import native_renderer_version
from viewer.service import HomeRenderService, RenderError, SiteUnavailable


logger = logging.getLogger("uvicorn.error")
setproctitle.setproctitle("pjsk-mysekai-view")


class GifRenderRequest(BaseModel):
    region: Literal["cn", "jp"] = "cn"
    target_user_id: str = Field(pattern=r"^\d{14,20}$")
    site: Literal["outside", "1f", "2f", "3f"] = "outside"


settings = load_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.data_root.mkdir(parents=True, exist_ok=True)
    app.state.native_renderer_version = native_renderer_version(
        settings.native_renderer_binary
    )
    app.state.http = httpx.AsyncClient(follow_redirects=True)
    app.state.renderer = HomeRenderService(settings)
    prewarm_task: asyncio.Task[None] | None = None
    try:
        await app.state.renderer.start()
        versions = app.state.renderer.version_resolver.load()
        await app.state.renderer.masterdata.get(app.state.http, versions.data_version)
        app.state.gif_paths = {}
        app.state.image_paths = {}
        logger.info(
            "startup ready: workers=%d, max_jobs=%d, asset_bundles=on-demand, "
            "asset_download_concurrency=%d, scene_prerender=%s",
            len(app.state.renderer.native_workers),
            settings.renderer_max_jobs,
            settings.asset_download_concurrency,
            "background" if settings.outer_prerender else "disabled",
        )
        if settings.outer_prerender:
            prewarm_task = asyncio.create_task(
                app.state.renderer.prewarm_outer_scenery(app.state.http),
                name="outer-scenery-prewarm",
            )
        yield
    finally:
        if prewarm_task is not None:
            prewarm_task.cancel()
            await asyncio.gather(prewarm_task, return_exceptions=True)
        await app.state.renderer.close()
        await app.state.http.aclose()


app = FastAPI(
    title="PJSK MySekai Viewer",
    version=__version__,
    lifespan=lifespan,
)


@app.get("/health")
async def health(request: Request) -> dict[str, str | int]:
    return {
        "status": "ok",
        "version": __version__,
        "native_renderer": request.app.state.native_renderer_version,
        "workers": len(request.app.state.renderer.native_workers),
        "max_jobs": settings.renderer_max_jobs,
        "two_frame_pipeline": int(settings.renderer_two_frame_pipeline),
        "outer_prerender": int(settings.outer_prerender),
        "static_render_size": settings.static_render_size,
        "static_output_size": settings.static_output_size,
    }


async def _render_gif_path(body: GifRenderRequest, request: Request) -> Path:
    try:
        return await request.app.state.renderer.render_gif(
            request.app.state.http,
            region=body.region,
            target_user_id=body.target_user_id,
            site=body.site,
        )
    except GameApiError as exc:
        status = 404 if exc.status_code == 404 else 502
        raise HTTPException(status, str(exc)) from exc
    except SiteUnavailable as exc:
        raise HTTPException(422, str(exc)) from exc
    except RenderError as exc:
        raise HTTPException(500, str(exc)) from exc


async def _render_image_path(body: GifRenderRequest, request: Request) -> Path:
    try:
        return await request.app.state.renderer.render_image(
            request.app.state.http,
            region=body.region,
            target_user_id=body.target_user_id,
            site=body.site,
        )
    except GameApiError as exc:
        status = 404 if exc.status_code == 404 else 502
        raise HTTPException(status, str(exc)) from exc
    except SiteUnavailable as exc:
        raise HTTPException(422, str(exc)) from exc
    except RenderError as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/render-gif", response_class=FileResponse)
async def render_home_gif(body: GifRenderRequest, request: Request):
    path = await _render_gif_path(body, request)
    return FileResponse(
        path,
        media_type="image/gif",
        filename=f"mysekai-home-{body.site}-{body.target_user_id}.gif",
        headers={"Cache-Control": "private, max-age=86400"},
    )


@app.post("/render-gif-url")
async def render_home_gif_url(body: GifRenderRequest, request: Request) -> dict[str, str]:
    path = await _render_gif_path(body, request)
    signature = f"{path.resolve()}:{path.stat().st_mtime_ns}:{path.stat().st_size}"
    cache_token = hashlib.sha256(signature.encode()).hexdigest()[:32]
    paths: dict[str, Path] = request.app.state.gif_paths
    paths[cache_token] = path
    if len(paths) > 1024:
        paths.pop(next(iter(paths)))
    base_url = settings.public_base_url or str(request.base_url).rstrip("/")
    return {"url": f"{base_url}/gif/{cache_token}"}


@app.get("/gif/{cache_token}", response_class=FileResponse)
async def get_rendered_gif(cache_token: str, request: Request):
    if len(cache_token) != 32 or any(value not in "0123456789abcdef" for value in cache_token):
        raise HTTPException(404, "gif not found")
    path: Path | None = request.app.state.gif_paths.get(cache_token)
    if path is None or not path.is_file():
        raise HTTPException(404, "gif not found")
    return FileResponse(
        path,
        media_type="image/gif",
        filename="mysekai-home.gif",
        content_disposition_type="inline",
        headers={"Cache-Control": "private, max-age=86400"},
    )


@app.post("/render-image", response_class=FileResponse)
async def render_home_image(body: GifRenderRequest, request: Request):
    path = await _render_image_path(body, request)
    return FileResponse(
        path,
        media_type="image/jpeg",
        filename=f"mysekai-home-{body.site}-{body.target_user_id}.jpg",
        headers={"Cache-Control": "private, max-age=86400"},
    )


@app.post("/render-image-url")
async def render_home_image_url(
    body: GifRenderRequest, request: Request
) -> dict[str, str]:
    path = await _render_image_path(body, request)
    signature = f"{path.resolve()}:{path.stat().st_mtime_ns}:{path.stat().st_size}"
    cache_token = hashlib.sha256(signature.encode()).hexdigest()[:32]
    paths: dict[str, Path] = request.app.state.image_paths
    paths[cache_token] = path
    if len(paths) > 1024:
        paths.pop(next(iter(paths)))
    base_url = settings.public_base_url or str(request.base_url).rstrip("/")
    return {"url": f"{base_url}/image/{cache_token}"}


@app.get("/image/{cache_token}", response_class=FileResponse)
async def get_rendered_image(cache_token: str, request: Request):
    if len(cache_token) != 32 or any(
        value not in "0123456789abcdef" for value in cache_token
    ):
        raise HTTPException(404, "image not found")
    path: Path | None = request.app.state.image_paths.get(cache_token)
    if path is None or not path.is_file():
        raise HTTPException(404, "image not found")
    return FileResponse(
        path,
        media_type="image/jpeg",
        filename="mysekai-home.jpg",
        content_disposition_type="inline",
        headers={"Cache-Control": "private, max-age=86400"},
    )
