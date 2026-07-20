from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

from viewer.gif import GifRenderError, NativeRendererWorker, native_renderer_version
from viewer.native_scene import build_native_scene


class ImageRenderError(RuntimeError):
    """Raised when the native four-direction JPEG pipeline fails."""


def valid_jpeg(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            header = stream.read(3)
        return path.stat().st_size >= 1024 and header == b"\xff\xd8\xff"
    except OSError:
        return False


async def render_image(
    scene: Path,
    output: Path,
    *,
    render_size: int,
    output_size: int,
    tilt_deg: float = 50.0,
    jpeg_quality: int = 90,
    timeout_seconds: float = 240.0,
    renderer_binary: Path,
    worker: NativeRendererWorker | None = None,
    outer_scene: Path | None = None,
    outer_cache_dir: Path | None = None,
    outer_compression_level: int = 3,
) -> Path:
    if render_size < 256 or render_size > 1920:
        raise ImageRenderError("静态图片渲染尺寸必须在 256 到 1920 之间")
    if output_size != render_size * 2:
        raise ImageRenderError("静态图片合成尺寸必须是方向图尺寸的两倍")
    if not 1 <= jpeg_quality <= 100:
        raise ImageRenderError("JPEG 质量必须在 1 到 100 之间")
    scene = scene.resolve()
    output = output.resolve()
    renderer_binary = Path(renderer_binary).resolve()
    if not scene.is_file():
        raise ImageRenderError(f"scene does not exist: {scene}")
    try:
        native_renderer_version(renderer_binary)
        native_scene = scene.with_name("native_scene.json")
        if not native_scene.is_file() or native_scene.stat().st_mtime_ns < scene.stat().st_mtime_ns:
            native_scene = await asyncio.to_thread(build_native_scene, scene)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.parent / f".{output.name}.{uuid.uuid4().hex}.tmp.jpg"
        if worker is None:
            process = await asyncio.create_subprocess_exec(
                str(renderer_binary),
                "--scene", str(native_scene),
                "--output", str(temporary),
                "--mode", "jpeg",
                "--render-size", str(render_size),
                "--output-size", str(output_size),
                "--tilt-deg", str(tilt_deg),
                "--jpeg-quality", str(jpeg_quality),
                *( ("--outer-scene", str(outer_scene), "--outer-cache-dir", str(outer_cache_dir),
                    "--outer-compression-level", str(outer_compression_level))
                   if outer_scene is not None and outer_cache_dir is not None else () ),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                async with asyncio.timeout(timeout_seconds):
                    _stdout, stderr = await process.communicate()
            except TimeoutError as exc:
                process.kill()
                await process.communicate()
                raise ImageRenderError("静态图片渲染超时") from exc
            if process.returncode:
                raise ImageRenderError(
                    (stderr or b"").decode("utf-8", errors="replace")[:1000]
                    or f"native renderer exited with {process.returncode}"
                )
        else:
            await worker.render_image(
                native_scene,
                temporary,
                render_size=render_size,
                output_size=output_size,
                tilt_deg=tilt_deg,
                jpeg_quality=jpeg_quality,
                timeout_seconds=timeout_seconds,
                outer_scene=outer_scene,
                outer_cache_dir=outer_cache_dir,
                outer_compression_level=outer_compression_level,
            )
        if not valid_jpeg(temporary):
            raise ImageRenderError("JPEG 编码器生成了无效文件")
        temporary.replace(output)
        return output
    except (ImageRenderError, GifRenderError):
        raise
    except Exception as exc:
        raise ImageRenderError(str(exc)) from exc
    finally:
        if "temporary" in locals():
            temporary.unlink(missing_ok=True)
