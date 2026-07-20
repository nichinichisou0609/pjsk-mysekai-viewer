from __future__ import annotations

import asyncio
import json
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

from viewer import PROJECT_ROOT
from viewer.native_scene import build_native_scene


class GifRenderError(RuntimeError):
    """Raised when the isolated GIF pipeline cannot produce a valid GIF."""


@dataclass(frozen=True, slots=True)
class GifRenderSpec:
    """Settings for a 720p/25 FPS GIF."""

    output_size: int = 720
    render_size: int = 720
    fps: int = 25
    orbit_duration_ms: int = 6000
    tilt_deg: float = 50.0
    two_frame_pipeline: bool = True

    @property
    def frame_count(self) -> int:
        return round(self.orbit_duration_ms * self.fps / 1000)

    def validate(self) -> None:
        if not 256 <= self.output_size <= 1920:
            raise ValueError("output_size is out of range")
        if not 256 <= self.render_size <= 1920:
            raise ValueError("render_size is out of range")
        if not 15 <= self.fps <= 60:
            raise ValueError("fps is out of range")
        if not 2000 <= self.orbit_duration_ms <= 15000:
            raise ValueError("orbit_duration_ms is out of range")
        if not 10 <= self.tilt_deg <= 60:
            raise ValueError("tilt_deg is out of range")


def valid_gif(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            header = stream.read(6)
        return path.stat().st_size >= 1024 and header in {b"GIF87a", b"GIF89a"}
    except OSError:
        return False


NATIVE_RENDERER_VERSION = 10
DEFAULT_NATIVE_RENDERER = (
    PROJECT_ROOT / "native-renderer" / "target" / "release" / "pjsk-mysekai-raster"
)


def native_renderer_version(renderer_binary: Path = DEFAULT_NATIVE_RENDERER) -> str:
    """Validate the production binary and return its semantic version."""

    renderer_binary = Path(renderer_binary).resolve()
    if not renderer_binary.is_file() or not renderer_binary.stat().st_mode & 0o111:
        raise GifRenderError(f"native renderer is not executable: {renderer_binary}")
    try:
        result = subprocess.run(
            (str(renderer_binary), "--version"),
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GifRenderError(f"native renderer version check failed: {exc}") from exc
    identity = " ".join((result.stdout or result.stderr).split())
    if result.returncode or not identity.startswith("pjsk-mysekai-raster "):
        raise GifRenderError(
            identity or f"native renderer version check exited with {result.returncode}"
        )
    return identity.removeprefix("pjsk-mysekai-raster ")


def recorder_command(
    scene: Path,
    output: Path,
    spec: GifRenderSpec,
    renderer_binary: Path = DEFAULT_NATIVE_RENDERER,
    *,
    outer_scene: Path | None = None,
    outer_cache_dir: Path | None = None,
    outer_compression_level: int = 3,
) -> tuple[str, ...]:
    command = [
        str(renderer_binary),
        "--scene",
        str(scene),
        "--output",
        str(output),
        "--render-size",
        str(spec.render_size),
        "--output-size",
        str(spec.output_size),
        "--fps",
        str(spec.fps),
        "--duration-ms",
        str(spec.orbit_duration_ms),
        "--tilt-deg",
        str(spec.tilt_deg),
        "--two-frame-pipeline",
        str(spec.two_frame_pipeline).lower(),
    ]
    if outer_scene is not None and outer_cache_dir is not None:
        command.extend((
            "--outer-scene",
            str(outer_scene),
            "--outer-cache-dir",
            str(outer_cache_dir),
            "--outer-compression-level",
            str(outer_compression_level),
        ))
    return tuple(command)


class NativeRendererWorker:
    """One persistent native process retaining the most recent decoded scene."""

    def __init__(self, renderer_binary: Path = DEFAULT_NATIVE_RENDERER):
        self.renderer_binary = Path(renderer_binary).resolve()
        self._process: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._request_id = 0

    async def start(self) -> None:
        if self._process is not None and self._process.returncode is None:
            return
        native_renderer_version(self.renderer_binary)
        self._process = await asyncio.create_subprocess_exec(
            str(self.renderer_binary),
            "--worker",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    async def close(self) -> None:
        process, self._process = self._process, None
        if process is None or process.returncode is not None:
            return
        if process.stdin is not None:
            process.stdin.close()
            await process.stdin.wait_closed()
        try:
            async with asyncio.timeout(5):
                await process.wait()
        except TimeoutError:
            process.kill()
            await process.wait()

    async def render(
        self,
        scene: Path,
        output: Path,
        spec: GifRenderSpec,
        *,
        timeout_seconds: float,
        outer_scene: Path | None = None,
        outer_cache_dir: Path | None = None,
        outer_compression_level: int = 3,
    ) -> None:
        async with self._lock:
            await self.start()
            process = self._process
            if process is None or process.stdin is None or process.stdout is None:
                raise GifRenderError("native renderer worker is unavailable")
            self._request_id += 1
            request_id = self._request_id
            payload = {
                "id": request_id,
                "scene": str(scene),
                "output": str(output),
                "render_size": spec.render_size,
                "output_size": spec.output_size,
                "fps": spec.fps,
                "duration_ms": spec.orbit_duration_ms,
                "tilt_deg": spec.tilt_deg,
                "two_frame_pipeline": spec.two_frame_pipeline,
                "outer_scene": str(outer_scene) if outer_scene else None,
                "outer_cache_dir": str(outer_cache_dir) if outer_cache_dir else None,
                "outer_compression_level": outer_compression_level,
            }
            process.stdin.write(
                json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n"
            )
            await process.stdin.drain()
            try:
                async with asyncio.timeout(timeout_seconds):
                    line = await process.stdout.readline()
            except TimeoutError:
                process.kill()
                await process.wait()
                self._process = None
                raise GifRenderError("native renderer worker timed out")
            if not line:
                stderr = b""
                if process.stderr is not None:
                    stderr = await process.stderr.read()
                self._process = None
                raise GifRenderError(
                    stderr.decode("utf-8", errors="replace")[:1000]
                    or "native renderer worker exited unexpectedly"
                )
            try:
                response = json.loads(line)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise GifRenderError("native renderer worker returned invalid JSON") from exc
            if response.get("id") != request_id:
                raise GifRenderError("native renderer worker response id mismatch")
            if not response.get("ok"):
                raise GifRenderError(str(response.get("error") or "native renderer failed"))

    async def render_image(
        self,
        scene: Path,
        output: Path,
        *,
        render_size: int,
        output_size: int,
        tilt_deg: float,
        jpeg_quality: int,
        timeout_seconds: float,
        outer_scene: Path | None = None,
        outer_cache_dir: Path | None = None,
        outer_compression_level: int = 3,
    ) -> None:
        """Render a four-direction JPEG using the persistent native worker."""

        async with self._lock:
            await self.start()
            process = self._process
            if process is None or process.stdin is None or process.stdout is None:
                raise GifRenderError("native renderer worker is unavailable")
            self._request_id += 1
            request_id = self._request_id
            payload = {
                "id": request_id,
                "scene": str(scene),
                "output": str(output),
                "mode": "jpeg",
                "render_size": render_size,
                "output_size": output_size,
                "tilt_deg": tilt_deg,
                "jpeg_quality": jpeg_quality,
                "outer_scene": str(outer_scene) if outer_scene else None,
                "outer_cache_dir": str(outer_cache_dir) if outer_cache_dir else None,
                "outer_compression_level": outer_compression_level,
            }
            process.stdin.write(
                json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n"
            )
            await process.stdin.drain()
            try:
                async with asyncio.timeout(timeout_seconds):
                    line = await process.stdout.readline()
            except TimeoutError:
                process.kill()
                await process.wait()
                self._process = None
                raise GifRenderError("native renderer worker timed out")
            if not line:
                stderr = b""
                if process.stderr is not None:
                    stderr = await process.stderr.read()
                self._process = None
                raise GifRenderError(
                    stderr.decode("utf-8", errors="replace")[:1000]
                    or "native renderer worker exited unexpectedly"
                )
            try:
                response = json.loads(line)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise GifRenderError("native renderer worker returned invalid JSON") from exc
            if response.get("id") != request_id:
                raise GifRenderError("native renderer worker response id mismatch")
            if not response.get("ok"):
                raise GifRenderError(str(response.get("error") or "native renderer failed"))

    async def prewarm_outer(
        self,
        scene: Path,
        cache_dir: Path,
        spec: GifRenderSpec,
        *,
        compression_level: int,
        timeout_seconds: float,
    ) -> None:
        async with self._lock:
            await self.start()
            process = self._process
            if process is None or process.stdin is None or process.stdout is None:
                raise GifRenderError("native renderer worker is unavailable")
            self._request_id += 1
            request_id = self._request_id
            payload = {
                "id": request_id,
                "scene": str(scene),
                "output": str(cache_dir / ".prewarm-unused.gif"),
                "render_size": spec.render_size,
                "output_size": spec.output_size,
                "fps": spec.fps,
                "duration_ms": spec.orbit_duration_ms,
                "tilt_deg": spec.tilt_deg,
                "two_frame_pipeline": spec.two_frame_pipeline,
                "outer_scene": str(scene),
                "outer_cache_dir": str(cache_dir),
                "outer_compression_level": compression_level,
                "prewarm_outer": True,
            }
            process.stdin.write(
                json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n"
            )
            await process.stdin.drain()
            try:
                async with asyncio.timeout(timeout_seconds):
                    line = await process.stdout.readline()
            except TimeoutError:
                process.kill()
                await process.wait()
                self._process = None
                raise GifRenderError("native outer-cache prewarm timed out")
            if not line:
                raise GifRenderError("native renderer worker exited during prewarm")
            response = json.loads(line)
            if response.get("id") != request_id or not response.get("ok"):
                raise GifRenderError(str(response.get("error") or "outer prewarm failed"))


async def _run(
    command: tuple[str, ...],
    *,
    timeout_seconds: float,
    env: dict[str, str] | None = None,
) -> None:
    process = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    try:
        async with asyncio.timeout(timeout_seconds):
            _stdout, stderr = await process.communicate()
    except TimeoutError:
        process.kill()
        await process.communicate()
        raise GifRenderError(f"command timed out: {command[0]}")
    if process.returncode:
        message = stderr.decode("utf-8", errors="replace")[:1000]
        raise GifRenderError(message or f"{command[0]} exited with {process.returncode}")


async def render_gif(
    scene: Path,
    output: Path,
    spec: GifRenderSpec = GifRenderSpec(),
    *,
    timeout_seconds: float = 240.0,
    renderer_binary: Path = DEFAULT_NATIVE_RENDERER,
    worker: NativeRendererWorker | None = None,
    outer_scene: Path | None = None,
    outer_cache_dir: Path | None = None,
    outer_compression_level: int = 3,
) -> Path:
    """Render one orbit with the native CPU rasterizer and adaptive GIF encoder."""

    spec.validate()
    scene = scene.resolve()
    output = output.resolve()
    if not scene.is_file():
        raise GifRenderError(f"scene does not exist: {scene}")
    renderer_binary = Path(renderer_binary).resolve()
    native_renderer_version(renderer_binary)

    native_scene = scene.with_name("native_scene.json")
    if not native_scene.is_file() or native_scene.stat().st_mtime_ns < scene.stat().st_mtime_ns:
        native_scene = await asyncio.to_thread(build_native_scene, scene)

    output.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    temporary = output.parent / f".{output.name}.{token}.tmp.gif"
    try:
        if worker is None:
            await _run(
                recorder_command(
                    native_scene,
                    temporary,
                    spec,
                    renderer_binary,
                    outer_scene=outer_scene,
                    outer_cache_dir=outer_cache_dir,
                    outer_compression_level=outer_compression_level,
                ),
                timeout_seconds=timeout_seconds,
            )
        else:
            await worker.render(
                native_scene,
                temporary,
                spec,
                timeout_seconds=timeout_seconds,
                outer_scene=outer_scene,
                outer_cache_dir=outer_cache_dir,
                outer_compression_level=outer_compression_level,
            )
        if not valid_gif(temporary):
            raise GifRenderError("GIF encoder produced an invalid file")
        temporary.replace(output)
        return output
    finally:
        temporary.unlink(missing_ok=True)
