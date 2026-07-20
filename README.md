# pjsk-mysekai-viewer

根据用户 UID 获取国服或日服 MySekai Home 布局，并生成四方向静态 JPEG 或 360° 俯拍环视 GIF 的 HTTP 服务。

## 处理流程

```text
game API Home 数据
  -> Python 布局规范化与 Unity AssetBundle 导出
  -> 用户 native_scene.json + 共享 Rank 外圈场景
  -> Rust 复用外圈 RGBA/深度缓存并光栅化用户内容
  -> 四方向 1920×1920 图像
  -> 3840×3840 JPEG 方阵，或 GIF 编码
```

## 效果展示

| 室外 Site | 1F |
| --- | --- |
| ![室外](assets/showcase-outdoor.png) | ![1F](assets/showcase-1f.png) |

## 注意事项

本项目完全由 AI 辅助生成。代码可能存在错误或逻辑漏洞；部署前请自行审查和测试，使用风险由部署者承担。

## 功能

- `POST /render-gif`：直接返回 GIF 文件。
- `POST /render-gif-url`：返回可下载的 GIF URL。
- `GET /gif/{cache_token}`：下载已生成的 GIF。
- `POST /render-image`：直接返回四方向 JPEG 文件。
- `POST /render-image-url`：返回可下载的 JPEG URL。
- `GET /image/{cache_token}`：下载已生成的 JPEG。
- `GET /health`：返回服务状态、Rust 渲染器版本和并发配置。
- 默认静态输出为四张 1920×1920 方向图合成的 3840×3840 JPEG。
- GIF 输出保持 720×720、150 帧、25 FPS、6 秒的完整环视动画。
- 请求字段 `site` 可设为 `1f`、`2f`、`3f` 生成对应房间楼层。
- 支持最多 3 个 Rust worker 并发和可配置的两帧渲染/编码流水线。
- Rank 1–5 的室外围景按版本共享，并预渲染颜色与深度。
- 按 Home 布局缓存场景、纹理 atlas 和渲染结果。

## 部署

运行环境：Python 3.12、Rust 1.97.1、Cargo 和 `uv`。

```bash
cd /root/pjsk-mysekai-viewer
uv sync

cd native-renderer
cargo build --release

cd ..
cp config.example.yaml config.yaml
# 根据实际环境填写 config.yaml
```

资源接口、CDN、下载并发和重试参数均由 `config.yaml` 配置。

## 启动

```bash
cd /root/pjsk-mysekai-viewer
uv run python app.py
```

## 渲染性能开关

以下环境变量由 Rust native renderer 读取：

| 变量 | 默认值 | 可选值与用途 |
| --- | --- | --- |
| `PJSK_GIF_MODE` | `global-lut` | `global-lut` 使用全局 Wu 调色板与 RGB565 LUT；`legacy` 恢复逐帧量化 |
| `PJSK_GIF_PALETTE_COLORS` | 全局模式 `64`，legacy `196` | `2..256` |
| `PJSK_GIF_GLOBAL_SAMPLE_STRIDE` | `16` | 全局调色板采样步长，`1..64` |
| `PJSK_OUTPUT_CODEC` | `gif` | `gif` 或 `x264`/`h264`/`mp4` |
| `PJSK_X264_THREADS` | `1` | x264 编码线程数，`1..64` |
| `PJSK_FFMPEG_BIN` | `ffmpeg` | FFmpeg 可执行文件路径 |
| `PJSK_TEXTURE_FILTER` | `trilinear` | `trilinear`、`bilinear` 或 `nearest` |
| `PJSK_FAST_SHADING` | 关闭 | `1` 启用常量三角形着色 |
| `PJSK_RASTER_SIMD` | 关闭 | `1` 启用 x86_64 SSE2 四像素 coverage/depth 预判 |
| `PJSK_SCANLINE_SPANS` | 关闭 | `1` 启用 scanline span 裁剪 |
| `PJSK_RASTER_COUNTERS` | 关闭 | `1` 收集 fragment 统计，仅建议性能分析时使用 |

`global-lut`、`bilinear`/`nearest`、fast shading 和 scanline/SIMD 组合可能改变像素。
`PJSK_OUTPUT_CODEC=x264` 目前是 native renderer 与性能工具的可选输出；HTTP
`/render-gif` 仍按 GIF 校验并返回文件，不应在未接入 MP4 响应契约时对服务全局启用 x264。

例如，以单线程 x264 运行 native renderer：

```bash
PJSK_OUTPUT_CODEC=x264 PJSK_X264_THREADS=1 \
  native-renderer/target/release/pjsk-mysekai-raster \
  --scene /path/to/native_scene.json --output /tmp/home.mp4
```

## 请求与返回

请求：

```http
POST /render-gif-url
Content-Type: application/json

{"region":"cn","target_user_id":"1234567890123456789","site":"outside"}
```

`region` 支持 `cn` 和 `jp`。日服请求示例：

```json
{"region":"jp","target_user_id":"1234567890123456789","site":"2f"}
```

成功返回：

```json
{"url":"http://127.0.0.1:8810/gif/<cache_token>"}
```

静态 JPEG 请求：

```http
POST /render-image-url
Content-Type: application/json

{"region":"cn","target_user_id":"1234567890123456789","site":"1f"}
```

成功返回：

```json
{"url":"http://127.0.0.1:8810/image/<cache_token>"}
```

`POST /render-gif` 成功时返回 `Content-Type: image/gif` 的文件响应。
`POST /render-image` 成功时返回 `Content-Type: image/jpeg` 的文件响应。

常见错误状态：

- `404`：目标用户不存在或其 Home 无法访问。
- `422`：请求参数格式错误，或目标用户没有请求的 MySekai 楼层。
- `500`：场景导出或 Rust 渲染失败。
- `502`：game API 请求失败。

## 项目参考

- [Moesekai](https://github.com/StarMoe-org/Moesekai)：参考其 MySekai 预览器的功能
- [Haruki-Sekai-API](https://github.com/Team-Haruki/Haruki-Sekai-API)：提供游戏数据代理服务
- [Haruki-Sekai-Asset-Updater](https://github.com/Team-Haruki/Haruki-Sekai-Asset-Updater)：参考资源下载、重试与缓存设计

## License

本项目代码采用 [MIT License](LICENSE)。参考项目及第三方依赖分别遵循其各自的
开源协议；游戏官方资源不属于本项目许可证的授权范围。
