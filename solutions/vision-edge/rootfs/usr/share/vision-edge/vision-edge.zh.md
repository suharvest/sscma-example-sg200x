# 通用视觉边缘运行时 (`vision-edge`)

基于 `components/app_framework` 与静态链接的 `libvb_algo.a`（`Seeed-Solution/retail-vision` `191f0c8d`）构建的 SG2002 配置驱动通用视觉运行时（`0.2.0`）。

## 配置文件

将 `vb.config/1` JSON 配置文件放置于 `/userdata/local/apps/vision-edge.config.json`。

支持的 `app.options.output.profile`（不接受显式 `null`；缺省键即选择 `vb_default`）：
- `vb_default`：输出 `vb.frame/1`、`vb.event/1` 与 retained `vb.status/1`
- `fire_smoke_v1`：按 `publish_hz`（默认 `1.0`）输出 `fire_smoke.alert/1`
- `esk_hub_v1`：输出 `sensecraft.detection/1`、retained `sensecraft.status/1`，响应 `cmd/snapshot` 与 `cmd/control`
- `esk_device_v1`：端侧本地规则裁决并输出 `sensecraft.event/1`（`origin: "device"`）与取证快照
- `parking_counting_v1`：基于 `line_cross` + 跟踪器输出 `parking.crossing/1` 与 retained `parking.occupancy/1`（必填 `state_file` 持久化单调 `seq` 与本地日统计）
- `parking_slots_v1`：基于 `slot_coverage` 输出 retained `parking.slots/1`（要求 `camera_id == stream_id` 且必填 `state_file`；离线队列为有界内存队列，重发消息置 `replayed: true`）

## 服务端口

- RTSP：`rtsp://<device_ip>:8554/live0`
- 调试 WebSocket：`ws://<device_ip>:8001/` 与 `/results`
- 预览 HTTP（默认仅本机回环）：`http://127.0.0.1:8099/snapshot.jpg`、`/preview/<stream_id>.jpg`、`/healthz`。如需 Hub 浏览器远程拉取，显式配置 `app.options.output.preview_bind_host`（如 `"0.0.0.0"`）与可选 `preview_cors_origin`；首次预热阶段返回 `503 Retry-After: 1`。
