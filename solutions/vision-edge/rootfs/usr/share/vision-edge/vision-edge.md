# Generic Vision Edge (`vision-edge`)

Config-driven SG2002 vision runtime (`0.2.0`) reusing `components/app_framework` and statically linking `libvb_algo.a` (`Seeed-Solution/retail-vision` `191f0c8d`).

## Configuration

Place a `vb.config/1` JSON document at `/userdata/local/apps/vision-edge.config.json`.

Supported `app.options.output.profile` values (explicit `null` is rejected; omit the key for `vb_default`):
- `vb_default`: emits `vb.frame/1`, `vb.event/1`, and retained `vb.status/1`
- `fire_smoke_v1`: emits `fire_smoke.alert/1` (rate-limited by `publish_hz`, default `1.0`)
- `esk_hub_v1`: emits `sensecraft.detection/1`, retained `sensecraft.status/1`, handles `cmd/snapshot` and `cmd/control`
- `esk_device_v1`: emits `sensecraft.event/1` (`origin: "device"`), snapshots, and retained `sensecraft.status/1`
- `parking_counting_v1`: uses `line_cross` + tracker to emit `parking.crossing/1` and retained `parking.occupancy/1` (requires `state_file` for durable monotonic `seq` and local-day counters)
- `parking_slots_v1`: uses `slot_coverage` to emit retained `parking.slots/1` (`camera_id == stream_id`, requires `state_file`; note offline queue is bounded in-memory and marks queued retransmissions with `replayed: true`)

## Endpoints

- RTSP: `rtsp://<device_ip>:8554/live0`
- Debug WS: `ws://<device_ip>:8001/` (H.264) and `/results` (JSON)
- Preview HTTP (loopback by default): `http://127.0.0.1:8099/snapshot.jpg`, `/preview/<stream_id>.jpg`, `/healthz`. Set `app.options.output.preview_bind_host` (e.g. `"0.0.0.0"`) and optional `preview_cors_origin` for remote Hub browser access. First snapshot request returns `503 Retry-After: 1` while warming up.
