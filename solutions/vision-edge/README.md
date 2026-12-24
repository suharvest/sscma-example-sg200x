# vision-edge

[中文](README.zh-CN.md)

Config-driven vision runtime for the reCamera 2002 series (SG2002, RISC-V). One package covers security detection, fire/smoke alerts, parking entry/exit counting and parking-bay occupancy: the model, the analyzers and the MQTT output format are all selected in a JSON file, so switching use cases does not require a rebuild.

This directory is the source of the published `vision-edge` **0.2.0** package:
[`vision-edge_0.2.0_riscv64.deb`](https://sensecraft-statics.seeed.cc/solution-app/vision-edge/packages/vision-edge_0.2.0_riscv64.deb)
(SHA-256 `954ab45da06e9524b79383bccea80114bf26c4aefb8c44ff28e9f0abd82ac3f0`).
See [Differences from the published package](#differences-from-the-published-package).

## What it does

- Runs a YOLOv8/YOLO11 INT8 detector (`.cvimodel`) on the SG2002 TPU.
- Tracks objects and evaluates rules with `vb_algo`, the C++ algorithm library from [Seeed-Solution/retail-vision](https://github.com/Seeed-Solution/retail-vision).
- Publishes results over MQTT, and serves RTSP, a debug WebSocket and JPEG snapshots.

`app.options.output.profile` selects the output:

| Profile | Use | Main messages |
|---|---|---|
| `vb_default` (used when the key is omitted) | Generic detections and events | `vb.frame/1`, `vb.event/1`, retained `vb.status/1` |
| `fire_smoke_v1` | Fire and smoke alerts | `fire_smoke.alert/1` |
| `esk_hub_v1` | Security, rules evaluated on a hub | `sensecraft.detection/1`, retained `sensecraft.status/1`; accepts `cmd/snapshot` and `cmd/control` |
| `esk_device_v1` | Security, rules evaluated on the camera | `sensecraft.event/1` with snapshots, retained `sensecraft.status/1` |
| `parking_counting_v1` | Entry/exit counting | `parking.crossing/1`, retained `parking.occupancy/1` |
| `parking_slots_v1` | Bay occupancy | retained `parking.slots/1` |

## Build

You need Docker, the riscv64 toolchain and the reCamera SDK, laid out as described in the repository's [AGENTS.md](../../AGENTS.md), plus a `retail-vision` checkout at commit `191f0c8d` (on its `main` branch):

```bash
export RECAMERA_ROOT=/path/to/recamera   # contains host-tools/, sg2002_recamera_emmc/ and this repository
cd "$RECAMERA_ROOT"
git clone https://github.com/Seeed-Solution/retail-vision.git
git -C retail-vision checkout 191f0c8d
git -C sscma-example-sg200x submodule update --init

docker run --rm -it --platform linux/amd64 -v "$RECAMERA_ROOT:/recamera" sophgo/tpuc_dev:v3.1 bash
```

Inside the container:

```bash
export SG200X_SDK_PATH=/recamera/sg2002_recamera_emmc
TC=/recamera/host-tools/gcc/riscv64-linux-musl-x86_64/bin
export PATH=$TC:$PATH

# 1. libwebsockets, once per clone
/recamera/sscma-example-sg200x/components/libwebsockets/fetch_and_build.sh

# 2. libvb_algo.a
VB=/recamera/retail-vision/core-cpp/vb
cmake -S $VB -B /recamera/vb-build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=$TC/riscv64-unknown-linux-musl-gcc \
  -DCMAKE_CXX_COMPILER=$TC/riscv64-unknown-linux-musl-g++ \
  -DVB_TESTS=OFF -DVB_BUILD_C_API=OFF -DVB_WITH_GST=OFF \
  -DVB_WITH_JPEG=OFF -DVB_WITH_TLS=OFF -DVB_BACKENDS=
cmake --build /recamera/vb-build --target vb_algo -j"$(nproc)"

# 3. vision-edge and its .deb
cd /recamera/sscma-example-sg200x/solutions/vision-edge
mkdir -p build && cd build
LIB=/recamera/vb-build/libvb_algo.a
cmake -DCMAKE_BUILD_TYPE=Release \
  -DVB_ALGO_LIB=$LIB -DVB_ALGO_SHA256="$(sha256sum $LIB | cut -d' ' -f1)" \
  -DVB_ALGO_INCLUDE_DIR=$VB/include -DVB_THIRD_PARTY_INCLUDE_DIR=$VB/third_party ..
make -j"$(nproc)" && cpack      # vision-edge_0.2.0_riscv64.deb
```

The archive's SHA-256 changes on every build because `ar` stores timestamps, so compute it as shown. `CMakeLists.txt` also accepts `VB_SOURCE_DIR`; that works for the host tests, but cross-compiling through it currently stops at the nested `project()` call. Use the prebuilt archive as above.

If the libwebsockets download fails inside the container, clone the version named in `fetch_and_build.sh` on the host and point `LWS_WORK_DIR` at its parent directory.

### Host tests

No SDK or riscv64 toolchain needed; requires CMake, a C++17 compiler and the OpenSSL headers. Run from the repository root:

```bash
cmake -S solutions/vision-edge/tests -B build-ve-tests -DVB_SOURCE_DIR=/path/to/retail-vision
cmake --build build-ve-tests -j && ctest --test-dir build-ve-tests --output-on-failure
```

## Install and run

```bash
scp vision-edge_0.2.0_riscv64.deb recamera@192.168.42.1:/tmp/
ssh recamera@192.168.42.1 "sudo opkg install /tmp/vision-edge_0.2.0_riscv64.deb"
```

1. Copy a model to `/userdata/local/models/` (see [Models](#models)).
2. Write `/userdata/local/apps/vision-edge.config.json`.
3. RTSP requires credentials. Put `VE_RTSP_USER=...` and `VE_RTSP_PASS=...` in `/etc/vision-edge.secrets` (owner root, mode 0600), or set `STREAM_MODE=ws` or `none` in `/etc/vision-edge.conf`.
4. Start it from the web console's app gallery or with `sudo /etc/init.d/K92vision-edge start`. Only one application can own the camera, so starting vision-edge stops other camera applications.

Example configuration for bay occupancy:

```json
{
  "schema": "vb.config/1",
  "device_id": "recamera-01",
  "backend": {
    "name": "cvi",
    "model_path": "/userdata/local/models/yolo11n_detection_cv181x_int8.cvimodel",
    "model_sha256": "bf8a6ffaec83c512c497384b922ba292f4005f2c7dc1424c905c683d01e3bb40",
    "input_size": [640, 640],
    "align": "center",
    "score_threshold": 0.35,
    "nms_threshold": 0.45,
    "decoder": { "type": "yolov8_dfl", "num_classes": 80, "reg_max": 16, "strides": [8, 16, 32] }
  },
  "tracker": { "enabled": false },
  "mqtt": { "host": "192.0.2.10", "port": 1883 },
  "streams": [{
    "stream_id": "cam-01",
    "url": "camera://vpss0",
    "options": {
      "max_fps": 2,
      "classes_filter": [2, 3, 5, 7],
      "analyzers": [{
        "name": "slot_coverage",
        "config": {
          "occupied_ratio": 0.30,
          "free_ratio": 0.15,
          "occupied_hold_s": 3.0,
          "free_hold_s": 5.0,
          "classes": [2, 3, 5, 7],
          "slots": [
            { "id": "A-01", "polygon": [[0.10, 0.45], [0.45, 0.45], [0.45, 0.90], [0.10, 0.90]] }
          ]
        }
      }]
    }
  }],
  "app": {
    "options": {
      "output": {
        "profile": "parking_slots_v1",
        "site_id": "demo-lot",
        "state_file": "/userdata/local/apps/vision-edge.slots.state.json"
      }
    }
  }
}
```

`model_sha256` is mandatory, and the application refuses to start if the file does not match. Unknown keys are rejected. If the MQTT broker needs a password, use `mqtt.password_file` or `VE_MQTT_PASSWORD` in the secrets file.

| Service | Address |
|---|---|
| RTSP | `rtsp://<device_ip>:8554/live0` |
| Debug WebSocket | `ws://<device_ip>:8001/` (H.264), `/results` (JSON) |
| Snapshot and health | `http://127.0.0.1:8099/snapshot.jpg`, `/preview/<stream_id>.jpg`, `/healthz`; loopback only unless `preview_bind_host` is set |

`privacy_blur` cannot be combined with live streams in this version: when blurring is required, the application starts only with `STREAM_MODE=none`, and snapshots are pixelated.

## Models

Models are not stored in this repository or in the package.

| Model | Used for | Download | SHA-256 | Origin and license |
|---|---|---|---|---|
| YOLO11n, COCO 80 classes | Parking | [yolo11n_detection_cv181x_int8.cvimodel](https://sensecraft-statics.seeed.cc/solution-app/recamera_ecosystem/packages/yolo11n_detection_cv181x_int8.cvimodel) | `bf8a6ffaec83c512c497384b922ba292f4005f2c7dc1424c905c683d01e3bb40` | [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO11, AGPL-3.0 |
| YOLOv8n, COCO 80 classes | Security | [yolo8n_cv181x_int8.cvimodel](https://sensecraft-statics.seeed.cc/solution-app/recamera_ecosystem/packages/yolo8n_cv181x_int8.cvimodel) | `c7d634f568fee4d7c2a6396fa4babeb2b1174980a9ef806cd3436f3793eaf8d0` | Ultralytics YOLOv8, AGPL-3.0 |
| YOLO11n fire/smoke (`0` smoke, `1` fire) | Fire and smoke | [fire_smoke_yolo11n_cv181x_int8.cvimodel](https://sensecraft-statics.seeed.cc/solution-app/fire_smoke_detection/models/fire_smoke_yolo11n_cv181x_int8.cvimodel) | `5432481c4a6e7fb802899312b5a33e335725d873d684e91f1a9f24df95634a2b` | Based on Ultralytics YOLO11n, AGPL-3.0; training data [D-Fire](https://huggingface.co/datasets/Stevebirth/fire-ulm-dfire), CC0-1.0 |

The Apache-2.0 license of this repository covers the source code only. Check the AGPL-3.0 terms, or obtain an Ultralytics commercial license, before using these models in a product.

## Differences from the published package

The application code, control scripts, init script and default files here are the ones used for the published 0.2.0 package. A package built from this repository has the same name, version, dependency, file list and scripts. The executable is not byte-identical, because the published one was linked against a different revision of the shared camera and streaming components:

- **Result timestamps.** The published package stamps results and debug video frames with the sensor capture time. Built from this repository, they carry the time at which the result was created or the frame finished encoding, which is slightly later.
- **Camera layer.** Camera orientation, focus value and key-frame requests come from `components/sophgo` here instead of a separate add-on component.

The executable built from this repository has not been tested on a device. Use the published package if you need the released build.

## License

Source code: Apache-2.0, see [LICENSE](../../LICENSE).
