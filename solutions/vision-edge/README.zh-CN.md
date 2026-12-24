# vision-edge

[English](README.md)

面向 reCamera 2002 系列（SG2002，RISC-V）的配置驱动视觉运行时。同一个安装包可用于安防检测、火焰烟雾告警、停车场出入口计数和车位占用检测：模型、分析规则和 MQTT 输出格式都在一个 JSON 文件里选择，切换用途不需要重新编译。

本目录是已发布的 `vision-edge` **0.2.0** 安装包的源码：
[`vision-edge_0.2.0_riscv64.deb`](https://sensecraft-statics.seeed.cc/solution-app/vision-edge/packages/vision-edge_0.2.0_riscv64.deb)
（SHA-256 `954ab45da06e9524b79383bccea80114bf26c4aefb8c44ff28e9f0abd82ac3f0`）。
见[与已发布安装包的差异](#与已发布安装包的差异)。

## 功能

- 在 SG2002 TPU 上运行 YOLOv8/YOLO11 INT8 检测模型（`.cvimodel`）。
- 用 [Seeed-Solution/retail-vision](https://github.com/Seeed-Solution/retail-vision) 的 C++ 算法库 `vb_algo` 做目标跟踪和规则判断。
- 通过 MQTT 发布结果，并提供 RTSP、调试 WebSocket 和 JPEG 快照。

输出格式由 `app.options.output.profile` 选择：

| Profile | 用途 | 主要消息 |
|---|---|---|
| `vb_default`（不写该键时使用） | 通用检测与事件 | `vb.frame/1`、`vb.event/1`、retained `vb.status/1` |
| `fire_smoke_v1` | 火焰烟雾告警 | `fire_smoke.alert/1` |
| `esk_hub_v1` | 安防，规则在 Hub 上判断 | `sensecraft.detection/1`、retained `sensecraft.status/1`；接受 `cmd/snapshot` 和 `cmd/control` |
| `esk_device_v1` | 安防，规则在摄像头上判断 | 带快照的 `sensecraft.event/1`、retained `sensecraft.status/1` |
| `parking_counting_v1` | 出入口计数 | `parking.crossing/1`、retained `parking.occupancy/1` |
| `parking_slots_v1` | 车位占用 | retained `parking.slots/1` |

## 编译

需要 Docker、riscv64 工具链和 reCamera SDK，目录布局见仓库的 [AGENTS.md](../../AGENTS.md)；另需 `retail-vision` 的 `191f0c8d` 提交（在其 `main` 分支上）：

```bash
export RECAMERA_ROOT=/path/to/recamera   # contains host-tools/, sg2002_recamera_emmc/ and this repository
cd "$RECAMERA_ROOT"
git clone https://github.com/Seeed-Solution/retail-vision.git
git -C retail-vision checkout 191f0c8d
git -C sscma-example-sg200x submodule update --init

docker run --rm -it --platform linux/amd64 -v "$RECAMERA_ROOT:/recamera" sophgo/tpuc_dev:v3.1 bash
```

在容器内执行：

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

`ar` 会写入时间戳，所以静态库的 SHA-256 每次编译都不同，请按上面的方式现算。`CMakeLists.txt` 也接受 `VB_SOURCE_DIR`，可用于宿主机测试；但用它交叉编译目前会在嵌套的 `project()` 处失败，请按上面的步骤先编静态库。

如果容器内下载 libwebsockets 失败，可在宿主机上克隆 `fetch_and_build.sh` 中指定的版本，再把 `LWS_WORK_DIR` 指向它的上级目录。

### 宿主机测试

不需要 SDK 和 riscv64 工具链；需要 CMake、C++17 编译器和 OpenSSL 头文件。在仓库根目录执行：

```bash
cmake -S solutions/vision-edge/tests -B build-ve-tests -DVB_SOURCE_DIR=/path/to/retail-vision
cmake --build build-ve-tests -j && ctest --test-dir build-ve-tests --output-on-failure
```

## 安装与运行

```bash
scp vision-edge_0.2.0_riscv64.deb recamera@192.168.42.1:/tmp/
ssh recamera@192.168.42.1 "sudo opkg install /tmp/vision-edge_0.2.0_riscv64.deb"
```

1. 把模型复制到 `/userdata/local/models/`（见[模型](#模型)）。
2. 写入 `/userdata/local/apps/vision-edge.config.json`。
3. RTSP 必须设置账号密码。在 `/etc/vision-edge.secrets`（属主 root，权限 0600）中写入 `VE_RTSP_USER=...` 和 `VE_RTSP_PASS=...`；或在 `/etc/vision-edge.conf` 中设置 `STREAM_MODE=ws` 或 `none`。
4. 在 Web 控制台的应用库中启动，或执行 `sudo /etc/init.d/K92vision-edge start`。摄像头同一时间只能由一个应用占用，启动 vision-edge 会停止其他摄像头应用。

车位占用检测的配置示例：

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

`model_sha256` 为必填，与模型文件不符时程序拒绝启动；未知的键会被拒绝。MQTT 服务器需要密码时，使用 `mqtt.password_file` 或 secrets 文件中的 `VE_MQTT_PASSWORD`。

| 服务 | 地址 |
|---|---|
| RTSP | `rtsp://<device_ip>:8554/live0` |
| 调试 WebSocket | `ws://<device_ip>:8001/`（H.264）、`/results`（JSON） |
| 快照与健康检查 | `http://127.0.0.1:8099/snapshot.jpg`、`/preview/<stream_id>.jpg`、`/healthz`；默认仅本机可访问，需远程访问时设置 `preview_bind_host` |

本版本的 `privacy_blur` 不能与实时视频流同时使用：要求打码时，只有 `STREAM_MODE=none` 才能启动，快照会打码。

## 模型

仓库和安装包都不包含模型。

| 模型 | 用途 | 下载 | SHA-256 | 来源与许可证 |
|---|---|---|---|---|
| YOLO11n, COCO 80 类 | 停车 | [yolo11n_detection_cv181x_int8.cvimodel](https://sensecraft-statics.seeed.cc/solution-app/recamera_ecosystem/packages/yolo11n_detection_cv181x_int8.cvimodel) | `bf8a6ffaec83c512c497384b922ba292f4005f2c7dc1424c905c683d01e3bb40` | [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO11, AGPL-3.0 |
| YOLOv8n, COCO 80 类 | 安防 | [yolo8n_cv181x_int8.cvimodel](https://sensecraft-statics.seeed.cc/solution-app/recamera_ecosystem/packages/yolo8n_cv181x_int8.cvimodel) | `c7d634f568fee4d7c2a6396fa4babeb2b1174980a9ef806cd3436f3793eaf8d0` | Ultralytics YOLOv8, AGPL-3.0 |
| YOLO11n 火焰烟雾（`0` 烟雾，`1` 火焰） | 火焰烟雾 | [fire_smoke_yolo11n_cv181x_int8.cvimodel](https://sensecraft-statics.seeed.cc/solution-app/fire_smoke_detection/models/fire_smoke_yolo11n_cv181x_int8.cvimodel) | `5432481c4a6e7fb802899312b5a33e335725d873d684e91f1a9f24df95634a2b` | 基于 Ultralytics YOLO11n，AGPL-3.0；训练数据 [D-Fire](https://huggingface.co/datasets/Stevebirth/fire-ulm-dfire), CC0-1.0 |

本仓库的 Apache-2.0 许可证只覆盖源码。在产品中使用这些模型前，请确认 AGPL-3.0 条款，或取得 Ultralytics 商业许可。

## 与已发布安装包的差异

本目录的应用代码、控制脚本、启动脚本和默认文件与发布 0.2.0 时使用的一致。从本仓库编译出的安装包，包名、版本、依赖、文件清单和脚本都相同。可执行文件不是逐字节相同，因为已发布版本链接的是另一版共用摄像头和推流组件：

- **结果时间戳。** 已发布版本用传感器采集时间标记结果和调试视频帧；从本仓库编译时，使用的是结果生成或该帧编码完成的时间，会略晚一些。
- **摄像头层。** 画面方向、对焦值和关键帧请求在本仓库由 `components/sophgo` 提供，已发布版本使用单独的附加组件。

从本仓库编译出的可执行文件没有在设备上测试过。需要正式发布的版本时，请使用已发布的安装包。

## 许可证

源码：Apache-2.0，见 [LICENSE](../../LICENSE)。
