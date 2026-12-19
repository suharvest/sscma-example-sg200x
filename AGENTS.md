# AGENTS.md

This file provides guidance to coding agents working in this repository. `CLAUDE.md` delegates here so there is a single source of truth.

For gallery app development, `app_framework` patterns, manifest/init packaging rules, and SG2002 hardware guardrails, read `.claude/skills/recamera-app/SKILL.md`.

## Project Overview

SSCMA Example for SG200X is a compilation framework for developing applications on the **reCamera** platform — an embedded camera device using the RISC-V SG2002 SoC. Applications are cross-compiled on x86_64 hosts and deployed as `.deb` packages to the device.

## Build Commands

Expected workspace layout under `${RECAMERA_ROOT}` (e.g., parent directory of this checkout):
- **Toolchain**: `${RECAMERA_ROOT}/host-tools/gcc/riscv64-linux-musl-x86_64/bin/`
- **SDK**: `${RECAMERA_ROOT}/sg2002_recamera_emmc`
- **Project**: `${RECAMERA_ROOT}/sscma-example-sg200x`

### Docker Build (Recommended)

Use the `sophgo/tpuc_dev:v3.1` Docker image with `${RECAMERA_ROOT}` mounted:

```bash
export RECAMERA_ROOT=/path/to/recamera
docker run --rm \
  -v "${RECAMERA_ROOT}:/recamera" \
  sophgo/tpuc_dev:v3.1 \
  bash -c "
    export PATH=/recamera/host-tools/gcc/riscv64-linux-musl-x86_64/bin:\$PATH
    export SG200X_SDK_PATH=/recamera/sg2002_recamera_emmc
    cd /recamera/sscma-example-sg200x/solutions/<solution_name>
    rm -rf build && mkdir build && cd build
    cmake .. && make -j\$(nproc)
  "
```

### Native Build (if toolchain installed on host)

```bash
export SG200X_SDK_PATH="${RECAMERA_ROOT}/sg2002_recamera_emmc"
export PATH="${RECAMERA_ROOT}/host-tools/gcc/riscv64-linux-musl-x86_64/bin:$PATH"
```

### Build a Solution

```bash
cd solutions/<solution_name>
mkdir -p build && cd build
cmake .. && make -j$(nproc)
```

### Package for Deployment

```bash
cd build && cpack
# Creates: <name>-<version>-Linux-riscv64.deb
```

### Deploy to Device

```bash
scp build/<package>.deb recamera@192.168.42.1:/tmp/
ssh recamera@192.168.42.1 "sudo opkg install /tmp/<package>.deb"
# Factory / first-login default password: recamera (shared by Web UI, SSH, and sudo).
# First Web UI login (/etc/.first_login) forces changing to 8-32 chars with letters,
# numbers, and symbols (lab/dev test units often use recamera.1).
```

## Checks & Host Tests

Run before committing solution, manifest, or `app_framework` changes (enforced in `.github/workflows/ci.yml`):

```bash
bash scripts/check-manifest-versions.sh
python3 scripts/check-solution-conformance.py
python3 -m unittest discover -s tests -p 'test_*.py' -v

# Standalone SDK-free host tests for app_framework
cmake -S components/app_framework/tests -B build-af-tests
cmake --build build-af-tests -j && ctest --test-dir build-af-tests --output-on-failure
```

## Architecture

### Build System
- **cmake/toolchain-riscv64-linux-musl-x86_64.cmake**: Cross-compilation toolchain for RISC-V (`c906fdv` CPU, `rv64gcv0p7_zfh_xthead` arch)
- **cmake/project.cmake**: Includes components based on `REQUIREDS` / `PRIVATE_REQUIREDS` in a solution's `main/CMakeLists.txt`
- **cmake/macro.cmake**: Defines `component_register()` for registering components
- **cmake/package.cmake**: CPack `.deb` configuration (automatically stamps `PROJECT_VERSION` into packaged `<id>.json` manifests)

### Solution Structure
Each solution in `solutions/` follows this pattern:
```text
solutions/<name>/
├── CMakeLists.txt       # project(<name> VERSION x.y.z ...), toolchain, project.cmake
├── main/
│   ├── CMakeLists.txt   # component_register(COMPONENT_NAME main SRCS ... REQUIREDS ...)
│   └── main.cpp
├── control/             # Optional: preinst, postinst, prerm, postrm (must be chmod +x)
└── rootfs/              # Optional: Files installed to device rootfs (K92<id>, <id>.json)
```

### Components
Reusable libraries under `components/` (declared via `REQUIREDS` / `PRIVATE_REQUIREDS`):

- **app_framework**: C++17 application lifecycle, camera hub, streaming, pipeline, and trigger framework for gallery apps (preferred base for new apps)
- **apriltag**: AprilTag / ArUco fiducial marker detection
- **debug_stream**: Lazy H.264-over-WebSocket debug video and JSON inference result fan-out
- **geometry**: Normalized bounding-box coordinate conversions (`norm_box`) between inference and video stream frames
- **ha_mqtt**: Home Assistant MQTT Discovery and legacy MQTT publisher
- **json**: Header-only `nlohmann/json` (MIT)
- **libdatachannel**: Static WebRTC data channel and WebSocket client (MPL-2.0, prebuilt via `fetch_and_build.sh`)
- **libwebsockets**: Private pinned MIT HTTP/WebSocket backend (replaces GPL-2.0 `mongoose`)
- **onvif_meta**: ONVIF analytics metadata data model and JSON/XML serializers
- **onvif_service**: Device-level ONVIF WS-Discovery and Device/Media SOAP services over `libwebsockets`
- **privacy_blur**: Hardware-accelerated privacy masking on encoded video streams with Kalman tracking
- **quirc**: QR code decoding library
- **rtsp_server**: Configurable H.264/H.265 RTSP publisher wrapping `cvi_rtsp` with optional authentication
- **sophgo**: SG200X platform HAL (VI/VPSS/VENC/ISP/audio integration)
- **sscma-micro**: SSCMA ML framework porting with CVINN engine support

### Key Solutions
- **supervisor**: HTTP service, app gallery manager, and Web UI for device management (`S93sscma-supervisor`)
- **sscma-node**: Node-RED backend service using MQTT protocol (see `docs/sscma-node-protocol.md`)
- **sscma-model**: Example for model inference with SSCMA-Micro
- **Gallery apps** (e.g., `yolo-detector`, `fall-detection`, `retail-vision`, `face-analysis`, `rehab-posture-analysis`, `trigger-inspection-demo`): Native `K92<id>` apps managed by `supervisor`

## Code Style

- C++17 standard
- Formatting rules: see `.clang-format` (single source of truth)

## Platform Details

- Target: RISC-V 64-bit (`riscv64-unknown-linux-musl`), CPU `c906fdv`
- SDK provides: `cviruntime` (TPU), `cvi_rtsp`, `mosquitto`, OpenSSL, `libhv`
- Device IP (USB-RNDIS): `192.168.42.1` (connect directly with `ProxyCommand=none`)

## API Notes

### Tensor Quantization (`ma_quant_param_t`)
`tensor.quant_param` uses scalar fields (not arrays):
```c
typedef struct {
    float scale;
    int32_t zero_point;
} ma_quant_param_t;
```
Access directly as `tensor.quant_param.scale` and `tensor.quant_param.zero_point`.
