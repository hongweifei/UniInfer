# 平台与引擎矩阵

UniInfer 在 Windows、macOS、Linux、Android 与 iOS 上使用同一套核心 crate。平台差异集中在引擎注册、设备探测与进程能力三处，由 `uniinfer_core::Platform` 与 `uniinfer_core::TargetOs` 统一描述。

## 平台分层

```mermaid
flowchart TB
    APP["apps/app<br/>Tauri 2 桌面与移动外壳"]
    API["uniinfer-api<br/>loopback HTTP"]
    SVC["uniinfer-service<br/>ModelSlot / 租约"]
    SET{"uniinfer-engine-set"}
    CORE["ONNX · Candle"]
    DESK["llama.cpp · whisper.cpp<br/>worker · sidecar 三件套"]
    APP --> API --> SVC --> SET
    SET -->|"所有平台"| CORE
    SET -->|"sidecar feature"| DESK
```

`Platform::HOST` 由编译目标推导：

| 目标系统 | 平台类 | 进程隔离 | 系统显卡枚举 | 统一内存 |
| :--- | :--- | :--- | :--- | :--- |
| Windows | Desktop | 支持 | 支持 | 否 |
| macOS | Desktop | 支持 | 支持 | 按设备标记 |
| Linux | Desktop | 支持 | 支持 | 按设备标记 |
| Android | Mobile | 禁止 | 跳过 | 是 |
| iOS | Mobile | 禁止 | 跳过 | 是 |

## 引擎覆盖

| 运行时 | 实现标识 | 格式 | 桌面 | 移动端 |
| :--- | :--- | :--- | :--- | :--- |
| `onnx` | `onnx.graph` | ONNX | 是 | 是 |
| `onnx` | `onnx.pipeline` | ONNX | 是 | 是 |
| `onnx` | `onnx.diffusion` | ONNX | 是 | 是 |
| `onnx` | `onnx.layered` | ONNX | 是 | 是 |
| `candle` | `candle.text` | GGUF、Safetensors | 是 | 是 |
| `candle` | `candle.vision` | Safetensors | 是 | 是 |
| `llama` | `llama.text` | GGUF | 可选 | 否 |
| `llama` | `llama.mtmd` | GGUF | 可选 | 否 |
| `whisper` | `whisper.ggml` | GGML | 可选 | 否 |
| `process` | 后端清单声明 | 多格式 | 可选 | 否 |
| `llama-server` | `llama.text` | GGUF | Sidecar | 否 |
| `stable-diffusion-server` | `sd.txt2img` | GGUF、Safetensors | Sidecar | 否 |
| `whisper-server` | `whisper.ggml` | GGML | Sidecar | 否 |

`Runtime::runs_on(platform)` 给出同一份判定，供配置校验与接口展示使用。

## 加速后端

ONNX 执行提供者由 feature 选择。移动端使用组合 feature：

| 组合 | 展开 | 目标 |
| :--- | :--- | :--- |
| `ep-android` | `ep-nnapi`、`ep-xnnpack` | Android NPU 与 CPU |
| `ep-ios` | `ep-coreml`、`ep-xnnpack` | iOS Neural Engine 与 CPU |

桌面在 `apps/app` 的目标依赖中声明基线加速：Windows 使用 `ep-directml`，macOS 使用 `ep-coreml` 与 `candle-metal`，Linux 使用 CPU。其余提供者按需追加。Candle 使用 `candle-cuda` 与 `candle-metal`；llama.cpp 使用 `llama-cuda`、`llama-rocm`、`llama-vulkan`、`llama-metal`。

## feature 契约

`sidecar` 是贯穿依赖链的传输层开关：

```text
uniinfer-engine-set  default = ["sidecar"]   worker 进程与三个服务适配器
uniinfer-service     default = ["sidecar"]   透传
uniinfer-router      default = ["sidecar"]   透传
uniinfer-api         default = ["sidecar"]   透传
uniinfer-cli         default = ["sidecar"]   透传
uniinfer-worker      default = ["sidecar"]   透传
uniinfer-app         default = ["sidecar"]   透传
```

移动端构建传入 `--no-default-features`，依赖链上全部 `uniinfer-service`、`uniinfer-router`、`uniinfer-engine-set` 声明均为 `default-features = false`，因此只保留 ONNX 与 Candle 两个进程内引擎。

关闭 `sidecar` 时：

- `register_sidecars` 为空操作，并对外置后端包记录一条警告。
- `isolate_models` 不再注册 worker 引擎。
- ONNX Runtime 只按动态库加载，不再查找已安装的后端包。
- 外壳隐藏「后端」页，后端下载、目录拉取与归档导入命令返回平台不支持。

## 外壳接口

`api_info` 命令返回 `platform`（`desktop` 或 `mobile`）与 `sidecars` 两个字段。前端据此过滤导航与导入方式：

- 移动端隐藏一级导航「后端」，并跳过持久化视图回到该页的状态。
- 移动端隐藏设置页与错误页的「重启应用」按钮，因为移动应用没有进程重启语义。
- 桌面选择模型目录；移动端选择模型目录里的 `manifest.toml`，由外壳取其父目录作为模型路径。
- 桌面窗口控制、主题与后端归档选择命令只在桌面注册。

## 移动端构建

```bash
cargo install tauri-cli --version "^2"
cd apps/app
cargo tauri android init
cargo tauri ios init
```

仓库内的 `icons/icon.png` 由 32 像素源图导出，够用于构建校验。发布前用 `cargo tauri icon path/to/icon.png` 从 1024 像素正方形源图重新生成各平台图标集。

Android：

```bash
cargo tauri android build --no-default-features --features ep-android
```

iOS：

```bash
cargo tauri ios build --no-default-features --features ep-ios
```

ONNX Runtime 在移动端以动态库加载（`onnx-dynamic`）。Android 把 `libonnxruntime.so` 放入 `gen/android/app/src/main/jniLibs/<abi>/`，iOS 把 `onnxruntime.xcframework` 加入 `bundle.iOS.frameworks`。缺少运行库时 ONNX 引擎跳过注册，Candle 仍然可用。

数据目录由外壳传入 `app_data_dir()`，移动端不放宽沙盒权限：

```text
<data>/uniinfer.toml
<data>/models/<模型目录>/manifest.toml
<data>/backends/
```

桌面端在仓库根存在 `models/` 时优先使用仓库目录，方便开发。

## 验证

CI 的 `mobile` 任务在 Ubuntu 与 macOS 上交叉检查：

```bash
cargo check --target aarch64-linux-android -p uniinfer-engine-set --no-default-features
cargo check --target aarch64-linux-android -p uniinfer-api --no-default-features
```

本地 Android 检查需要 NDK 的 C 工具链，`ring` 等原生产物由它编译：

```bash
export CC_aarch64_linux_android="$NDK/toolchains/llvm/prebuilt/<host>/bin/aarch64-linux-android21-clang"
export AR_aarch64_linux_android="$NDK/toolchains/llvm/prebuilt/<host>/bin/llvm-ar"
```
