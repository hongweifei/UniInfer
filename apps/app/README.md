# UniInfer Playground

网关的桌面外壳，包含 Playground 对话页与模型、后端、网关、设置四个管理页。桌面与移动端共用同一套前端，页面只访问进程内的 loopback API。

## 功能

- **对话**：模型下拉（本地与上游同列）、温度、流式增量渲染、思考过程折叠、停止与清空。
- **模型**：在线搜索 ModelScope 与 Hugging Face、GGUF/ONNX/Safetensors 变体下载、导入目录或清单、预加载、卸载、删除、设备列表与每模型运行配置。
- **后端**：内置引擎与可下载的官方 Sidecar 变体，支持排队、进度、取消、重试与校验。
- **网关**：路由表编辑，精确名称、最长前缀与 `*` 兜底，上游地址与密钥来源，保存后写入配置文件并即时生效。
- **设置**：主题、对话默认值、整机资源预设、API 地址与 token 复制。
- 移动端隐藏窗口控制、拖拽区与后端页，其余管理能力一致。

## 数据目录

外壳把平台数据目录传给 API 层：

```text
<data>/uniinfer.toml
<data>/models/<模型目录>/manifest.toml
<data>/backends/
```

桌面端在仓库根存在 `models/` 时优先使用仓库目录，方便开发；移动端始终使用应用沙盒目录。

## 启动

在仓库根目录运行：

```bash
cargo desktop
```

Windows 也可以双击仓库根目录的 `desktop.cmd`。

## 代码组织

```text
src/lib.rs           Tauri 入口与命令、按平台划分的命令集合
src/main.rs          桌面二进制入口
src/api_server.rs    进程内 API、平台数据目录、配置与模型发现
ui/index.html        单页外壳
ui/js/api.js         HTTP 与 SSE 客户端
ui/js/dom.js         无框架 DOM 工具
ui/js/main.js        外壳、导航与视图缓存
ui/js/views/         playground / models / backends / gateway / settings
ui/js/components/    通用控件、模型目录与后端目录
ui/styles/           tokens / base / shell / components / views / playground
```

前端无构建步骤，使用原生 ES modules。

## 移动端构建

```bash
cargo install tauri-cli --version "^2"
cd apps/app
cargo tauri android init
cargo tauri android build --no-default-features --features ep-android
```

iOS 在 macOS 上使用 `cargo tauri ios init` 与 `cargo tauri ios build --no-default-features --features ep-ios`。引擎集合、图标生成与 ONNX Runtime 动态库放置见 [docs/PLATFORMS.md](../../docs/PLATFORMS.md)。
