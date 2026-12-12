# UniInfer App

面向普通用户的统一推理工作台，桌面与移动端共用同一套外壳与前端。应用在进程内启动 loopback API，前端只通过 HTTP 访问本地运行时。

## 功能

- 对话：文本、多图输入、流式输出、停止、思考过程、历史记录；支持 WAV 转写后发送、对话内生成图片和系统朗读。
- 语音转写：WAV 拖放/选择、Whisper 转写、复制与下载。
- 图像生成：提示词、尺寸、步数、引导强度、随机种子。
- 顶部一级导航集成在自绘标题栏中；左侧二级分类直接切换子页面。
- 模型：在线搜索 ModelScope / Hugging Face、页码跳转、分类/标签筛选、GGUF/ONNX/Safetensors 变体下载、预加载/卸载、删除、设备、导入；安装使用临时目录原子替换。
- 下载管理：任务队列、进度/速度/剩余时间、取消、失败重试、清除已结束；同一时间下载 1 个模型，其余排队。下载支持 Range 断点续传、SHA-256 校验和失败自动重试。
- 下载完成后自动 inspect 并生成默认 manifest；模型卡可调整放置策略、优先设备、CPU 回退与上下文长度。
- 设置：主题、对话默认值、连接信息、运行时参数与本地数据，全部使用 GUI 表单。
- 本地 API 默认固定为 `127.0.0.1:11435`；token 首次生成后写入 `uniinfer.toml`，后续启动复用，可在设置页复制。
- 模型运行配置保存后即时卸载旧会话，下一次请求按新放置/上下文加载，不需要重启。
- 最大驻留模型数、请求/加载/排队超时保存后即时更新；只有监听地址、token、请求体上限这类进程启动参数需要重启，且不在 GUI 暴露。

本地 TTS 端点与视频生成端点仍是 planned；对话页朗读使用系统语音，视频模型暂不可用。

## 平台能力

- 桌面：完整功能，包含外置推理后端下载、worker 进程隔离、原生文件与目录选择。
- 移动端：ONNX 与 Candle 进程内推理；隐藏「后端」页，后端下载与归档导入返回平台不支持；导入模型时在文件选择器里选中模型目录中的 `manifest.toml`，运行时使用应用沙盒里的数据目录。
- 模型目录：桌面优先仓库根 `models/`，找不到时使用应用数据目录；移动端始终使用应用数据目录。

## 启动

在仓库根目录运行：

```bash
cargo desktop
```

Windows 也可以双击仓库根目录的 `desktop.cmd`，或直接运行构建后的 exe。模型发现会依次检查当前目录、exe 所在目录及其父目录，因此从资源管理器启动也能找到仓库的 `models/`。

在线模型由用户搜索仓库后下载，不再内置固定模型清单；搜索按页请求，每页 10 条。运行时递归扫描 `models/` 下的 `manifest*.toml`，下载或导入后刷新目录即可生效，无需重启，也无需在配置里登记模型。配置文件只保存服务端口、鉴权与超时等选项：

```text
UNIINFER_CONFIG=path/uniinfer.toml
```

## 代码组织

```text
src/lib.rs           Tauri 入口与命令、按平台划分的命令集合
src/main.rs          桌面二进制入口
src/api_server.rs    进程内 API、平台数据目录、配置与模型发现
src/model_store.rs   模型搜索、下载计划、models-cat 下载、inspect 与配置注册
ui/index.html        单页外壳
ui/styles/           tokens / base / shell / components / views
ui/js/main.js        bootstrap、路由、模型选择、shell
ui/js/api.js         HTTP/SSE/FormData 客户端
ui/js/state.js       持久化状态与对话
ui/js/dom.js         无框架 DOM 工具
ui/js/format.js      模态/模型/错误格式化
ui/js/icons.js       内联 SVG 图标
ui/js/components/    通用 UI（Toast、Modal、在线模型搜索）
ui/js/views/         对话、转写、图像、模型、设置
```

前端无构建步骤，使用原生 ES modules。新增视图只需在 `views/` 下实现 `mount(root, ctx)` 并注册到 `main.js`。

## 移动端构建

```bash
cargo install tauri-cli --version "^2"
cd apps/app
cargo tauri android init
cargo tauri android build --no-default-features --features ep-android
```

iOS 在 macOS 上使用 `cargo tauri ios init` 与 `cargo tauri ios build --no-default-features --features ep-ios`。引擎集合、图标生成与 ONNX Runtime 动态库放置见 [docs/PLATFORMS.md](../../docs/PLATFORMS.md)。
