<div align="center">
  <img src="./docs/images/logo.png" alt="VideoCaptioner Logo" width="100">
  <h1>VideoCaptioner（CLI fork）</h1>
  <p>基于大语言模型的视频字幕处理 CLI — 语音识别、字幕优化、翻译、视频合成一站式处理</p>

  [上游项目](https://github.com/WEIFENG2333/VideoCaptioner) · [CLI 使用](#cli-命令行) · [Claude Code Skill](#claude-code-skill)
</div>

> 本 fork 移除了 GUI 桌面版和视频下载功能，只保留 CLI 流水线（转录 → 优化 → 翻译 → 合成）。
> GUI、下载等需求请使用上游项目。

## 安装

```bash
pip install videocaptioner          # 或从本 fork 安装
```

免费功能（必剪语音识别、必应/谷歌翻译）**无需任何配置，安装即用**。

## CLI 命令行

```bash
# 语音转录（免费，无需 API Key）
videocaptioner transcribe video.mp4 --asr bijian

# 直接转录为 Markdown 正文（规则分段与标点）
videocaptioner transcribe video.mp4 --format md -o article.md

# 字幕翻译（免费必应翻译）
videocaptioner subtitle input.srt --translator bing --target-language en

# 全流程：转录 → 优化 → 翻译 → 合成
videocaptioner process video.mp4 --target-language ja

# 字幕烧录到视频
videocaptioner synthesize video.mp4 -s subtitle.srt
```

需要 LLM 功能（字幕优化、大模型翻译）时，配置 API Key：

```bash
videocaptioner config set llm.api_key <your-key>
videocaptioner config set llm.api_base https://api.openai.com/v1
videocaptioner config set llm.model gpt-4o-mini
```

配置优先级：`命令行参数 > 环境变量 (VIDEOCAPTIONER_*) > 配置文件 > 默认值`。运行 `videocaptioner config show` 查看当前配置。

<details>
<summary>所有 CLI 命令一览</summary>

| 命令 | 说明 |
|------|------|
| `transcribe` | 语音转字幕。引擎：`faster-whisper`、`whisper-api`、`bijian`（免费）、`jianying`（免费）、`whisper-cpp` |
| `subtitle` | 字幕优化/翻译。翻译服务：`llm`、`bing`（免费）、`google`（免费） |
| `dub` | 根据字幕生成配音音轨或配音视频 |
| `synthesize` | 字幕烧录到视频（软字幕/硬字幕） |
| `process` | 全流程处理 |
| `config` | 配置管理（`show`、`set`、`get`、`path`、`init`） |

运行 `videocaptioner <命令> --help` 查看完整参数。完整 CLI 文档见 [docs/cli.md](docs/cli.md)。

</details>

## LLM API 配置

LLM 仅用于字幕优化和大模型翻译，免费功能（必剪识别、必应翻译）无需配置。

支持所有 OpenAI 兼容接口的服务商（DeepSeek、SiliconCloud、本地 vLLM/ollama 等），
在 CLI 中填入 API Base URL 和 API Key 即可。[上游配置教程](https://weifeng2333.github.io/VideoCaptioner/config/llm)

## 工作原理

```
音视频输入 → 语音识别 → 字幕断句 → LLM 优化 → 翻译 → 视频合成
```

- 词级时间戳 + VAD 语音活动检测，识别准确率高
- LLM 语义理解断句，字幕阅读体验自然流畅
- 上下文感知翻译，支持反思优化机制
- 批量并发处理，效率高

## 开发

```bash
git clone https://github.com/Weydon-Ding/VideoCaptioner.git
cd VideoCaptioner
uv sync && uv run videocaptioner --help
uv run pytest tests/test_cli/ -q
```

## 许可证

[GPL-3.0](LICENSE)
