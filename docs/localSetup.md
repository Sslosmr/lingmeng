# 本地部署

[返回灵梦首页](../readme.md) · [《深井焰痕》走读](deepWell.md) · [系统架构](architecture.md)

本文以 Windows 上的 PowerShell 7 为例。先运行不需要外部模型的基础画布，再按需接入 Agent、向量检索或媒体队列。

| 想体验的功能 | 需要的服务 |
| --- | --- |
| 数据库项目、画布编辑、BM25 检索 | PostgreSQL + pgvector、FastAPI。使用界面还需 Bun 插件宿主与 Vite |
| 对话、工具调用、分镜协作 | 另配支持工具调用与流式输出的对话模型 |
| 向量召回、混合检索与可选重排 | 另配 `embeddingApiKey`，在导入资料前启用 |
| 视频抽帧、媒体探测与剪辑 | FFmpeg、FFprobe。用模型理解画面时还要启用视觉输入 |
| 异步生成图片、音频或视频 | RabbitMQ、发布器、Worker 和可用的媒体供应商凭据 |

## 1. 准备环境

- 后端使用 **Python 3.11** 和 **uv**。依赖版本见 [pyproject.toml](../pyproject.toml) 与 [uv.lock](../uv.lock)。
- 数据库使用本机 PostgreSQL，服务端须安装 pgvector。本文采用 PostgreSQL 16 与 pgvector 0.8.7。即使只用 BM25，迁移也会创建 `vector(1024)` 列。
- 界面使用配套的 [灵梦改造版前端 lingmengWeb](https://github.com/Sslosmr/lingmengWeb)，其根目录包含 `apps/web`、`apps/server` 与 `packages/nodes`。本机使用 Node.js 24 和 Bun 1.3.14。可检查 `apps/web/vite.config.ts` 是否将 `/api/v2` 转给 8000 端口。仅使用上游原版前端会缺少数据库项目入口。
- 以下所有后端命令在本仓库根目录执行，前端命令在配套前端根目录执行。两个仓库无需放在固定盘符下。

### 创建独立数据库

已有业务库可以跳过建库。首次安装，用数据库管理员连接本机 PostgreSQL。假设管理员为 `postgres` 且本机有 `psql`。

```powershell
psql -h 127.0.0.1 -p 5432 -U postgres -d postgres
```

在 psql 中逐行执行。执行 `\password` 时按提示输入本机应用密码。若应用账号已存在，使用现有账号与凭据即可。

```sql
CREATE ROLE toonflow LOGIN;
\password toonflow
CREATE DATABASE toonflow OWNER toonflow;
\connect toonflow
CREATE EXTENSION IF NOT EXISTS vector;
SELECT extversion FROM pg_extension WHERE extname = 'vector';
\quit
```

最后一条查询应返回扩展版本。若找不到 `vector.control`，先为正在使用的 PostgreSQL 实例安装匹配的 [pgvector 服务端扩展](https://github.com/pgvector/pgvector#windows)，再回到业务库启用扩展。Python 的 `pgvector` 包只提供客户端类型。

### 安装后端依赖

```powershell
uv sync --locked --python 3.11 --link-mode copy
if (-not (Test-Path -LiteralPath .env)) {
  Copy-Item -LiteralPath configExample.env -Destination .env
}
```

编辑根目录的 `.env`，参考 [配置模板](../configExample.env)。最少需要设置 `databaseUrl`。将示例中的密码改为实际值，密码里的 URL 保留字符需编码。

```dotenv
databaseUrl=postgresql+psycopg://toonflow:YOUR_LOCAL_PASSWORD@127.0.0.1:5432/toonflow
frontendOrigin=http://127.0.0.1:5173
apiHost=127.0.0.1
apiPort=8000
```

默认使用后端仓库下的 `data/`。若需更改，请取消 `dataDirectory` 的注释并填写本机可写的绝对路径。API、发布器和 Worker 应使用相同的配置与数据目录。密钥仅填入本机 `.env`。

## 2. 初始化并运行 FastAPI

在**终端一**执行。对已有数据库升级前，先停止正在写入该库的进程并备份数据库和数据目录。

```powershell
uv run --no-sync --env-file .env alembic upgrade head
uv run --no-sync --env-file .env alembic current
uv run --no-sync --env-file .env python main.py
```

`alembic current` 应显示 `(head)`。API 启动时核对迁移版本，LangGraph 初始化自己的检查点表。继续使用 `main.py` 的单进程入口，该入口会处理 Windows 异步事件循环配置。

在另一个 PowerShell 窗口确认服务状态。

```powershell
(Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/v2/health').data
```

应看到 `status` 为 `alive`，`service` 为 `toonflowApi`。这一步只确认 API 存活。接下来可通过页面创建项目，或跟随[纯 API 检索示例](deepWell.md#用接口读回一条证据)验证实际读写。

## 3. 启动配套前端

在**终端二**进入前端仓库根目录。第一次运行时先安装依赖并构建本地插件，后续修改节点、工具或扩展后重建对应插件。

```powershell
bun install --frozen-lockfile
bun run dev:plugins
bun apps/server/src/index.ts
```

Bun 服务使用 3000 端口，提供节点插件及保留的宿主接口。上述命令默认使用前端仓库下的 `data/`。若单独指定过 `TOONFLOW_DATA_DIR`，要核对实际加载的节点插件与构建版本一致。

在**终端三**从前端仓库根目录启动 Vite。

```powershell
Set-Location apps/web
bun run dev
```

打开 [http://127.0.0.1:5173](http://127.0.0.1:5173)，在新版首页点击「添加项目」。创建项目后，在「画布1」放入文本节点，写入一句台词。刷新后重新打开项目，确认内容仍在。页面部分位置沿用 ToonFlow 标识。

| 入口 | 用途 |
| --- | --- |
| `127.0.0.1:5173` | Vite 工作区。浏览器从这里进入 |
| `127.0.0.1:8000/api/v2` | FastAPI 项目、画布、Agent 与知识接口 |
| `127.0.0.1:3000` | Bun 插件宿主及旧版接口 |

也可请求 [Vite 代理的健康接口](http://127.0.0.1:5173/api/v2/health)，对比 8000 端口的返回值。默认配置下请保持地址中的 `127.0.0.1`，它与 `localhost` 的浏览器来源不同。

## 4. 按需开启模型能力

编辑后端 `.env`，然后重启用到这些配置的进程。可用模型及接口以服务商实际开通情况为准。提交真实素材前，请确认哪些文本、图片、抽帧或音频会发送给所选服务。

| 配置 | 如何使用 |
| --- | --- |
| `agentApiKey`、`agentBaseUrl`、`agentModel` | 配置兼容 ChatOpenAI 的服务。项目模板给出了 DeepSeek 示例。检查模型是否支持工具调用、流式输出和所需的结构化输出 |
| `agentSupportsImages` | 默认关闭。核实模型支持视觉输入后再开启。图片分析与视频抽帧理解都依赖视觉能力 |
| `embeddingApiKey` | 用于硅基流动向量检索与可选重排。向量使用 Qwen3-Embedding-8B 的 1024 维输出。已有纯关键词索引的资料需要重新索引 |
| `mediaProbePath`、`agentFfmpegPath` | 默认在 PATH 查找 `ffprobe` 和 `ffmpeg`，也可分别指定它们的绝对路径 |
| `mediaApiKey`、`mediaProxyUrl` | 图片、音频与视频生成使用媒体供应商配置。仅在确有本机代理时设置代理地址 |

不填写模型密钥也能在「项目资料」上传 Markdown。每次只有一份资料进入处理流程。前一份显示「已发布」后，再上传下一份。若列表中已有「待处理」的资料，点击「开始处理」。如果看到「待确认解析范围」，先检查解析预览与警告，再决定是否确认。

## 5. 异步媒体生成

只做画布编辑、检索或文本对话可跳过本节。先启动本机 RabbitMQ，在管理界面创建名为 `toonflow` 的虚拟主机，并为应用账号授予该虚拟主机的配置、写入和读取权限。同步配置供应商密钥。

```dotenv
brokerUrl=amqp://toonflow:YOUR_URL_ENCODED_LOCAL_PASSWORD@127.0.0.1:5672/toonflow
workerConcurrency=2
```

配置校验要求本机 5672 端口和 `/toonflow` 路径。Worker 需要至少一个可用的供应商凭据。配置好后重启 API，并在后端根目录开两个终端，各运行一个进程。

**终端四**运行发布器。

```powershell
uv run --no-sync --env-file .env python taskPublisher.py
```

**终端五**运行 Worker。

```powershell
uv run --no-sync --env-file .env python worker.py
```

在普通对话中让 Agent 准备生成任务，核对预览输入后再批准。真实调用可能产生费用。遇到长时间等待时，先检查任务阶段、发布器与 Worker 日志，再决定是否重试。

## 常见问题

| 现象 | 先检查什么 |
| --- | --- |
| 迁移成功但应用连不上数据库 | 核对两条命令使用的工作目录、`.env`、应用账号和数据库名。应用连接到独立业务库 |
| 新版项目接口报 403 | 核对 `frontendOrigin`、Vite 代理和工作区请求头。参见 [localAccess.py](../lingmeng/localAccess.py) |
| 没有节点或音频波形空白 | 核对 3000 端口及实际插件目录。检查 `/api/nodes/get` 的启用状态，确认加载的是本次构建的插件 |
| 资料已上传，搜索却找不到 | 在项目资料列表核对「已发布」版本和检索通道。处理期间可能仍在使用上一个版本 |
| 生成任务未推进 | 确认 RabbitMQ、发布器和 Worker 都在运行，检查三者的配置及当前任务的审核状态 |

关闭时等待进行中的写入完成，再在相应终端按 `Ctrl+C`。保留 PostgreSQL 数据、后端数据目录和宿主配置。重新启动后，在原会话中处理暂停任务。
