# 本地部署指南

[返回灵梦首页](../readme.md) · [《深井焰痕》案例走读](deepWell.md) · [系统架构](architecture.md)

本文以 Windows 环境下的 PowerShell 7 为例，采用**渐进式启动路线**：你可以先在不填写任何外部大模型密钥的情况下跑通数据库画布与本地 BM25 知识检索，随后再按需开启 Agent 对话、向量混合检索、视频抽帧或 RabbitMQ 异步媒体生成队列。

| 你想体验的能力模块 | 需要启动与配置的服务 |
| --- | --- |
| **数据库项目、画布编辑与本地 BM25 检索** | PostgreSQL（含 `pgvector` 扩展）+ FastAPI；如需打开 Web 界面，另需启动配套前端的 Bun 插件宿主与 Vite |
| **Agent 对话、画布工具调用与分镜团队** | 在 `.env` 中配置支持工具调用（Tool Calling）与流式输出的对话模型接口 |
| **稠密向量召回、混合检索与可选重排** | 在导入资料前配置 `embeddingApiKey`（默认对接硅基流动 `Qwen3-Embedding-8B`） |
| **视频按需抽帧、媒体元数据探测与剪辑** | 本机安装 `ffmpeg` 与 `ffprobe`；让 Agent 审看图片或视频帧还需开启视觉开关 `agentSupportsImages` |
| **异步生成图片、语音、音乐或视频** | RabbitMQ、Outbox 发布器（`taskPublisher.py`）、独立 Worker（`worker.py`）及对应媒体供应商密钥 |

---

## 1. 准备基础环境

- **Python 运行时**：后端锁定使用 **Python 3.11** 与包管理工具 **`uv`**，精确依赖版本见 [pyproject.toml](../pyproject.toml) 与 [uv.lock](../uv.lock)。
- **数据库**：本机安装 PostgreSQL，并为其安装匹配的 **`pgvector` 服务端扩展**（开发验证环境为 PostgreSQL 16 + `pgvector 0.8.7`）。注意：即使只体验纯关键词的 BM25 检索，Alembic 迁移也会创建 `vector(1024)` 字段，因此数据库服务端必须具备 `vector` 扩展。
- **配套前端**：请克隆灵梦改造版前端仓库 **[lingmengWeb](https://github.com/Sslosmr/lingmengWeb)**（包含 `apps/web`、`apps/server` 与 `packages/nodes`；开发验证环境为 Node.js 24 与 `Bun 1.3.14`）。其 `apps/web/vite.config.ts` 已预设将 `/api/v2` 请求代理至本机 `8000` 端口；若直接使用上游原版前端，将缺少数据库工作区与知识库入口。
- **目录约定**：下文所有后端命令均在本仓库根目录执行，前端命令在 `lingmengWeb` 根目录执行，前后端两个仓库无需放在特定盘符。

### 创建独立业务数据库

若已有现成的业务数据库并已启用 `vector` 扩展，可跳过本小节。首次部署时，请先用管理员账号（以下以 `postgres` 为例）通过 `psql` 连接本机 PostgreSQL：

```powershell
psql -h 127.0.0.1 -p 5432 -U postgres -d postgres
```

在 `psql` 交互终端中依次执行以下语句创建普通应用角色 `toonflow`、独立数据库并启用 `vector` 扩展（执行 `\password` 时按提示设置本机密码）：

```sql
CREATE ROLE toonflow LOGIN;
\password toonflow
CREATE DATABASE toonflow OWNER toonflow;
\connect toonflow
CREATE EXTENSION IF NOT EXISTS vector;
SELECT extversion FROM pg_extension WHERE extname = 'vector';
\quit
```

最后一条查询应当输出已安装的 `pgvector` 版本号。若报错提示找不到 `vector.control`，说明当前 PostgreSQL 实例尚未安装服务端扩展——请先参照 [pgvector 官方 Windows 安装说明](https://github.com/pgvector/pgvector#windows) 将扩展安装进 PostgreSQL 目录（Python 虚拟环境里的 `pgvector` 包仅提供客户端类型映射，不能替代数据库服务端扩展）。

### 安装后端依赖并配置 `.env`

```powershell
uv sync --locked --python 3.11 --link-mode copy
if (-not (Test-Path -LiteralPath .env)) {
  Copy-Item -LiteralPath configExample.env -Destination .env
}
```

参照 [configExample.env](../configExample.env) 编辑根目录下的 `.env`。最小可运行配置只需填妥 `databaseUrl`（请将示例密码替换为你的实际密码；若密码含 `@`、`:`、`/` 等 URL 保留字符需先做百分号编码）：

```dotenv
databaseUrl=postgresql+psycopg://toonflow:YOUR_LOCAL_PASSWORD@127.0.0.1:5432/toonflow
frontendOrigin=http://127.0.0.1:5173
apiHost=127.0.0.1
apiPort=8000
```

项目运行产生的文件（受控媒体、知识库原件、项目长期记忆 `memory.md` 等）默认保存在本仓库的 `data/` 目录下；如需自定义位置，可取消 `dataDirectory` 注释并填写本机绝对路径。后续若启动发布器与 Worker，须确保它们与 API 读取同一份 `.env` 和数据目录。所有密钥仅保存在本机 `.env` 中，切勿提交到版本库。

---

## 2. 执行数据库迁移并启动 FastAPI

打开 **终端一**（后端根目录）执行显式迁移并启动 API 服务（若对已有数据的旧库升级，请先停止所有写库进程并备份数据库与 `data/` 目录）：

```powershell
uv run --no-sync --env-file .env alembic upgrade head
uv run --no-sync --env-file .env alembic current
uv run --no-sync --env-file .env python main.py
```

- `alembic current` 输出末尾带有 `(head)` 即表示表结构已对齐最新版本。FastAPI 启动时只校验迁移版本是否匹配，不会隐式改表；LangGraph 的 PostgreSQL 检查点表会在应用生命周期启动时自动完成初始化。
- 请始终通过 `main.py` 单进程入口启动，它已针对 Windows 平台配置好兼容的异步事件循环。

另开一个临时 PowerShell 窗口检查进程存活状态：

```powershell
(Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/v2/health').data
```

看到返回 `status: alive`、`service: toonflowApi` 即表示后端已就绪。此时即便还没启动前端，你也可以直接运行[《深井焰痕》纯接口检索脚本](deepWell.md#用接口读回一条证据)验证建项目、资料入库与原文回读。

---

## 3. 启动配套前端工作区

打开 **终端二** 进入前端仓库 `lingmengWeb` 根目录。首次运行先安装依赖并编译节点插件 UMD，随后启动 Bun 插件宿主（后续若修改过 `packages/nodes` 等插件源码，需重新执行 `bun run dev:plugins`）：

```powershell
bun install --frozen-lockfile
bun run dev:plugins
bun apps/server/src/index.ts
```

Bun 服务监听 `3000` 端口，负责向前端提供八类节点的 UMD 脚本及保留的旧文件接口（默认使用前端仓库下的 `data/`；若你额外设置过 `TOONFLOW_DATA_DIR`，请确认其加载的插件产物与最新构建一致）。

打开 **终端三**（前端仓库根目录），启动 Vite 开发服务器：

```powershell
Set-Location apps/web
bun run dev
```

浏览器访问 **[http://127.0.0.1:5173](http://127.0.0.1:5173)**，在首页点击「添加项目」新建一个数据库项目，拖入一个文本节点写下一句台词，刷新浏览器后重进项目——若正文完好保留，说明前后端数据库链路已打通（界面部分基础组件仍保留上游 ToonFlow 视觉标识）。

| 本地服务地址 | 承担角色 |
| --- | --- |
| `http://127.0.0.1:5173` | **Vite 前端工作区**：浏览器访问入口，自动将 `/api/v2` 代理至 8000 端口 |
| `http://127.0.0.1:8000/api/v2` | **FastAPI 核心后端**：承载数据库项目、画布命令、LangGraph Agent、知识库与新版 MCP |
| `http://127.0.0.1:3000` | **Bun 插件宿主**：提供节点插件 UMD 静态资源及原版文件工作区兼容接口 |

> **注意浏览器同源校验**：默认配置下请统一使用 `http://127.0.0.1:5173` 访问，不要混写成 `http://localhost:5173`——两者在浏览器的 `Origin` 头中属于不同来源，混用会被后端本机访问防护中间件拦截。你也可以访问 `http://127.0.0.1:5173/api/v2/health` 验证 Vite 代理转发是否正常。

---

## 4. 按需挂载模型与多模态能力

修改后端 `.env` 后，需重启读取该配置的后端进程使其生效（接入第三方 API 前，请自行确认所选模型服务商的计费标准及数据隐私条款）：

| `.env` 配置项 | 用途与注意事项 |
| --- | --- |
| `agentApiKey`、`agentBaseUrl`、`agentModel` | 接入兼容 OpenAI Chat 协议的语言模型（模板内提供了 DeepSeek 配置示例）。所选模型需支持 Tool Calling、流式输出及结构化输出 |
| `agentSupportsImages` | 默认为 `false`。确认当前 `agentModel` 原生支持视觉图像输入后再设为 `true`，图片理解与视频抽帧审片均依赖此开关 |
| `embeddingApiKey` | 开启稠密向量召回与可选重排（默认调用硅基流动托管的 `Qwen/Qwen3-Embedding-8B`，固定 1024 维输出）。**注意**：此前在未配密钥时入库的纯 BM25 文档，开启向量后需重新上传或替换版本以补齐向量索引 |
| `mediaProbePath`、`agentFfmpegPath` | 默认直接从系统 `PATH` 查找 `ffprobe` 与 `ffmpeg`，也可在此显式指定可执行文件的绝对路径 |
| `mediaApiKey`、`mediaProxyUrl` | 供图片、音频与视频生成节点调用外部媒体供应商；仅在本机确需代理访问外部接口时才配置 `mediaProxyUrl` |

> **项目资料入库小贴士**：后台采用单任务槽按序处理资料入库。上传多份文档时，建议等上一份变为「已发布」后再传下一份；若状态停在「待处理」，点击「开始处理」即可手动触发；上传 PDF / DOCX 时若提示「待确认解析范围」，请先查看解析告警与提取预览，确认无误后再放行发布。

---

## 5. 开启异步媒体生成队列（可选）

仅体验画布编辑、资料检索、多智能体拆镜或本地视频抽帧审片时，无需启动本节服务。

如需运行图片、语音、音乐或视频生成任务，请先启动本机 RabbitMQ，创建名为 `toonflow` 的 Virtual Host（`vhost`），为应用账号授予该 `vhost` 的配置、读写权限，并在后端 `.env` 中补齐队列地址与媒体供应商密钥：

```dotenv
brokerUrl=amqp://toonflow:YOUR_URL_ENCODED_LOCAL_PASSWORD@127.0.0.1:5672/toonflow
workerConcurrency=2
```

> 配置校验要求 `brokerUrl` 指向本机 `5672` 端口与 `/toonflow` 虚拟主机，且 Worker 启动前至少配置了一项可用的媒体供应商凭据。

保存 `.env` 并重启 FastAPI 后，在后端根目录额外打开两个终端分别运行发布器与消费者：

- **终端四（启动 Outbox 发布与对账进程）**：

```powershell
uv run --no-sync --env-file .env python taskPublisher.py
```

- **终端五（启动独立媒体生成 Worker）**：

```powershell
uv run --no-sync --env-file .env python worker.py
```

启动后，你既可以在画布生成节点上手动点击生成，也可以在普通 Agent 对话中让助手准备好参数、在弹出的预览确认卡上核对提示词与参考图后批准提交（真实调用会产生供应商费用；若任务长时间停滞，请先查看任务当前 `phase` 以及发布器、Worker 终端日志，切勿盲目换新请求重复提交）。

---

## 常见问题排查

| 遇到的现象 | 优先排查方向 |
| --- | --- |
| **`alembic` 迁移成功，但启动 `main.py` 连不上库** | 检查两次执行所在的工作目录、加载的 `.env` 文件路径、应用角色权限以及 `databaseUrl` 中的库名是否一致 |
| **前端调用 `/api/v2/*` 接口全部返回 `403`** | 检查浏览器地址栏是否为 `127.0.0.1:5173`（而非 `localhost`），核对 `.env` 中的 `frontendOrigin` 与 Vite 代理配置，详见 [localAccess.py](../lingmeng/localAccess.py) |
| **画布拖不出节点，或音频节点波形空白** | 确认 `3000` 端口的 Bun 宿主仍在运行，且执行过 `bun run dev:plugins`；检查 `/api/nodes/get` 返回的插件启用状态是否加载了最新构建产物 |
| **资料明明已上传，Agent 搜索却查不到内容** | 打开「项目资料」列表查看该文档是否已达「已发布（`ready`）」状态；构建进行中或停在「待确认解析范围」的新版本尚未切入在线检索集合 |
| **批准了媒体生成任务，状态却一直停在 `queued`** | 确认 RabbitMQ 服务、`taskPublisher.py` 与 `worker.py` 均已启动且连接到同一配置，检查任务是否处于待核验或阻塞状态 |

**安全停机建议**：结束体验时，请稍等在途写入完成，再在各终端按 `Ctrl+C` 正常退出。只要完整保留 PostgreSQL 数据目录、后端 `data/` 目录与宿主配置，下次重启后即可在原会话中无缝查看历史记录或继续已暂停的任务。
