# 系统架构

[返回灵梦首页](../readme.md) · [本地部署](localSetup.md) · [Agent 执行](agentWorkflow.md) · [RAG 评测](ragEvaluation.md)

![灵梦系统架构，展示画布、FastAPI 业务服务、Agent、项目知识库与异步生成队列](images/systemArchitecture.png)

[查看矢量图](images/systemArchitecture.svg) · [查看原尺寸 PNG](images/systemArchitecture.png)

## 一次改动从哪里进入系统

以《深井焰痕》第 03 镜为例。创作者把铜阀的参考图接到分镜节点，Agent 也可以根据指令完成同一项操作。无论从界面、Agent 工具还是 MCP 发起，最终都要经过对应业务服务的版本和引用校验。

| 入口 | 职责 | 实现 |
| --- | --- | --- |
| Vue Flow 工作区 | 展示画布与连线，组织选区、对话和项目资料。Vite 将 `/api/v2` 转给 FastAPI，节点插件和保留的旧接口由 Bun 宿主提供 | 配套前端的 `apps/web`、`apps/server`、`packages/nodes` |
| FastAPI | 装配本地访问限制、数据库连接和路由，接收项目与画布命令 | [app.py](../lingmeng/app.py) · [routes.py](../lingmeng/routes.py) |
| Agent 写工具 | 整理目标节点、输入和命令标识，再调用业务服务 | [agentActions.py](../lingmeng/agent/agentActions.py) |
| MCP 画布工具 | 将外部客户端的画布操作交给画布服务 | [mcpRoutes.py](../lingmeng/mcp/mcpRoutes.py) · [mcpCanvas.py](../lingmeng/mcp/mcpCanvas.py) |

画布支持[八类节点](../lingmeng/nodes/nodeTypes.py)。文本、图片、音频和视频承载素材，三类生成节点描述输入与模型参数，3D 导演台用于安排机位和场景。项目、画布、节点、连线、文档与素材引用由 PostgreSQL 管理。媒体文件保存在本机数据目录，迁移项目时须一并保留数据库和文件。

## 连线提交成功，浏览器却断开了

前端先读取 `GET /api/v2/canvases/{canvasId}`，再向 `POST /api/v2/canvases/{canvasId}/commands` 提交改动。服务同时处理两个独立问题。

| 情况 | 服务如何处理 |
| --- | --- |
| 请求已经成功，客户端没有收到响应 | 在同一作用域内重发相同的 `commandId` 和请求内容，返回原来的 HTTP 状态和响应，画布不会多出第二条连线 |
| 同一个命令 ID 改用另一张参考图 | 操作、目标或请求内容发生变化，返回 `409 commandIdConflict` |
| 用户在旧快照上提交了一条新命令 | 服务校验 `expectedRevision`。发生冲突时，先读取新快照、核对目标，再决定是否发起新命令 |

[CommandExecutor](../lingmeng/canvas/commandExecutor.py) 在同一数据库事务内登记命令、锁定项目行、执行业务修改、追加项目事件并保存响应回执。任一步抛出异常，事务回滚。[CanvasService](../lingmeng/canvas/canvas.py) 负责具体的节点、连线和版本校验。同一项目的这类写入按项目行串行执行，适合当前本机单用户场景。

## 画布变更和对话进度如何返回

两个 SSE 接口分别回答“项目发生了什么变化”和“这次 Agent 运行到哪一步”。

| 事件流 | 读取方式 |
| --- | --- |
| [项目事件](../lingmeng/routes.py) | 从项目快照取得 `projectSequence`，连接 `/api/v2/projects/{projectId}/events?after={projectSequence}`。断线后以最后处理完的序号重新连接。接口要求显式传入 `after`，不同时接收 `Last-Event-ID` |
| [Agent 事件](../lingmeng/agent/agentRoutes.py) | 连接 `/api/v2/projects/{projectId}/agentRuns/{runId}/events`，查看文本输出、计划进度和等待状态。重新打开时可按运行 ID 查询状态，按会话恢复对话 |

Agent 对话里的“已连接”可以通过画布快照和写入回执验证。对话中引用的剧本原文则由[知识检索与引用服务](ragEvaluation.md)单独保存来源。

## 从批准生成到保存媒体

假设创作者在普通对话中批准了一次视频生成。即使供应商响应需要几分钟，发起请求的浏览器也不必一直保持连接。

1. [生成服务](../lingmeng/generation/generation.py) 固定本次输入，在同一事务内创建任务、登记节点上的活动任务、写入 [Outbox](../lingmeng/generation/taskOutbox.py) 待发记录、项目事件和命令回执。
2. [发布器](../taskPublisher.py) 领取待发记录，向 RabbitMQ 发布步骤消息，并记录消息代理是否确认。数据库提交后即使发布器暂时离线，仍有待发记录可查。
3. [Worker](../worker.py) 每次领取一个步骤。[执行器](../lingmeng/generation/generationExecution.py) 核对任务当前动作与租约，再准备参考素材、提交请求、查询进度、核验结果或保存文件。供应商请求在数据库事务之外执行。
4. 处理完成后，数据库记录产物与任务状态。前端根据项目事件刷新结果。排查时按本次任务的 `jobId` 查找产物，避免误用节点之前的输出。

**如果供应商已收到请求，本机却没拿到响应怎么办？** 提交前会记录提交意图。再次领取时，如果已有意图却无法确定结果，任务进入 `submitResultUnknown` 等待核验。应先核对供应商记录，再决定后续动作。命令回执可以防止重复修改本地项目，外部服务是否已计费仍需另外确认。

本项目按单机方式运行。API 采用单进程入口，发布器和 Worker 独立启动。只做画布编辑、知识检索或文字对话时，可省略媒体队列。具体命令见[本地部署](localSetup.md)。
