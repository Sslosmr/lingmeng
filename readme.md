<h1 align="center"><img src="docs/images/lingMeng.svg" width="44" alt=""> 灵梦 · LingMeng</h1>

<p align="center"><strong>你写下第一句，灵梦画出第一镜。</strong></p>
<p align="center">面向短剧与漫剧创作的 AI 无限画布</p>

<p align="center">
  <code>Python 3.11</code>　<code>FastAPI</code>　<code>LangGraph</code>　<code>PostgreSQL</code>　<code>pgvector</code>　<code>RabbitMQ</code>
</p>

<p align="center">
  <a href="docs/localSetup.md">本地部署</a>　·　
  <a href="docs/deepWell.md">案例演示</a>　·　
  <a href="docs/filmReview.md">审片实测</a>　·　
  <a href="docs/architecture.md">系统架构</a>　·　
  <a href="docs/agentWorkflow.md">Agent 执行</a>　·　
  <a href="docs/agentRecovery.md">中断恢复</a>　·　
  <a href="docs/ragEvaluation.md">RAG 评测</a>
</p>

灵梦把剧本、人物设定和分镜素材放在同一张画布上。创作者可以让 Agent 查找原文、按场次编写分镜、检查道具连续性，再把选定的分镜和声音接入视频节点。

本仓库实现 **FastAPI 业务后端和 LangGraph 创作 Agent**。配套前端 [lingmengWeb](https://github.com/Sslosmr/lingmengWeb) 基于 [ToonFlow](https://github.com/HBAI-Ltd/Toonflow-app) 二次开发，复用其 Vue Flow 画布和节点插件。八类节点覆盖文本、图片、音频、视频、图像生成、音频生成、视频生成和 3D 导演台。

<p align="center">
  <a href="docs/demo/rainNight.mp4?raw=1"><img src="docs/images/rainNight.gif" width="840" alt="《深井焰痕》片段。沈昭宁护着竹筒，周景明抬眼，雷光照亮井架。点击下载有声成片"></a>
</p>
<p align="center">
  <strong>《深井焰痕》· 雨夜下井</strong>　<a href="docs/demo/rainNight.mp4?raw=1">下载 18 秒有声成片（1080p）</a>　·　<a href="docs/filmReview.md">看 Agent 找出穿帮</a>
</p>

“没有铁风门上的痕迹，谁肯拆封条？”周景明抬起头。“那就今晚，亲自下井。”

这两句对白改写自[剧本原文](docs/demo/sceneScript.md)。我们用 MiniMax H3 Max 从分镜原画生成动态镜头，由 Agent 查找穿帮，再人工选择切点。[对照 15 秒原始样片](docs/demo/reviewCut.mp4?raw=1)

## 一场雨夜戏，怎样拆成九个镜头

沈昭宁护着一只漆竹筒，周景明收起铜匙。两人约好入夜下井。剧本提到了二层铁风门，**这一场应该画出铁风门吗？**

先让 Agent 查剧本和道具档案。人物还在地面灶房，铁风门只出现在对白里。于是镜头从铜阀切回人物，再跟着两人的视线落到雨中的井架，把井下空间留给后续剧情。

[![《深井焰痕》实机画布，左侧是角色和场景参考，中间是分镜任务与关键帧，右侧是声轨和视频预演](docs/images/storyCanvas.jpg)](docs/images/storyCanvas.jpg)

<p align="center">
  <strong>《深井焰痕》</strong>　24 个节点 · 31 条连线 · 9 个镜头　
  <a href="docs/demo/deepWellPreview.mp4?raw=1">下载 48 秒分镜预演</a>
</p>

| 从剧本中找依据 | 用角色和场景保持连续性 |
| --- | --- |
| [![Agent 查找剧本原文并给出带引用的拆镜建议](docs/images/agentAnalysis.jpg)](docs/images/agentAnalysis.jpg) | [![将两位角色与灶房作为参考接入双人镜头](docs/images/imageReferences.jpg)](docs/images/imageReferences.jpg) |
| 点击引用可以回读对应版本的原文。 | 同一角色参考可以连接多个镜头，核对站位、衣着和道具。 |

[取用三份案例资料，跟着完成一次拆镜](docs/deepWell.md) · [阅读剧本节选](docs/demo/sceneScript.md)

> 画布与 Agent 对话均为实机截图。48 秒分镜预演用九幅原画、字幕和环境声核对镜头节奏。首页的 18 秒短片另用视频模型生成，制作过程见[案例说明](docs/deepWell.md)。

## 从角色定稿到跨会话审片

分镜改了几轮，创作者说「换个角度，其他照旧」。要接得住这句话，Agent 得分清哪些是这次的修改，哪些是整部戏的约定，还得看一眼新镜头里到底画出了什么。

**上下文工程 · 这次改的是哪一稿？**  同一张画布上，分镜、提示词和生成结果都在变。把所有配置都塞进对话，很容易淹没导演刚补的一句要求。Agent 优先保留本轮目标、用户修正和操作回执。提到 `@节点` 时先记下版本和素材 ID，需要细节再取回当时的配置。这样既能追溯旧稿，也能在动笔前核对画布现状。

**项目长期记忆 · 换个会话还要重新交代角色吗？**  「这一镜把斗篷调亮」只管这一镜。只有创作者明确要求，Agent 才把定稿写入项目记忆。条目关联用户原话和参考图，下一次审片能找回同一张图，角色改版后也可以把旧约定归档。

**多模态审片 · 道具从哪一刻开始穿帮？**  一句「她背着竹筒」说不清数量有没有变。Agent 先抽帧看全片，再把定稿图与可疑片段的画面一起比对。结论附上实际取帧时间，剪辑师能回到原片核对。记录观察结论后，下一轮就不必重复发送整组画面。

### 审片实测 · 转身时，竹筒多了一只

第一个会话只上传[沈昭宁定稿图](docs/images/shenZhaoning.png)。第二个会话只上传[雨夜样片](docs/demo/reviewCut.mp4?raw=1)，没有提示穿帮位置。DeepSeek Flash 从项目记忆找回原图，在 **11.67 秒**看到了两只竹筒。继续追问剪辑点时，没有重传附件，模型又在 **9.25 秒**看到了同一问题。

[![跨会话审片实测回放。保存定稿、跨会话找回原图、概览、联合精查、追问切点与人工剪辑](docs/images/filmReview.gif)](docs/demo/filmReview.mp4?raw=1)

我们在原片 8.25 秒切到井架空镜，13.00 秒接回沈昭宁。对白保留下来，转身时多出的竹筒也避开了。回放根据真实运行记录和采样帧剪辑，时间经过压缩。

[下载 30 秒审片回放](docs/demo/filmReview.mp4?raw=1) · [核对原始帧、对话与工具记录](docs/filmReview.md) · [下载剪辑成片](docs/demo/rainNight.mp4?raw=1)

## 画布背后的三个工程问题

| 问题 | 实现 | 深入阅读 |
| --- | --- | --- |
| 多个角色如何一起写分镜？ | 主 Agent 担任导演。独立场次并行委派给编剧，审阅者核对连续性，导演将问题镜头交回返修。 | [规划、上下文和委派](docs/agentWorkflow.md) |
| 设定改版后，旧回答还能查证吗？ | 新检索过滤生效版本。回答中的短标记绑定到已交付的证据，旧引用保留原文版本和位置。 | [检索设计与错配案例](docs/ragEvaluation.md) |
| 生成前要确认，断线后如何继续？ | LangGraph 保存会话检查点，写工具用稳定命令 ID 查回执。生成任务与 Outbox 一起提交，Worker 分步执行。 | [命令、事件和任务恢复](docs/architecture.md) |

## Agent 中断与恢复

在第 09 镜「井灯未熄」里，Agent 已经建好旁白节点，服务却在回答前中断。重启后，创作者继续原任务，拿到了三句旁白。**画布版本保持为 2，节点仍然只有一个。**

[![按真实 API 运行记录重排的 36 秒回放，依次演示模型提问、媒体等待、手动停止和意外中断](docs/images/agentRecovery.gif)](docs/agentRecovery.md)

同样是停下来，后续操作取决于运行状态。等待回答或媒体结果时可以继续原任务，用户手动停止后可在同一会话另起一轮。演示中的图片任务在排队时取消，左侧使用案例原画。

[查看四组运行记录和静态图](docs/agentRecovery.md) · [下载 36 秒高清回放](docs/demo/agentRecovery.mp4?raw=1)

## 系统架构

![灵梦系统架构。前端与 MCP 接入业务服务，PostgreSQL 保存状态，RabbitMQ 调度媒体生成步骤](docs/images/systemArchitecture.png)

用户操作、Agent 写工具与 MCP 由相同的业务服务校验。项目变更和 Agent 运行进度分别通过 SSE 返回。前端保留 Bun 插件宿主，数据库项目的核心请求进入 FastAPI。

<details>
<summary><strong>展开 LangGraph 执行流程图</strong></summary>

![Agent 的模型与工具循环、资料研究、并行委派和用户确认](docs/images/agentExecution.png)

[查看执行机制和中断恢复细节](docs/agentWorkflow.md)

</details>

## RAG 评测

使用《雾港渡口》《梨园旧案》《深井焰痕》三个中文影视项目的自建语料，共 **100 题**。60 道单次检索题与 57 道 Agent 题有 17 道重合。

![四种检索方法和三轮 Agent 评测，包括多证据覆盖率、流程完成率及引用回读](docs/images/ragEvaluation.png)

12 月 25 日复测中，混合检索的证据 Recall@5 为 **91.79%**。在《深井焰痕》的 14 道多证据题上，工具检索到了 75 项必要事实中的 74 项，最终回答引用的证据覆盖了 72 项。两道停用资料后的追问耗尽模型调用额度，Agent 完成了 **55/57** 道题。

[查看完整评测口径、Q57 引用错配与未完成题分析](docs/ragEvaluation.md)

## 本地运行

当前面向本机单用户环境。基础画布需要 Python 3.11、uv、PostgreSQL 与 pgvector。打开 Web 界面还需要配套的改造版前端、Node.js 与 Bun。基础画布和 BM25 检索可以在不填写模型密钥的情况下运行。

准备好数据库和本地 `.env` 后，在本仓库根目录执行以下命令。

```powershell
uv sync --locked --python 3.11 --link-mode copy
uv run --no-sync --env-file .env alembic upgrade head
uv run --no-sync --env-file .env python main.py
```

[第一次运行请从这里开始](docs/localSetup.md) · [只体验《深井焰痕》的资料检索](docs/deepWell.md)

## 源码导航

| 关注点 | 从这里开始 |
| --- | --- |
| API、数据库与路由 | [app.py](app.py) · [routes.py](routes.py) · [models.py](models.py) |
| 画布命令、版本和回执 | [canvas.py](canvas.py) · [commandExecutor.py](commandExecutor.py) · [mcpCanvas.py](mcpCanvas.py) |
| Agent、计划和上下文 | [agentGraph.py](agentGraph.py) · [agentPlanning.py](agentPlanning.py) · [agentContext.py](agentContext.py) |
| 项目记忆与来源 | [agentMemory.py](agentMemory.py) · [memoryIndex.py](memoryIndex.py) |
| 参考图与视频抽帧 | [agentImages.py](agentImages.py) · [agentVideo.py](agentVideo.py) |
| 分镜团队与权限 | [agentTeams.py](agentTeams.py) · [agentDelegation.py](agentDelegation.py) |
| 检索、补查与引用 | [knowledge/retrieval.py](knowledge/retrieval.py) · [agentKnowledge.py](agentKnowledge.py) · [knowledge/citations.py](knowledge/citations.py) |
| 媒体生成与恢复 | [generation.py](generation.py) · [taskPublisher.py](taskPublisher.py) · [worker.py](worker.py) · [generationExecution.py](generationExecution.py) |

## 项目来源与致谢

感谢 [HBAI-Ltd/Toonflow-app](https://github.com/HBAI-Ltd/Toonflow-app/tree/d2e94aca7b59659ff6b4ca15f03cf134ec7f0e1d) 提供的工作区、画布与节点插件。复用版本的版权归 HBAI-Ltd 所有，许可见[上游 MIT 声明](https://github.com/HBAI-Ltd/Toonflow-app/blob/d2e94aca7b59659ff6b4ca15f03cf134ec7f0e1d/LICENSE)。

灵梦在配套前端中接入了数据库项目、Agent 对话、项目资料与引用回读。本仓库重写了画布持久化、任务执行和模型接入，并实现了多智能体编排、项目知识检索与引用溯源。

## 许可与演示素材

灵梦的自编代码采用 [MIT 许可证](license)，版权所有 © 2026 Sslosmr。依赖库与上游组件遵循各自的许可。

灵梦标识、《深井焰痕》案例文本、插画、界面截图、图表和音视频仅用于项目展示，未随程序代码一并授予 MIT 许可。案例素材的制作方式见[分镜案例](docs/deepWell.md)。
