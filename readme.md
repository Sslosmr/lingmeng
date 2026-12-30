<h1 align="center"><img src="docs/images/lingMeng.svg" width="44" alt=""> 灵梦 · LingMeng</h1>

<p align="center"><strong>你写下第一句，灵梦画出第一镜。</strong></p>
<p align="center">面向 AI 短剧与漫剧制作的无限画布与多智能体协作平台</p>

<p align="center">
  <code>Python 3.11</code>　<code>FastAPI</code>　<code>LangGraph</code>　<code>PostgreSQL</code>　<code>pgvector</code>　<code>RabbitMQ</code>　<code>MCP</code>
</p>

<p align="center">
  <a href="docs/localSetup.md">本地部署</a>　·　
  <a href="docs/deepWell.md">《深井焰痕》案例</a>　·　
  <a href="docs/filmReview.md">跨会话审片</a>　·　
  <a href="docs/architecture.md">系统架构</a>　·　
  <a href="docs/agentWorkflow.md">Agent 执行机制</a>　·　
  <a href="docs/agentRecovery.md">中断与恢复</a>　·　
  <a href="docs/ragEvaluation.md">RAG 评测</a>
</p>

做一部 AI 短剧，最难的往往不是“生成一张好看的图”，而是怎么让几十个镜头前后接得上戏：剧本和人物设定在反复改版，角色跨场次不能换了装束，还没出场的道具不能提前入画，视频模型生成的画面更可能在转身那几秒偷偷穿帮。

**灵梦（LingMeng）** 把零散的剧本设定、角色定稿与多模态视听管线收拢到同一张无限画布上。在这里，Agent 不再是画布旁边一个“聊完就忘的对话框”，而是真正读得懂剧本原文、记得住角色定妆、看得清样片画面，也能安全操作画布节点的**驻场导演助理**。

我们在前端基于开源项目 [ToonFlow](https://github.com/HBAI-Ltd/Toonflow-app) 二次开发（见配套仓库 [lingmengWeb](https://github.com/Sslosmr/lingmengWeb)），保留并适配了其直观的 Vue Flow 无限画布与**八类创作节点**（文本、图片、音频、视频、图像生成、音频生成、视频生成与 3D 导演台）；后端则在本仓库以 **FastAPI + LangGraph + PostgreSQL + RabbitMQ** 从零重写，把一套原本依赖本地文件与单轮调用的创作工具，重构为可持久化、可溯源、可恢复的 Agent 协作系统：

- **有据可查的剧本拆镜（版本化 RAG）**：支持剧本、人物设定与制作规程按版本入库，结合混合检索与多要点定向补查，Agent 的拆镜建议逐条绑定原文引用卡；即便设定改版或停用，历史分镜依然能点开回读当时的定稿依据。
- **可并行、受控授权的分镜团队（Multi-Agent）**：沿用上游「导演 — 编剧 — 审阅」的角色设定与分镜规范，基于 LangGraph 独立实现多智能体委派运行时——支持独立场次并行子会话起草、RAG 原文证据透传、节点级写入白名单（`writeScope`）、审阅后单镜定向返修以及父子任务的断点续跑。
- **接得住改稿、审得出穿帮（上下文 · 长期记忆 · 多模态）**：将单镜的临时调整与跨会话的全剧定稿严格隔离，结合本地 FFmpeg 按需抽帧，让 Agent 能调出角色定稿原图与视频样片同屏比对，精确到秒揪出道具穿帮。
- **不怕断线与误扣费的工程底座（持久化与异步恢复）**：用数据库乐观锁版本与幂等命令回执取代本地 JSON 整图覆盖；计费生成前须经人工预览确认，耗时媒体任务交由 Outbox + RabbitMQ 独立 Worker 分步推进，关掉网页或重启服务后都能沿原状态继续。

<p align="center">
  <a href="docs/demo/rainNight.mp4?raw=1"><img src="docs/images/rainNight.gif" width="840" alt="《深井焰痕》片段。沈昭宁护着竹筒，周景明抬眼，雷光照亮井架。点击下载有声成片"></a>
</p>
<p align="center">
  <strong>《深井焰痕》· 雨夜下井</strong>　<a href="docs/demo/rainNight.mp4?raw=1">下载 18 秒有声成片（1080p）</a>　·　<a href="docs/filmReview.md">看 Agent 如何找出穿帮</a>　·　<a href="docs/demo/reviewCut.mp4?raw=1">对照 15 秒未剪原始样片</a>
</p>

> “没有铁风门上的痕迹，谁肯拆封条？”周景明抬起头。  
> “那就今晚，亲自下井。”

这两句对白出自案例剧本[《深井焰痕》](docs/demo/sceneScript.md)。上面这支 18 秒有声短片，由 MiniMax H3 Max 从分镜原画生成动态镜头，经灵梦 Agent 对照定稿图找出画面穿帮，再人工选定切点剪辑而成。下面我们顺着这场雨夜戏的实际制作过程，看看灵梦为什么要这样设计。

---

## 一、从三页设定到九镜预演：一场雨夜戏怎样落上画布

煎盐灶房里，三十六口盐锅的火刚刚稳住。沈昭宁护着右肩的漆竹筒，周景明收起分气铜匙，两人约好入夜下井。对白里提到了关键证物“二层铁风门”——**拆分镜的时候，这一场应该画出铁风门吗？**

如果直接把剧本丢给普通大模型拆镜，模型很容易见词生义，顺手插进一个铁风门特写。但在灵梦里，Agent 落笔前会先联读项目资料库中的《剧本》《人物设定》与《盐场档案》：编号 `VALVE-104` 的导气铜阀就在地面导气房，可以顺着视线给特写；而 `VENT-202` 铁风门位于井下二层巷道，此时两人还在地面灶房，它只能出现在台词里。于是镜头从铜阀切回人物眼神，最后停在雨幕中的井架顶灯上，把井下空间留给后续剧情。

[![《深井焰痕》实机画布，左侧是角色和场景参考，中间是分镜任务与关键帧，右侧是声轨和视频预演](docs/images/storyCanvas.jpg)](docs/images/storyCanvas.jpg)

<p align="center">
  <strong>《深井焰痕》实机画布</strong>　24 个节点 · 31 条连线 · 9 个镜头　
  <a href="docs/demo/deepWellPreview.mp4?raw=1">下载 48 秒分镜预演</a>
</p>

| 先从剧本与设定中找依据 | 再用节点连线守住画面连续性 |
| --- | --- |
| [![Agent 查找剧本原文并给出带引用的拆镜建议](docs/images/agentAnalysis.jpg)](docs/images/agentAnalysis.jpg) | [![将两位角色与灶房作为参考接入双人镜头](docs/images/imageReferences.jpg)](docs/images/imageReferences.jpg) |
| 每条结论都绑定了原文位置，点击引用卡即可回读对应版本的档案。 | 沈昭宁、周景明与灶房参考图共同汇入双人节点，锁定站位、衣着和道具。 |

围绕“把文字剧本变成画布分镜”这一步，灵梦做了两个贴合影视制作习惯的设计选择：

- **为什么把分镜团队做成受控的并行子会话，而不是让单 Agent 一次写完九镜？**  
  一场 48 秒、9 个镜头的戏，既要卡准每镜景别与对白时长，又要守住“周景明画左、沈昭宁画右”的轴线，单次长文本生成很容易顾此失彼。我们保留了上游分镜团队「导演 — 编剧 — 审阅」的角色提示词设定，并用 LangGraph 独立实现了底层多智能体协作运行时：主 Agent 直接担任**导演**划定全局轴线与总时长，附带已查证的资料证据（`knowledgeRefs`），将“灶房对话”和“相约下井”两组独立段落作为并行子会话委派给**编剧**起草，再交由严格只读的**审阅者**逐镜核查竹筒肩位、铜匙去向与动作衔接——哪一镜接不上戏就只退回哪一镜返修；需要直接写回画布时，编剧也只能操作导演在 `writeScope` 白名单里明确授权的节点或正文，既避免推翻重来，也防止子任务越权改乱画布。
- **为什么画布连线只表达「资产引用」，而不做成全自动跑批？**  
  短剧创作需要反复挑片和微调提示词，一旦上游改个字就自动触发整条视频管线重跑，既不可控又浪费算力费用。在灵梦中，连线代表**显式的类型化输入依赖**：参考图与分镜正文按固定引用顺序汇入生成节点，后端提交时将其锁定为不可变输入快照（`inputSnapshot`），只有在创作者确认参数后才会真正发起生成。

[取用三份案例资料，亲手体验一次拆镜](docs/deepWell.md) · [阅读本场剧本节选](docs/demo/sceneScript.md)

> 画布与 Agent 对话均为实机运行截图。48 秒分镜预演用九幅原画、对白字幕和生成的环境声核对镜头节奏；首页 18 秒有声成片另由视频模型生成动态画面，完整制作过程见[《深井焰痕》案例说明](docs/deepWell.md)。

---

## 二、从多轮改稿到跨会话审片：支撑连续创作的三个核心设计

分镜落上画布后，真正的打磨才刚开始。改过好几轮之后，创作者随口一句「换个角度，其他照旧」；或者隔天新建一个会话，丢进来刚跑完的视频问「帮我看看有没有穿帮」。要接得住这些真实创作指令，Agent 不能靠无限拉长 Prompt，必须在**上下文窗口、项目长期记忆与多模态观察**之间划清边界。

### 1. 上下文工程 · 改了好几稿，怎样接住一句「换个角度，其他照旧」？

- **创作现场的痛点**：同一张画布上，分镜正文、模型参数和生成产物随时在变。如果每轮对话都把整张画布的 JSON 和历史大图全量塞给模型，不仅上下文迅速见底，导演刚补的一句细节修正也很容易淹没在旧配置里；可要是简单按消息条数一刀切，前几轮敲定的景别和站位又丢了。
- **我们的设计理由**：灵梦把**「发送那一刻的引用快照」**与**「画布此刻的实时状态」**拆开处理。创作者在输入框 `@节点` 或上传附件时，后端在同一事务内固化当时的正文版本与素材 `assetId`，需要细看配置时再按游标分页读取；工作窗口优先保护本轮目标、最新修正和未消费的工具回执，已消费的大段工具输出自动退化为带翻页线索的轻量引用，更早的完整交互则按输入预算折叠进滚动摘要（随时可用 `readHistory` 翻回原话）。等到真正落笔修改画布时，Agent 再读取最新 `revision` 做冲突校验——既记得清改稿脉络，也不会拿旧草稿覆盖新画布。

### 2. 项目长期记忆 · 换个新会话审片，还要把角色设定重头交代一遍吗？

- **创作现场的痛点**：剧组沟通里有两种截然不同的话。「这一镜把斗篷调亮一点」只是单镜的临时尝试，绝不能带到下一场戏；而「沈昭宁定稿穿棕褐防雨斗篷，右肩斜背一只漆竹筒」则是贯穿全剧的硬规矩。如果把所有历史聊天无脑写进向量库检索，前一场戏的废稿就会不断污染后续创作。
- **我们的设计理由**：我们将长期记忆设计为一份**显式受控、可溯源的项目级“定妆册”**（`memory.md` + 结构化索引），不做后台黑盒提炼。只有创作者明确要求长期记住、修改或作废某项约定时，Agent 才会更新记忆；并且每条记忆直接关联创作者当时的**原话出处与定稿参考图 `assetId`**。角色造型换版后可将旧条目归档，容量接近上限时系统按实际回读频次推荐冷门条目归档，创作者也可以随时打开面板像编辑普通 Markdown 一样直接增删。

### 3. 多模态抽帧审片 · 视频样片跑出来了，道具从哪一秒开始穿帮？

- **创作现场的痛点**：图生视频模型很擅长渲染雨夜氛围，却经常在人物转身、衣袖遮挡的短短几秒内让道具“裂变”或消失。只读节点元数据等于盲审；而把整支高清视频或几十张大图一次性塞进模型，既撑爆视觉上下文，也拿不到剪辑师真正需要的精确切点。
- **我们的设计理由**：基于本地 FFmpeg 实现**「先低清概览定位、再携定稿原图同屏精查」**的受控抽帧工具 `readVideoFrames`。Agent 先均匀采样 4 帧扫视全片（`overview`），发现可疑区间后，从项目记忆中调出角色定稿原图，与该区间的精细画面（`detail`）同屏送入视觉模型比对。每张采样帧都附带解码器输出的真实呈现时间（`actualSeconds`）；一旦记录下本轮观察结论，原图组便移出后续输入窗口，把多模态预算留给下一步追问。

### 审片实测 · 转身时，竹筒多了一只

我们在两个完全独立的会话中验证了上述三条机制的配合：第一个会话只上传[沈昭宁角色定稿图](docs/images/shenZhaoning.png)并存入长期记忆；第二个会话只上传 15 秒的[雨夜原始样片](docs/demo/reviewCut.mp4?raw=1)，不给任何穿帮位置提示。

`deepseek-flash` 从项目记忆自动找回定稿原图，先做 4 帧全片概览，再联合原图精查转身段落，在 **11.67 秒**的背影中抓出画面同时出现了两只漆竹筒；继续追问剪辑切点时，无需重传任何附件，模型沿用上下文记录补充抽帧，又在 **9.25 秒**定位到了更早的双竹筒画面。

[![跨会话审片实测回放。保存定稿、跨会话找回原图、概览、联合精查、追问切点与人工剪辑](docs/images/filmReview.gif)](docs/demo/filmReview.mp4?raw=1)

根据这份审片结论，我们在原片 **8.25 秒**切出到雨中井架空镜，**13.00 秒**再接回沈昭宁侧脸——既完整保住了两人的原声对白，也干净避开了转身时多出的那只竹筒。（回放按真实运行回执与采样帧编排，等待时间经过压缩。）

[下载 30 秒审片回放](docs/demo/filmReview.mp4?raw=1) · [核对原始采样帧、对话与工具回执](docs/filmReview.md) · [下载 18 秒剪辑成片](docs/demo/rainNight.mp4?raw=1)

---

## 三、工程底座：当创作遇上频繁改版、服务中断与长耗时生成

把 Agent 放进真实生产工作流，光靠“顺利跑通时的 Happy Path”是不够的。围绕影视项目里最常见的**资料换版、人工拍板、断线恢复与多端并发写入**，我们在后端做了完整的状态与一致性设计。

| 真实创作中的棘手问题 | 灵梦的工程实现 | 深入阅读 |
| --- | --- | --- |
| **设定集改了第 2 版，新拆镜怎么防串版？老分镜怎么查旧账？** | 文档按不可变版本构建发布，新检索只扫描当前启用版本，停用资料即时隔离；模型上下文采用 `[E1]`、`[E2]` 轮内短标记绑定证据，落库前核验还原真实版本与行号，杜绝跨检索拼错引用 ID。 | [RAG 评测与错配分析](docs/ragEvaluation.md) |
| **收费生成前要确认，写完画布突然断电重启会建出重复节点吗？** | LangGraph 基于 PostgreSQL 保存会话检查点，遇到提问、生成预览确认或等待异步产物时通过 `interrupt` 释放执行槽；写工具由运行与调用标识派生稳定 `commandId`，配合事务回执防重。 | [Agent 执行](docs/agentWorkflow.md) · [中断恢复实测](docs/agentRecovery.md) |
| **视频渲染要等好几分钟，关掉浏览器或者队列抖动怎么办？** | 生成请求、输入快照与 `taskOutbox` 同事务提交，由发布器投递 RabbitMQ；独立 Worker 按 `submit → query → persist` 分步执行，轮询期间不占执行槽，提交结果未知时转入待核验态而非盲目重扣费。 | [命令、事件与异步任务架构](docs/architecture.md) |

### 1. Agent 中断与恢复：写完画布瞬间宕机，节点不会多出一个

在第 09 镜「井灯未熄」的恢复测试中，我们让 Agent 先在画布上创建旁白文本节点，再撰写三句候选旁白。当节点刚写入成功、模型还没来得及输出回答时，直接终止 API 进程并重启服务。

[![按真实 API 运行记录重排的 36 秒回放，依次演示模型提问、媒体等待、手动停止和意外中断](docs/images/agentRecovery.gif)](docs/agentRecovery.md)

重启后，界面提示任务已暂停；创作者点击「继续任务」，Agent 通过检查点与命令回执识别出节点创建已完成，跳过重复写库，仅补做 1 次模型调用便交付了三句旁白——**画布版本保持为 2，节点依然只有 1 个**。上方 36 秒实测回放同时展示了**模型提问拍板（`askUser`）**、**等待媒体任务（`waitForJobs`）**、**用户手动停止**与**进程意外中断**四种暂停状态下的不同恢复语义。

[查看四组真实运行回执与静态分解图](docs/agentRecovery.md) · [下载 36 秒高清回放](docs/demo/agentRecovery.mp4?raw=1)

### 2. 统一业务防线与系统架构

![灵梦系统架构。前端与 MCP 接入业务服务，PostgreSQL 保存状态，RabbitMQ 调度媒体生成步骤](docs/images/systemArchitecture.png)

无论修改来自创作者在前端的拖拽编辑、内置 Agent 的写工具，还是外部客户端通过 **13 个数据库画布 MCP 工具**发起的调用，最终都收口到同一套 `CanvasService`、`GenerationService` 与 `CommandExecutor` 进行乐观锁版本（`expectedRevision`）和项目归属校验。画布状态变更与 Agent 推理进度分别通过两条独立的 SSE 事件流实时推回前端，断线后支持按事件序号增量补读。前端保留 Bun 进程提供节点插件 UMD 静态宿主与旧版文件兼容，数据库项目的全部核心业务均由 FastAPI 承载。

<details>
<summary><strong>展开查看 LangGraph 主图与子图执行流程</strong></summary>

![Agent 的模型与工具循环、资料研究、并行委派和用户确认](docs/images/agentExecution.png)

[查看路由规划、上下文压缩、资料研究子图与中断恢复细节](docs/agentWorkflow.md)

</details>

### 3. 中文影视语料 RAG 评测（100 题实测）

为了检验资料检索与引用溯源在真实剧本场景下的表现，我们使用《雾港渡口》《梨园旧案》《深井焰痕》三个中文影视项目的自建语料（涵盖剧本、人物小传、道具档案与制作规程）构建了 **100 道评测题**，覆盖编号精确匹配、语义改写、跨幕多证据联读、无答案拒答以及资料换版/停用隔离（其中 60 道单次检索题与 57 道 Agent 端到端题重合 17 道）。

![四种检索方法和三轮 Agent 评测，包括多证据覆盖率、流程完成率及引用回读](docs/images/ragEvaluation.png)

在最新的复测中：
- **单次混合检索（`pgvector` 1024 维稠密向量 + `bm25s` 中文分词 + RRF 融合）** 的证据 **Recall@5 达到 91.79%**，实际交付片段覆盖率达 **95.71%**，优于纯向量检索与通用重排配置。
- 在《深井焰痕》最考验跨文档推理的 **14 道多证据题（共 75 项必要事实）** 上，拆题与定向补查子图检索交付了 **74/75** 项事实，最终回答引用的证据覆盖了 **72/75** 项。
- 引入 `[E1]`、`[E2]` 轮内短引用绑定机制后，跨检索 ID 拼装错配从上一轮的 **48 处降至 0 处**，正文标记绑定率提升至 **99.92%（1,205/1,206）**，去重后的 602 张引用卡全部可正常回读原文。
- 评测也如实暴露了当前边界：两道在资料停用后继续追问视觉规范的题目，因模型反复尝试换词检索耗尽了单轮 20 次调用额度，最终 Agent 端到端完成 **55/57** 道题。

[查看完整评测口径、Q57 引用错配修复对比与未完成案例分析](docs/ragEvaluation.md)

---

## 四、本地快速启动

本项目当前面向本机单用户环境。运行基础画布需要 Python 3.11、`uv`、PostgreSQL 与 `pgvector`；打开完整 Web 工作区还需配合前端仓库 [lingmengWeb](https://github.com/Sslosmr/lingmengWeb)、Node.js 与 Bun。**即使暂不填写大模型或媒体供应商 API 密钥，也可以完整运行数据库画布与本地 BM25 资料检索。**

准备好 PostgreSQL（启用 `vector` 扩展）与本地 `.env` 后，在本仓库根目录依次执行：

```powershell
uv sync --locked --python 3.11 --link-mode copy
uv run --no-sync --env-file .env alembic upgrade head
uv run --no-sync --env-file .env python main.py
```

如需体验异步图片、视频、语音及音乐生成，再按需启动 RabbitMQ、Outbox 发布器（`taskPublisher.py`）与独立 Worker（`worker.py`）。

[从零开始的完整本地部署指南](docs/localSetup.md) · [不配模型密钥，直接用脚本体验《深井焰痕》资料检索](docs/deepWell.md#用接口读回一条证据)

---

## 五、源码导航

三个启动入口保留在仓库根目录，业务代码按职责收在 [lingmeng/](lingmeng) 下。可以按关注的技术主题直接进入源码。

| 关注方向 | 核心源码入口 |
| --- | --- |
| 应用装配、路由与数据结构 | [app.py](lingmeng/app.py) · [routes.py](lingmeng/routes.py) · [models.py](lingmeng/models.py) · [nodes/definitions.py](lingmeng/nodes/definitions.py) |
| 画布乐观锁命令、幂等回执与 MCP | [canvas.py](lingmeng/canvas/canvas.py) · [commandExecutor.py](lingmeng/canvas/commandExecutor.py) · [mcpCanvas.py](lingmeng/mcp/mcpCanvas.py) |
| LangGraph 主图、按需规划与上下文压缩 | [agentGraph.py](lingmeng/agent/agentGraph.py) · [agentPlanning.py](lingmeng/agent/agentPlanning.py) · [agentContext.py](lingmeng/agent/agentContext.py) |
| 项目长期记忆与原话/素材溯源 | [agentMemory.py](lingmeng/agent/agentMemory.py) · [memoryIndex.py](lingmeng/agent/memoryIndex.py) |
| 多模态视觉装配与本地 FFmpeg 视频抽帧 | [agentImages.py](lingmeng/agent/agentImages.py) · [agentVideo.py](lingmeng/agent/agentVideo.py) · [mediaEditing.py](lingmeng/media/mediaEditing.py) |
| 分镜创作团队与子会话委派权限 | [agentTeams.py](lingmeng/agent/agentTeams.py) · [agentDelegation.py](lingmeng/agent/agentDelegation.py) |
| 混合检索、多要点补查子图与短引用还原 | [knowledge/retrieval.py](lingmeng/knowledge/retrieval.py) · [agentKnowledge.py](lingmeng/agent/agentKnowledge.py) · [knowledge/citations.py](lingmeng/knowledge/citations.py) |
| 异步媒体任务状态机、Outbox 发布与 Worker | [generation.py](lingmeng/generation/generation.py) · [taskPublisher.py](taskPublisher.py) · [worker.py](worker.py) · [generationExecution.py](lingmeng/generation/generationExecution.py) |

---

## 项目来源与致谢

感谢 [HBAI-Ltd/Toonflow-app](https://github.com/HBAI-Ltd/Toonflow-app/tree/d2e94aca7b59659ff6b4ca15f03cf134ec7f0e1d) 开源的优秀工作区、无限画布交互、节点插件与分镜团队提示词设计。前端所复用上游代码的版权归 HBAI-Ltd 等原作者所有，详见[上游 MIT 声明](https://github.com/HBAI-Ltd/Toonflow-app/blob/d2e94aca7b59659ff6b4ca15f03cf134ec7f0e1d/LICENSE)。

在其画布交互与分镜角色设定的基础上，灵梦在 [lingmengWeb](https://github.com/Sslosmr/lingmengWeb) 中新增了数据库工作区、版本化命令同步、可恢复 Agent 对话面板、项目记忆管理与知识库引用回读界面；并在本仓库独立完成了 FastAPI 业务后端、异步媒体调度、LangGraph 多智能体并行委派运行时与影视资料库 RAG 系统的全部设计与实现。

## 许可与演示素材

灵梦自编程序代码采用 [MIT 许可证](license) 开源，版权所有 © 2026 Sslosmr。第三方依赖库与上游组件遵循各自的开源许可。

仓库内的灵梦品牌标识、《深井焰痕》等案例剧本与设定文本、角色插画、实机截图、评测图表及音视频样片仅用于项目功能演示，不随程序代码一并授予 MIT 许可。案例素材的具体制作方式详见[《深井焰痕》分镜案例说明](docs/deepWell.md)。
