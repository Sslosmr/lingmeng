# 《深井焰痕》从分镜到成片

[返回灵梦首页](../readme.md) · [本地部署](localSetup.md) · [下载 18 秒成片](demo/rainNight.mp4?raw=1) · [下载 48 秒分镜预演](demo/deepWellPreview.mp4?raw=1)

![灵梦《深井焰痕》第一幕第二场概念封面，沈昭宁在雨夜望向井架](images/cover.png)

灶房里，三十六口盐锅的火刚刚稳住。沈昭宁有一条异常的气压曲线，周景明手里有一把分气匙。他们还缺一样能让警长下封条的东西。

在这场戏里，最关键的一次选择是让镜头停在井架顶灯上。人物说出了下井的打算，观众还没有看到风门的合页。

## 把三份资料交给 Agent

从新版首页添加项目，打开画布右上方的「项目资料」，依次上传下表的 Markdown 文件。每次等到「已发布」再继续。已经上传但显示「待处理」的条目可以点击「开始处理」。

| 文件 | 适合核对的内容 |
| --- | --- |
| [sceneScript.md](demo/sceneScript.md) | 第一幕第二场 1.2.8 至 1.2.9 的动作、对白和结尾。前情为演示补写 |
| [characterProfiles.md](demo/characterProfiles.md) | 沈昭宁的斗篷、竹筒与尺簪，周景明的工装、汗巾及旧伤。含后续线索 |
| [saltWorks.md](demo/saltWorks.md) | 煎盐灶房、导气房与井下二层的位置，以及铜阀和铁风门的区别 |

三个文件是本场戏的节选。完整评测还使用其他项目、更多文档及版本快照，详见 [RAG 评测](ragEvaluation.md)。

配置好对话模型后，可以在 Agent 面板里提出这个问题。

> 阅读第一幕第二场的 1.2.8 和 1.2.9。列出人物现在能看到的东西，再列出只在对白里出现的东西。核对铜阀和铁风门分别在哪里，逐项附上资料出处。先不要修改画布。

![画布左侧为分镜，右侧 Agent 调用资料检索并给出带引用的分析](images/agentAnalysis.jpg)

打开回答中的引用，核对 `VALVE-104` 和 `VENT-202` 对应的原文。前者是地面导气副管铜阀，可以给特写。后者在二层巷道，角色还没下井。

## 把角色参考接进镜头

将沈昭宁、周景明和灶房三张参考图接入双人镜头，再用双人镜头确定两张单人近景的视线。选中图片生成节点，可以看到引用顺序和提示词。

![角色参考和场景参考汇入同一双人镜头，再分出两张单人近景](images/imageReferences.jpg)

如果想试分镜团队，可把素材核对结果带到新任务。以下提示词供复现思路，实际回复随模型和材料变化。

> 把这一段设计为总长 48 秒的九镜分镜。请编剧分别起草“灶房对话与实物证据”和“藏起铜匙与相约下井”两组，统一周景明在画左、沈昭宁在画右。交给审阅者核对竹筒肩位、铜匙去向、对白切点和总时长。只返修有问题的镜头，列出改动依据。

## 从九镜到四段预演

| 分段 | 镜头 | 时间区间 | 镜长 | 声画衔接 |
| --- | --- | --- | --- | --- |
| A 灶房对话 | 01 灶火复稳、02 护住竹筒 | 00:00–00:14 | 3 + 11 秒 | 锅盖落下，灶火复稳。切双人中景，沈昭宁护紧右肩竹筒 |
| B 实物证据 | 03 铜阀低鸣、04 难下封条 | 00:14–00:28 | 6 + 8 秒 | 沿视线切到铜阀。沈昭宁的对白跨过切点，再回到她的眼睛 |
| C 藏起铜匙 | 05 收起铜匙、06 等到夜深 | 00:28–00:35 | 3 + 4 秒 | 铜匙轻碰后收入衣襟。切回周景明，檐雨渐近 |
| D 相约下井 | 07 雨中回望、08 约定下井、09 井灯未熄 | 00:35–00:48 | 4 + 6 + 3 秒 | 先拍两人抬眼，再留三秒井架远景，雨声压过低鸣 |

[![完整视听工作流，分镜图和四条独立环境声汇入预演节点](images/storyCanvas.jpg)](images/storyCanvas.jpg)

画布里有 24 个节点和 31 条连线。以 B 组为例，视频节点接入两张关键帧和一条 14 秒的环境声，提示词指定前 6 秒拍铜阀，后 8 秒回到沈昭宁。最后一组多接一张井架外景。

截图来自实际运行的工作区。插画在画布外制作后导入，预演由原画、对白字幕和生成的环境声在本地剪辑，包含镜号、景别和时间码。片中没有角色配音。三份示例资料用于体验检索和拆镜，导入后不会自动创建截图中的全部节点。

## 从分镜预演到有声成片

[下载 18 秒成片](demo/rainNight.mp4?raw=1) · [对照未剪的双人镜头](demo/reviewCut.mp4?raw=1) · [查看跨会话审片记录](filmReview.md)

同一场戏，48 秒的预演用来排镜头、看节奏，18 秒的短片把冲突集中在两句对白上。

> 沈昭宁　没有铁风门上的痕迹，谁肯拆封条？
>
> 周景明　那就今晚，亲自下井。

把第 02 镜「护住竹筒」和第 07 镜「雨中回望」的原画分别作为首尾帧，生成一段约 15 秒的连续表演。沈昭宁拉紧背带，周景明抬眼回话，镜头跟着她转向雨中的井架。审片时，Agent 发现转身后多出了一只竹筒。

我们再用第 03 镜的铜阀和第 09 镜的井架原画各生成一段动态空镜。成片用铜阀泄气声引出对话，人物转身前切到井架，雷声过后接回沈昭宁的侧脸。

三段视频通过 APIMart 调用 MiniMax H3 Max 生成，保留模型生成的中文对白、环境声与动作。视频生成在画布外完成，样片经灵梦的项目素材接口上传，交给 Agent 审片。最终用 FFmpeg 剪辑、混音并加上字幕。

## 用接口读回一条证据

只启动 FastAPI 和 PostgreSQL 也能体验这个过程。下面的 PowerShell 7 示例在本机创建一个独立项目，上传盐场档案，再用 BM25 查找竹筒。它不依赖模型密钥。若已经用界面创建了项目，可以直接在该项目内查阅引用。

在后端仓库根目录执行一次。保留此终端中的变量供后续步骤使用。

```powershell
$api = 'http://127.0.0.1:8000/api/v2'
$headers = @{ Origin = 'http://127.0.0.1:5173'; 'x-toonflow-workspace' = '1' }
$body = @{ commandId = [guid]::NewGuid(); name = '深井焰痕 · 资料查询' }
$project = (Invoke-RestMethod -Uri "$api/projects" -Method Post -Headers $headers -ContentType 'application/json; charset=utf-8' -Body ($body | ConvertTo-Json)).data.project
$knowledge = "$api/projects/$($project.id)/knowledge"
$form = @{ file = Get-Item -LiteralPath './docs/demo/saltWorks.md'; requestId = [guid]::NewGuid().ToString() }
$version = (Invoke-RestMethod -Uri "$knowledge/documents" -Method Post -Headers $headers -Form $form).data.version
```

用下面这条命令查看处理进度。状态变为 `ready` 后即可检索。若服务正在处理别的资料，等其结束后在项目资料列表中点击「开始处理」。

```powershell
(Invoke-RestMethod -Uri "$knowledge/versions/$($version.id)" -Headers $headers).data.version.status
```

使用同一次检索返回的检索 ID 和证据 ID 回读命中片段。

```powershell
$query = @{ query = 'BAMBOO-12'; mode = 'bm25' } | ConvertTo-Json
$result = (Invoke-RestMethod -Uri "$knowledge/search" -Method Post -Headers $headers -ContentType 'application/json' -Body $query).data
$hit = $result.evidence[0]
$source = "$knowledge/searches/$($result.retrievalId)/evidence/$($hit.evidenceId)"
(Invoke-RestMethod -Uri $source -Headers $headers).data | Select-Object title, versionNumber, locator, content
```

在返回的 `saltWorks.md` 原文里可以找到「生漆防潮测气竹筒」，并核对竹筒夹层里藏着哪份手札。
