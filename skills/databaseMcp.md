---
name: toonflow-canvas
description: 通过 ToonFlow 数据库画布 MCP 读取项目、修改节点和正文、绑定素材及提交媒体任务。
---

# ToonFlow 数据库画布

在 ToonFlow 的「设置 → 通讯 → MCP → 数据库画布」复制客户端配置。使用当前显示的 Streamable HTTP 地址，保留末尾的 /mcp/，并发送 Bearer 凭证。客户端的工具列表和参数 schema 是操作依据。

## 定位目标

- 调用 getCanvas 列出项目。传 projectId 列出该项目的画布，再传 canvasId 读取画布版本、节点、端口和连线。
- 使用 nextOffset 续读，画布和正文分页可使用上一页的 expectedRevision。需要当前节点配置、配置版本、端口和输出时，调用 readNode。文本正文使用其 document.id 调用 getCanvas。
- 使用实际返回的项目、画布、节点及端口身份，遇到同名项目或画布时先确认目标。数据库服务可以独立访问，打开的画布会通过项目事件同步更新。

## 写入画布与正文

- 用 createCanvas 在现有项目中新建画布；用 createNode、createEdge 添加节点或连线。节点和连线使用新 UUID，连接前核对实际端口和类型。
- applyCanvasChanges 按画布 expectedRevision 原子提交 1 至 100 项变更。修改节点配置前用 readNode 获取完整 config 和 configRevision。删除节点会移除关联连线。FFmpeg 等媒体派生变更按工具 schema 单独提交。
- writeText 按正文 expectedRevision 完整替换 Markdown，正文上限 1 MiB。编辑已有正文前读完实际内容，保留未要求修改的内容。新建文本节点后，从回执取得正文 ID 和版本。
- uploadAsset 支持项目内 PNG、JPEG、WebP、MP4、WebM、MP3、WAV 和 M4A 素材，使用标准 Base64，单文件最多 2 MiB。用返回的 asset.id 通过 nodeOutputBound 绑定到同项目节点。
- 每次写请求使用独立 commandId 或 requestId。结果未知时，按原身份和完全相同的参数核对回执。版本冲突时重读目标，判断修改仍适用后，再用新的请求身份提交。

## 生成与查询

1. 用 listGenerationModels 查询 image、video、audio 或 speech 的真实配置能力。先完成节点参数和引用配置。
2. 用 previewGeneration 获取实际提示词、参考素材和待提交请求。向用户展示预览并获得确认后，将返回的 request 原样交给 submitGeneration。输入改变时重新预览。
3. 用 getGeneration 按 jobId 查询状态，或按画布和节点分页列出历史任务。以 succeeded、failed、cancelled 等业务状态判断结果，进度达到 100% 时仍可能在保存产物。成功后报告实际结果素材 ID。
4. 用户要求停止时，先查询任务状态和 stateVersion。cancelGeneration 使用最新 expectedStateVersion，仅支持进入供应商提交阶段前取消。

向用户报告实际成功的写入、当前媒体任务状态与结果位置。项目内聊天、分镜团队和资料库从应用界面使用。
