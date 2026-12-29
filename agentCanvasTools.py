"""主 Agent 和子 Agent 共用的画布工具描述与读取入口。"""

import asyncio
from uuid import UUID

from agentActions import AgentActions
from agentContext import toolPageBudget
from agentInputs import textPage
from agentSkills import readSkill
from apiErrors import ApiError


canvasToolDefinitions = [
    {"type": "function", "function": {
        "name": "readSkill",
        "description": "读取内置创作与画布操作指南（如画布规范、生成流程、工作流拆解），仅返回参考文本，不执行脚本。",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string", "enum": ["canvas", "workflow"]},
            "section": {"type": "string", "enum": ["main", "generation"]},
        }, "required": ["name"], "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "getCanvas",
        "description": "分页读取当前画布的节点概览、端口、连线、当前输出及画布 revision。",
        "parameters": {"type": "object", "properties": {
            "offset": {"type": "integer", "minimum": 0},
        }, "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "readNodes",
        "description": "按节点 ID 批量读取当前画布上指定节点的完整配置、端口与配置版本（一次最多 20 个）。",
        "parameters": {"type": "object", "properties": {
            "nodeIds": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 20},
        }, "required": ["nodeIds"], "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "readDocument",
        "description": "按文本节点 ID 分页读取当前版本的 Markdown 正文。实际返回长度受上下文预算约束，未读完时按返回的 nextOffset 续读（null 表示读完）；拼接或修改前请核对 revision 一致。",
        "parameters": {"type": "object", "properties": {
            "nodeId": {"type": "string"},
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1, "maximum": 16000},
        }, "required": ["nodeId"], "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "listNodeTypes",
        "description": "查询当前支持的节点类型（remote-*）、用途、输入输出端口及默认配置，供创建节点或连线前核对。",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "listModels",
        "description": "查询指定媒体类型（image / video / audio）当前已配置的模型及可选参数规格。",
        "parameters": {"type": "object", "properties": {
            "mediaType": {"type": "string", "enum": ["image", "video", "audio"]},
        }, "required": ["mediaType"], "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "readAsset",
        "description": "读取同项目媒体资源：metadata 模式返回格式、尺寸、时长等元数据；image 模式在下一次模型调用中提供真实画面供观察。",
        "parameters": {"type": "object", "properties": {
            "assetId": {"type": "string"}, "mode": {"type": "string", "enum": ["metadata", "image"]}},
            "required": ["assetId"], "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "readReference",
        "description": (
            "查阅本会话用户随消息提交的附件与 @ 节点提及快照（反映发送当时的内容，非画布最新状态）。"
            "不传 refId 时，按轮次倒序分页列出各轮附件与提及的元信息（含 refId、文件名、类型、asset.id 等），支持用 query 搜索文件名或当轮描述，用 beforeMessageId 向前翻页；"
            "传入 refId 时，分页读取对应文本附件或提及正文的原文，按返回的 nextOffset 续读（null 表示读完）。"
        ),
        "parameters": {"type": "object", "properties": {
            "refId": {"type": "string"},
            "beforeMessageId": {"type": "string", "minLength": 1, "maxLength": 200},
            "query": {"type": "string", "minLength": 1, "maxLength": 200},
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1, "maximum": 16000},
        }, "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "applyCanvasChanges",
        "description": (
            "基于 expectedRevision 原子提交当前画布的一批变更。节点类型须使用 remote-*（如生成图片用 remote-imageGenerationNode，展示已有图片素材用 remote-imageNode）；"
            "新建节点或连线可省略 id 由服务端生成并返回。新建 remote-textNode 仅创建空白正文，写入内容请接着调用 saveDocument。"
            "支持 nodeAdded、nodeMoved、nodeRenamed、nodeConfigUpdated、edgeAdded、edgeRemoved、nodeDeleted、nodeOutputBound。"
            "示例：changes=[{\"type\":\"nodeAdded\",\"node\":{\"type\":\"remote-textNode\",\"position\":{\"x\":0,\"y\":0},\"label\":\"第一场\"}}]，"
            "连线：changes=[{\"type\":\"edgeAdded\",\"edge\":{\"sourceNodeId\":\"源ID\",\"sourceHandle\":\"text\",\"targetNodeId\":\"目标ID\",\"targetHandle\":\"in\"}}]。"
        ),
        "parameters": {"type": "object", "properties": {
            "expectedRevision": {"type": "integer", "minimum": 1},
            "changes": {"type": "array", "minItems": 1, "maxItems": 20, "items": {
                "type": "object", "properties": {
                    "type": {"type": "string", "enum": [
                        "nodeAdded", "nodeMoved", "nodeRenamed", "nodeConfigUpdated",
                        "edgeAdded", "edgeRemoved", "nodeDeleted", "nodeOutputBound",
                    ]},
                    "node": {"type": "object"},
                    "edge": {"type": "object"},
                    "nodeId": {"type": "string"},
                    "edgeId": {"type": "string"},
                    "label": {"type": "string"},
                    "position": {"type": "object"},
                    "config": {"type": "object"},
                    "expectedConfigRevision": {"type": "integer"},
                    "outputKey": {"type": "string"},
                    "assetId": {"type": "string"},
                }, "required": ["type"],
            }},
        }, "required": ["expectedRevision", "changes"], "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "saveDocument",
        "description": "基于正文 expectedRevision 完整保存文本节点的 Markdown 内容。修改已有文本前请先读取原文，保留用户未要求删改的部分。",
        "parameters": {"type": "object", "properties": {
            "documentId": {"type": "string"},
            "expectedRevision": {"type": "integer", "minimum": 1},
            "content": {"type": "string"},
        }, "required": ["documentId", "expectedRevision", "content"], "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "getGeneration",
        "description": "按 jobId 查询当前画布上已提交生成任务的实时状态、进度与产出资源 ID。",
        "parameters": {"type": "object", "properties": {"jobId": {"type": "string"}},
            "required": ["jobId"], "additionalProperties": False},
    }},
]


async def readCanvasTool(actions: AgentActions, state: dict, name: str, args: dict) -> dict:
    if not isinstance(args, dict):
        raise ValueError("工具参数格式无效")
    if name == "readSkill":
        return await asyncio.to_thread(readSkill, args.get("name"), args.get("section", "main"))
    if name == "getGeneration":
        if not isinstance(args.get("jobId"), str):
            raise ValueError("jobId 无效")
        return {"job": await asyncio.to_thread(actions.readJob, state, args["jobId"])}

    if name == "listModels":
        return {"models": actions.listModels(args.get("mediaType"))}

    if name == "listNodeTypes":
        return {"nodeTypes": actions.listNodeTypes()}

    if name == "readAsset":
        if not isinstance(args.get("assetId"), str):
            raise ValueError("assetId 无效")
        result = await asyncio.to_thread(actions.readAsset, state, args["assetId"], args.get("mode", "metadata"))
        if "imageView" in result:
            return result
        return {"asset": result, "mode": "metadata"}

    if name == "readReference":
        return await asyncio.to_thread(actions.readReference, state, args, toolPageBudget(state, actions.config))

    snapshot = await asyncio.to_thread(
        actions.canvas.readSnapshot, projectId=UUID(state["projectId"]), canvasId=UUID(state["canvasId"]),
    )

    if name == "getCanvas":
        offset = args.get("offset", 0)
        if type(offset) is not int or offset < 0 or offset > 100000:
            raise ValueError("画布读取偏移量无效")
        nodes = snapshot["nodes"][offset:offset + 100]
        edges = snapshot["edges"][offset:offset + 100]
        outputs = snapshot["outputs"][offset:offset + 100]
        nodeSummaries = []
        for node in nodes:
            nodeSummaries.append({
                "id": node["id"], "type": node["type"],
                "label": node["label"], "handles": node["handles"],
            })
        nextOffset = None
        if any(len(snapshot[key]) > offset + 100 for key in ("nodes", "edges", "outputs")):
            nextOffset = offset + 100
        return {
            "canvas": snapshot["canvas"],
            "nodes": nodeSummaries,
            "edges": edges,
            "outputs": outputs,
            "offset": offset,
            "nextOffset": nextOffset,
        }

    if name == "readNodes":
        nodeIds = args.get("nodeIds")
        if not isinstance(nodeIds, list) or not 1 <= len(nodeIds) <= 20:
            raise ValueError("nodeIds 必须包含 1 到 20 个节点 ID")
        requested = set()
        for item in nodeIds:
            if not isinstance(item, str):
                raise ValueError("节点 ID 不合法")
            nodeId = str(UUID(item))
            if nodeId in requested:
                raise ValueError("节点 ID 不能重复")
            requested.add(nodeId)
        nodes = []
        found = set()
        for node in snapshot["nodes"]:
            if node["id"] in requested:
                nodes.append(node)
                found.add(node["id"])
        return {"nodes": nodes, "missingIds": sorted(requested - found)}

    if name == "readDocument":
        nodeId = args.get("nodeId")
        offset = args.get("offset", 0)
        if not isinstance(nodeId, str) or type(offset) is not int or offset < 0 or offset > 1048576:
            raise ValueError("正文节点或偏移量无效")
        nodeId = str(UUID(nodeId))
        document = None
        for item in snapshot["documents"]:
            if item["nodeId"] == nodeId:
                document = item
                break
        if document is None:
            raise ApiError(404, "resourceNotFound", "当前画布没有这份正文")
        content = document["content"]
        return textPage({
            "nodeId": nodeId,
            "documentId": document["id"],
            "revision": document["revision"],
        }, content, offset, args.get("limit", 8000), toolPageBudget(state, actions.config))

    raise ValueError("当前不支持该工具")
