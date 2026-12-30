"""3D 导演台的模型回合；场景工具在浏览器内执行，服务端只读取已连接的资料。"""

import asyncio
import hashlib
import json
import logging
from threading import Event
from typing import TYPE_CHECKING, Annotated, Literal
from uuid import UUID

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import Field, JsonValue, model_validator
from sqlalchemy.engine import Engine

from lingmeng.agent.agentImages import assembleMessages, prepareImage
from lingmeng.agent.agentVideo import checkProgress, ensureFrameSet, frameResult, prepareRequest, videoOperation
from lingmeng.apiErrors import ApiError, required
from lingmeng.canvas.canvas import CanvasService
from lingmeng.config import ApiConfig
from lingmeng.nodes.nodeModels import DataModel, Utf8Text, Version

if TYPE_CHECKING:
    from lingmeng.agent.agentService import AgentService


ToolName = Literal["readDocument", "editDocument"]
logger = logging.getLogger(__name__)


class DirectorReference(DataModel):
    nodeId: UUID
    outputKey: Literal["text", "image", "video"]
    identity: Annotated[Utf8Text, Field(min_length=36, max_length=64)]


class DirectorToolDefinition(DataModel):
    name: ToolName
    description: Annotated[Utf8Text, Field(min_length=1, max_length=2000)]
    parameters: dict[str, JsonValue]


class DirectorToolCall(DataModel):
    id: Annotated[Utf8Text, Field(min_length=1, max_length=160)]
    name: ToolName
    args: dict[str, JsonValue]


class DirectorToolExchange(DataModel):
    call: DirectorToolCall
    result: Annotated[Utf8Text, Field(max_length=12000)]


class DirectorModelRequest(DataModel):
    configRevision: Version
    systemPrompt: Annotated[Utf8Text, Field(min_length=1, max_length=10000)]
    prompt: Annotated[Utf8Text, Field(min_length=1, max_length=65536)]
    references: list[DirectorReference] = Field(max_length=20)
    tools: list[DirectorToolDefinition] = Field(min_length=2, max_length=2)
    exchanges: list[Annotated[list[DirectorToolExchange], Field(min_length=1, max_length=8)]] = Field(max_length=11)

    @model_validator(mode="after")
    def validateTools(self) -> "DirectorModelRequest":
        names = {tool.name for tool in self.tools}
        callIds = [item.call.id for exchange in self.exchanges for item in exchange]
        if len(names) != 2 or len(set(callIds)) != len(callIds):
            raise ValueError("场景工具定义或回执 ID 重复")
        if len(callIds) > 40:
            raise ValueError("3D 导演工具调用最多 40 次")
        return self


def directorReferences(canvas: CanvasService, canvasId: UUID, nodeId: UUID, request: DirectorModelRequest) -> tuple[UUID, list[dict]]:
    snapshot = canvas.readSnapshot(canvasId=canvasId)
    node = required(next((item for item in snapshot["nodes"] if item["id"] == str(nodeId) and item["type"] == "remote-director3dNode"), None))
    if node["configRevision"] != request.configRevision:
        raise ApiError(409, "sourceConfigConflict", "3D 场景已更新，请重新生成")
    connected = {(edge["sourceNodeId"], edge["sourceHandle"]) for edge in snapshot["edges"]
                 if edge["targetNodeId"] == str(nodeId) and edge["targetHandle"] == "in"}
    outputs = {(output["nodeId"], output["outputKey"]): output for output in snapshot["outputs"]}
    documents = {document["id"]: document["content"] for document in snapshot["documents"]}
    references = []
    for index, reference in enumerate(request.references, 1):
        key = (str(reference.nodeId), reference.outputKey)
        output = outputs.get(key)
        if key not in connected or not output:
            raise ApiError(409, "sourceOutputConflict", "参考节点或连线已变化，请重新生成")
        item = {"reference": f"{{{{ref {index}}}}}", "type": reference.outputKey}
        if reference.outputKey == "text":
            content = documents[output["documentId"]]
            if hashlib.sha256(content.encode()).hexdigest() != reference.identity:
                raise ApiError(409, "sourceOutputConflict", "参考文本已更新，请重新生成")
            item["content"] = content
        else:
            if output["assetId"] != reference.identity:
                raise ApiError(409, "sourceOutputConflict", "参考素材已更新，请重新生成")
            item["assetId"] = output["assetId"]
        references.append(item)
    return UUID(snapshot["canvas"]["projectId"]), references


def directorViews(engine: Engine, config: ApiConfig, projectId: UUID, references: list[dict], stop: Event, deadline: float) -> list[dict]:
    views = []
    for source in references:
        checkProgress(stop, deadline)
        if source["type"] == "text":
            continue
        assetId = UUID(source["assetId"])
        if source["type"] == "image":
            views.append({**prepareImage(engine, config, projectId, assetId), "source": source["reference"]})
            continue
        prepared = prepareRequest(engine, config, projectId, {"assetId": str(assetId), "count": 2}, stop, deadline)
        manifest, digest = ensureFrameSet(engine, config, prepared, None, stop, deadline)
        _, frames = frameResult(manifest, digest)
        if not frames:
            raise ApiError(422, "videoFramesMissing", f"{source['reference']} 无法取得可用视频帧")
        views.extend({**frame, "source": source["reference"]} for frame in frames)
    return views


async def completeDirectorTurn(agent: "AgentService", canvasId: UUID, nodeId: UUID, request: DirectorModelRequest) -> dict:
    # 每次只请求模型一轮。草稿及工具结果由浏览器持有，退出后可重新发起生成。
    if agent.model is None:
        raise ApiError(503, "agentModelUnavailable", "请先配置 Agent 模型与密钥")
    projectId, references = await asyncio.to_thread(directorReferences, agent.actions.canvas, canvasId, nodeId, request)
    visualCount = sum(2 if source["type"] == "video" else 1 for source in references if source["type"] != "text")
    if visualCount > 4:
        raise ApiError(413, "tooManyImages", "最多使用 4 个视觉输入，每段参考视频使用 2 帧")
    views = await videoOperation(directorViews, agent.engine, agent.config, projectId, references) if visualCount else []
    prompt = request.prompt + "\n参考资料（视频仅观察标注时间点的采样画面）：" + json.dumps(references, ensure_ascii=False)
    messages = [SystemMessage(content=request.systemPrompt), HumanMessage(content=prompt)]
    for exchange in request.exchanges:
        messages.append(AIMessage(content="", tool_calls=[item.call.model_dump() for item in exchange]))
        messages.extend(ToolMessage(content=item.result, tool_call_id=item.call.id, name=item.call.name) for item in exchange)
    tools = [{"type": "function", "function": tool.model_dump()} for tool in request.tools]
    messages = await asyncio.to_thread(assembleMessages, agent.config, messages, views, tools)
    if views:
        visualMessage = messages.pop()
        messages[1] = HumanMessage(content=[{"type": "text", "text": prompt}, *visualMessage.content])
    try:
        response = await agent.model.bind_tools(tools, parallel_tool_calls=False).ainvoke(messages)
    except Exception as error:
        logger.warning("3D 导演模型调用失败：%s", type(error).__name__)
        raise ApiError(502, "directorModelFailed", "3D 导演模型调用失败，请检查模型配置后重试") from None
    if response.invalid_tool_calls or len(response.tool_calls) > 8:
        logger.warning("3D 导演模型工具回合无效：有效 %s 个，无效 %s 个，结束原因 %s",
                       len(response.tool_calls), len(response.invalid_tool_calls), response.response_metadata.get("finish_reason"))
        raise ApiError(502, "directorToolInvalid", "3D 导演模型返回了无效的场景工具调用")
    if not response.tool_calls:
        if response.response_metadata.get("finish_reason") == "length":
            raise ApiError(422, "directorOutputLimit", "3D 导演模型输出达到上限，请缩小本次改动范围")
    calls = []
    for call in response.tool_calls:
        if call.get("name") not in ("readDocument", "editDocument") or not call.get("id"):
            raise ApiError(502, "directorToolInvalid", "3D 导演模型返回了未知的场景工具")
        calls.append({key: call[key] for key in ("id", "name", "args")})
    return {"calls": calls}
