"""节点类型选择的集中入口：数据库行转换、创建默认值、配置匹配与展示。"""

from collections.abc import Mapping
from uuid import UUID

from lingmeng.apiErrors import ApiError
from lingmeng.nodes.nodeModels import EmptyConfig, NodeSource, Position
from lingmeng.nodes.audioGenerationNode import AudioGenerationConfig, AudioGenerationNode, MusicEditConfig, SpeechConfig
from lingmeng.nodes.audioNode import AudioNode
from lingmeng.nodes.director3dNode import Director3dConfig, Director3dNode
from lingmeng.nodes.generationReferences import derivePrompt
from lingmeng.nodes.imageGenerationNode import ImageGenerationConfig, ImageGenerationNode
from lingmeng.nodes.imageNode import ImageNode
from lingmeng.nodes.nodeTypes import CanvasNode, NodeConfig
from lingmeng.nodes.textNode import TextNode
from lingmeng.nodes.videoGenerationNode import VideoGenerationConfig, VideoGenerationNode
from lingmeng.nodes.videoNode import VideoNode
from lingmeng.schemas import (
    AudioGenerationNodeInput, AudioNodeInput, Director3dNodeInput, ImageGenerationNodeInput, ImageNodeInput,
    NodeInput, TextNodeInput, VideoGenerationNodeInput, VideoNodeInput,
)


def nodeFromRow(row: Mapping) -> CanvasNode:
    """数据库有 x/y、时间列；只在这里转成业务节点，不复用创建请求 DTO。"""
    fields = {
        "id": row["id"],
        "canvasId": row["canvasId"],
        "label": row["label"],
        "position": Position(x=row["x"], y=row["y"]),
        "configRevision": row["configRevision"],
        "activeJobId": row["activeJobId"],
        "deletedAt": row["deletedAt"],
        "config": row["config"],
    }
    if row["type"] == "remote-textNode":
        return TextNode(type="remote-textNode", **fields)
    if row["type"] == "remote-imageNode":
        return ImageNode(type="remote-imageNode", **fields)
    if row["type"] == "remote-videoNode":
        return VideoNode(type="remote-videoNode", **fields)
    if row["type"] == "remote-audioNode":
        return AudioNode(type="remote-audioNode", **fields)
    if row["type"] == "remote-imageGenerationNode":
        return ImageGenerationNode(type="remote-imageGenerationNode", **fields)
    if row["type"] == "remote-videoGenerationNode":
        return VideoGenerationNode(type="remote-videoGenerationNode", **fields)
    if row["type"] == "remote-audioGenerationNode":
        return AudioGenerationNode(type="remote-audioGenerationNode", **fields)
    if row["type"] == "remote-director3dNode":
        return Director3dNode(type="remote-director3dNode", **fields)
    raise ApiError(422, "unsupportedCapability", "节点类型尚未开放")


def createNode(request: NodeInput, canvasId: UUID) -> CanvasNode:
    # 不修改原请求模型。默认配置在命令防重后补齐，历史请求 hash 才不会改变。
    fields = {
        "id": request.id,
        "canvasId": canvasId,
        "position": request.position,
        "configRevision": 1,
        "activeJobId": None,
        "deletedAt": None,
    }
    if isinstance(request, TextNodeInput):
        return TextNode(type=request.type, label=request.label or "文本", config=TextNode.defaultConfig(), **fields)
    if isinstance(request, ImageNodeInput):
        return ImageNode(type=request.type, label=request.label or "图片", config=ImageNode.defaultConfig(), **fields)
    if isinstance(request, VideoNodeInput):
        return VideoNode(type=request.type, label=request.label or "视频", config=VideoNode.defaultConfig(), **fields)
    if isinstance(request, AudioNodeInput):
        return AudioNode(type=request.type, label=request.label or "音频", config=AudioNode.defaultConfig(), **fields)
    if isinstance(request, ImageGenerationNodeInput):
        imageConfig = (request.config or ImageGenerationNode.defaultConfig()).normalizeReferences([])
        return ImageGenerationNode(type=request.type, label=request.label or "图片生成", config=imageConfig, **fields)
    if isinstance(request, VideoGenerationNodeInput):
        videoConfig = (request.config or VideoGenerationNode.defaultConfig()).normalizeReferences([])
        return VideoGenerationNode(type=request.type, label=request.label or "视频生成", config=videoConfig, **fields)
    if isinstance(request, AudioGenerationNodeInput):
        audioConfig = (request.config or AudioGenerationNode.defaultConfig()).normalizeReferences([])
        return AudioGenerationNode(type=request.type, label=request.label or "音乐生成", config=audioConfig, **fields)
    if isinstance(request, Director3dNodeInput):
        return Director3dNode(type=request.type, label=request.label or "3D导演台", config=request.config or Director3dConfig(), **fields)
    raise ApiError(422, "unsupportedCapability", "节点类型尚未开放")


def updateConfig(node: CanvasNode, candidate: NodeConfig, sources: list[NodeSource]) -> None:
    """配置更新请求没有 type，必须按数据库锁内读出的节点类型匹配。"""
    if isinstance(node, ImageGenerationNode):
        if not isinstance(candidate, ImageGenerationConfig):
            raise ApiError(422, "validationFailed", "图片配置格式无效")
        if candidate.inpaint is None and node.config.inpaint is not None:
            candidate = candidate.model_copy(update={"inpaint": node.config.inpaint})
        node.config = candidate.normalizeReferences(sources)
        return
    if isinstance(node, VideoGenerationNode):
        if not isinstance(candidate, VideoGenerationConfig):
            raise ApiError(422, "validationFailed", "视频配置格式无效")
        node.config = candidate.normalizeReferences(sources)
        return
    if isinstance(node, AudioGenerationNode):
        if type(candidate) is not type(node.config) or not isinstance(candidate, (AudioGenerationConfig, SpeechConfig, MusicEditConfig)):
            raise ApiError(422, "validationFailed", "音频节点的生成模式由创建时确定")
        node.config = candidate.normalizeReferences(sources)
        return
    if isinstance(node, Director3dNode):
        if not isinstance(candidate, Director3dConfig):
            raise ApiError(422, "validationFailed", "3D 导演台配置格式无效")
        node.config = candidate.model_copy(deep=True)
        return
    if not isinstance(candidate, EmptyConfig):
        raise ApiError(422, "validationFailed", "普通素材和文本节点配置必须为空对象")
    node.config = candidate.model_copy(deep=True)


def displayConfig(node: CanvasNode) -> dict:
    config = node.config.model_dump(mode="json", by_alias=True)
    if isinstance(node, (ImageGenerationNode, VideoGenerationNode)):
        config["prompt"] = derivePrompt(node.config.promptModel, node.config.referenceOrder.inValues)
    return config


def nodeDto(node: CanvasNode) -> dict:
    data = node.model_dump(mode="json", exclude={"canvasId", "deletedAt", "config"})
    data["config"] = displayConfig(node)
    handles = node.handles(data["config"].get("mode", "music")) if isinstance(node, AudioGenerationNode) else node.handles()
    data["handles"] = [handle.model_dump() for handle in handles]
    return data


def requireMediaOutput(node: CanvasNode, outputKey: str) -> None:
    valid = (
        outputKey == "image" and isinstance(node, (ImageNode, ImageGenerationNode))
        or outputKey == "video" and isinstance(node, (VideoNode, VideoGenerationNode))
        or outputKey == "audio" and isinstance(node, (AudioNode, AudioGenerationNode))
    )
    if not valid:
        raise ApiError(422, "unsupportedCapability", "输出端口与节点类型不匹配")
    if node.activeJobId is not None:
        raise ApiError(409, "activeJobExists", "节点已有未终结任务，不能替换输出", jobId=str(node.activeJobId))


def requireConnection(source: CanvasNode, sourceHandle: str, target: CanvasNode, targetHandle: str) -> None:
    if isinstance(target, Director3dNode):
        if source.id != target.id and targetHandle == "in" and any(
            handle.type == "source" and handle.id == sourceHandle and handle.dataType in ("STRING", "IMAGE", "VIDEO")
            for handle in source.handles()
        ):
            return
        raise ApiError(422, "unsupportedCapability", "3D 导演台只接收文本、图片或视频输出")
    if isinstance(target, ImageNode):
        if source.id != target.id and isinstance(source, (ImageNode, ImageGenerationNode)) and sourceHandle == "image" and targetHandle == "in":
            return
        raise ApiError(422, "unsupportedCapability", "图片来源端口只接收其他节点的图片输出")
    if isinstance(target, AudioGenerationNode):
        if isinstance(target.config, MusicEditConfig):
            if source.id != target.id and isinstance(source, (AudioNode, AudioGenerationNode)) and sourceHandle == "audio" and targetHandle == "in":
                return
            raise ApiError(422, "unsupportedCapability", "Flow Music 编辑只接收音频来源")
        speech = isinstance(target.config, SpeechConfig)
        targets = {"in"} if speech else {"in", "lyrics"}
        if isinstance(source, TextNode) and sourceHandle == "text" and targetHandle in targets:
            return
        raise ApiError(422, "unsupportedCapability", "朗读只接收正文文本" if speech else "基础音乐生成只接收风格或歌词文本")
    if source.id != target.id and targetHandle == "in" and isinstance(target, (ImageGenerationNode, VideoGenerationNode)):
        inputTypes = next(handle.dataType for handle in target.handles() if handle.type == "target" and handle.id == "in")
        if any(handle.type == "source" and handle.id == sourceHandle and handle.dataType in inputTypes for handle in source.handles()):
            return
    raise ApiError(422, "unsupportedCapability", "来源类型必须与生成节点的输入端口匹配")
