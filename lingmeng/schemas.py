"""HTTP / 队列请求模型；节点配置直接复用所属节点模块的定义。"""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, FiniteFloat, SerializerFunctionWrapHandler, StrictInt, StrictStr, field_validator, model_serializer, model_validator
from pydantic_core import PydanticCustomError

from lingmeng.nodes.nodeModels import (
    DataModel, EmptyConfig, Name, Position, Utf8Text, Version, safeInteger,
)
from lingmeng.nodes.audioGenerationNode import AudioGenerationConfig, MusicEditConfig, SpeechConfig
from lingmeng.nodes.director3dNode import Director3dConfig
from lingmeng.nodes.imageGenerationNode import ImageGenerationConfig
from lingmeng.nodes.nodeTypes import NodeConfig
from lingmeng.nodes.videoGenerationNode import VideoGenerationConfig


class CommandInput(DataModel):
    commandId: UUID


class NodeInputBase(DataModel):
    id: UUID
    position: Position
    label: Name | None = None


class TextNodeInput(NodeInputBase):
    type: Literal["remote-textNode"]
    config: EmptyConfig | None = None


class ImageNodeInput(NodeInputBase):
    type: Literal["remote-imageNode"]
    config: EmptyConfig | None = None


class VideoNodeInput(NodeInputBase):
    type: Literal["remote-videoNode"]
    config: EmptyConfig | None = None


class AudioNodeInput(NodeInputBase):
    type: Literal["remote-audioNode"]
    config: EmptyConfig | None = None


class ImageGenerationNodeInput(NodeInputBase):
    type: Literal["remote-imageGenerationNode"]
    config: ImageGenerationConfig | None = None


class VideoGenerationNodeInput(NodeInputBase):
    type: Literal["remote-videoGenerationNode"]
    config: VideoGenerationConfig | None = None


class AudioGenerationNodeInput(NodeInputBase):
    type: Literal["remote-audioGenerationNode"]
    config: AudioGenerationConfig | SpeechConfig | MusicEditConfig | None = None


class Director3dNodeInput(NodeInputBase):
    type: Literal["remote-director3dNode"]
    config: Director3dConfig | None = None


# 根据请求 JSON 中的 type，直接得到相应的节点输入对象。
NodeInput = Annotated[
    TextNodeInput | ImageNodeInput | VideoNodeInput | AudioNodeInput | ImageGenerationNodeInput | VideoGenerationNodeInput | AudioGenerationNodeInput | Director3dNodeInput,
    Field(discriminator="type"),
]


class EdgeInput(DataModel):
    id: UUID
    sourceNodeId: UUID
    sourceHandle: Annotated[StrictStr, Field(min_length=1, max_length=32)]
    targetNodeId: UUID
    targetHandle: Annotated[StrictStr, Field(min_length=1, max_length=32)]


class NodeAdded(DataModel):
    type: Literal["nodeAdded"]
    node: NodeInput


class NodeMoved(DataModel):
    type: Literal["nodeMoved"]
    nodeId: UUID
    position: Position


class NodeRenamed(DataModel):
    type: Literal["nodeRenamed"]
    nodeId: UUID
    label: Name


class NodeConfigUpdated(DataModel):
    type: Literal["nodeConfigUpdated"]
    nodeId: UUID
    expectedConfigRevision: Version
    # 请求不含节点 type；锁内再按数据库中的实际节点类型匹配。
    config: NodeConfig


class EdgeAdded(DataModel):
    type: Literal["edgeAdded"]
    edge: EdgeInput


class EdgeRemoved(DataModel):
    type: Literal["edgeRemoved"]
    edgeId: UUID


class NodeDeleted(DataModel):
    type: Literal["nodeDeleted"]
    nodeId: UUID


class NodeOutputBound(DataModel):
    type: Literal["nodeOutputBound"]
    nodeId: UUID
    outputKey: Literal["image", "video", "audio"]
    assetId: UUID


class DerivationSource(DataModel):
    nodeId: UUID
    outputKey: Literal["image", "video"]
    assetId: UUID


class SceneRenderSource(DataModel):
    nodeId: UUID
    configRevision: Version


class DerivedMedia(DataModel):
    nodeId: UUID
    label: Name
    position: Position
    assetId: UUID


class DerivedImage(DerivedMedia):
    edgeId: UUID | None = None


class DerivedImagesAdded(DataModel):
    """浏览器已上传结果；一次命令最多创建 100 张图片，不接受嵌套变更。"""

    type: Literal["derivedImagesAdded"]
    source: DerivationSource | SceneRenderSource
    images: list[DerivedImage] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def validateImages(self) -> "DerivedImagesAdded":
        nodeIds = [image.nodeId for image in self.images]
        edgeIds = [image.edgeId for image in self.images if image.edgeId is not None]
        if len(set(nodeIds)) != len(nodeIds) or len(set(edgeIds)) != len(edgeIds):
            raise ValueError("派生节点和连线身份不能重复")
        if edgeIds and (not isinstance(self.source, DerivationSource) or self.source.outputKey != "image"):
            raise ValueError("只有图片来源可以连接派生图片的来源端口")
        return self


class SceneVideoAdded(DataModel):
    type: Literal["sceneVideoAdded"]
    source: SceneRenderSource
    video: DerivedMedia


class ImageVariationAdded(DataModel):
    type: Literal["imageVariationAdded"]
    source: DerivationSource
    node: ImageGenerationNodeInput
    edgeId: UUID


class MediaEditSource(DataModel):
    nodeId: UUID
    outputKey: Literal["video", "audio"]
    assetId: UUID


class MediaEditTarget(DataModel):
    nodeId: UUID
    label: Name
    position: Position


class MediaRange(DataModel):
    start: Annotated[FiniteFloat, Field(strict=True, ge=0, le=3600)]
    end: Annotated[FiniteFloat, Field(strict=True, gt=0, le=3600)]

    @model_validator(mode="after")
    def validateRange(self) -> "MediaRange":
        if self.start >= self.end:
            raise ValueError("开始时间必须早于结束时间")
        return self


class VideoTrim(MediaRange):
    action: Literal["trim"]


class VideoAudioEdit(DataModel):
    action: Literal["extractAudio", "separate"]


class AudioClipEdit(DataModel):
    action: Literal["clip"]
    segments: list[MediaRange] = Field(min_length=1, max_length=32)


class AudioSpeedEdit(DataModel):
    action: Literal["speed"]
    speed: Annotated[FiniteFloat, Field(strict=True, ge=0.1, le=4)]


class MediaEdited(DataModel):
    type: Literal["mediaEdited"]
    source: MediaEditSource
    edit: Annotated[VideoTrim | VideoAudioEdit | AudioClipEdit | AudioSpeedEdit, Field(discriminator="action")]
    targets: list[MediaEditTarget] = Field(min_length=1, max_length=2)

    @model_validator(mode="after")
    def validateTargets(self) -> "MediaEdited":
        sourceType = "audio" if self.edit.action in {"clip", "speed"} else "video"
        if self.source.outputKey != sourceType:
            raise ValueError("操作与来源类型不匹配")
        count = 2 if self.edit.action == "separate" else 1
        if len(self.targets) != count or len({target.nodeId for target in self.targets}) != count:
            raise ValueError("处理结果节点的数量或身份无效")
        return self


Change = Annotated[
    NodeAdded | NodeMoved | NodeRenamed | NodeConfigUpdated | EdgeAdded | EdgeRemoved | NodeDeleted | NodeOutputBound | DerivedImagesAdded | SceneVideoAdded | ImageVariationAdded | MediaEdited,
    Field(discriminator="type"),
]


class CreateInput(CommandInput):
    name: Name


class AssetUpload(CommandInput):
    # 这些资源字段由服务端读取真实文件后构造，不能直接相信浏览器提供的值。
    # 它们参与统一命令的请求 hash，使同 requestId 换文件时返回冲突。
    commandId: UUID = Field(alias="requestId")
    mimeType: Literal["image/png", "image/jpeg", "image/webp"]
    byteSize: Annotated[StrictInt, Field(ge=1, le=52428800)]
    sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
    width: Annotated[StrictInt, Field(gt=0)]
    height: Annotated[StrictInt, Field(gt=0)]


class MediaAssetUpload(CommandInput):
    """音视频上传回执的内容身份；图片仍用 AssetUpload，保留旧请求 hash。"""

    commandId: UUID = Field(alias="requestId")
    mediaType: Literal["video", "audio"]
    mimeType: Literal["video/mp4", "video/webm", "audio/mpeg", "audio/wav", "audio/mp4"]
    byteSize: Annotated[StrictInt, Field(ge=1, le=104857600)]
    sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
    width: int | None
    height: int | None
    duration: float
    videoCodec: str | None
    audioCodec: str | None
    sampleRate: int | None
    channels: int | None


class CanvasCommand(CommandInput):
    expectedRevision: Version
    changes: Annotated[list[Change], Field(min_length=1, max_length=100)]

    @model_validator(mode="after")
    def validateBatch(self) -> "CanvasCommand":
        if len(self.changes) != 1 and any(isinstance(change, (DerivedImagesAdded, SceneVideoAdded, ImageVariationAdded, MediaEdited)) for change in self.changes):
            raise ValueError("媒体派生必须独立提交")
        return self


class DocumentCommand(CommandInput):
    expectedRevision: Version
    content: Utf8Text

    @field_validator("content")
    @classmethod
    def validateContent(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 1048576:
            raise PydanticCustomError("payloadTooLarge", "正文不能超过 1 MiB")
        return value


class DocumentVersion(DataModel):
    documentId: UUID
    revision: Version


class MediaVersion(DataModel):
    sourceNodeId: UUID
    sourceHandle: Literal["image", "video", "audio"]
    assetId: UUID


class GenerationInput(CommandInput):
    # 外部任务 API 使用 requestId，内部复用统一的 commandId 防重逻辑。
    commandId: UUID = Field(alias="requestId")
    projectId: UUID
    canvasId: UUID
    nodeId: UUID
    expectedCanvasRevision: Version
    expectedConfigRevision: Version
    expectedModelConfigVersion: Version
    documentVersions: list[DocumentVersion] = Field(max_length=100)
    mediaVersions: list[MediaVersion] = Field(default_factory=list, max_length=15)

    @model_serializer(mode="wrap")
    def serializeRequest(self, handler: SerializerFunctionWrapHandler) -> dict:
        data = handler(self)
        # M1/C1 请求没有媒体字段；空列表也省略，原 requestId 重放仍匹配旧 hash。
        if not self.mediaVersions:
            data.pop("mediaVersions", None)
        return data


class JobCommand(CommandInput):
    commandId: UUID = Field(alias="requestId")
    expectedStateVersion: Version


class ResolveCommand(JobCommand):
    action: Literal["bindProviderTask", "confirmNotAccepted", "confirmFailed", "confirmCancelled", "resumeRecovery"]
    evidenceNote: Annotated[Name, Field(max_length=200)]
    providerTaskId: Annotated[StrictStr, Field(pattern=r"^[a-zA-Z0-9_-]{1,200}$")] | None = None


class RedispatchCommand(JobCommand):
    stepVersion: Version
    reason: Name


class StepMessage(DataModel):
    protocolVersion: Literal[1]
    taskType: Literal["generationStep"]
    jobId: UUID
    stepVersion: Version
    outboxId: UUID

    @field_validator("protocolVersion", mode="before")
    @classmethod
    def validateProtocol(cls, value: object) -> int:
        # bool 是 int 的子类，isinstance(True, int) 为 True；协议版本不接受布尔值。
        if type(value) is not int or value != 1:
            raise ValueError("不支持的消息协议版本")
        return value
