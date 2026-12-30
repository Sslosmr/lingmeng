"""A1 对话请求；所有身份与回答都由服务端再次核对。"""

import re
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, StrictInt, field_validator, model_validator

from lingmeng.agent.agentTeams import TeamName
from lingmeng.nodes.nodeModels import DataModel, Name, Utf8Text
from lingmeng.schemas import CommandInput


class ImageAttachmentInput(DataModel):
    kind: Literal["image"]
    assetId: UUID
    name: Name


class TextAttachmentInput(DataModel):
    kind: Literal["text"]
    attachmentId: UUID


class VideoAttachmentInput(DataModel):
    kind: Literal["video"]
    assetId: UUID
    name: Name


class NodeMentionInput(DataModel):
    refId: str = Field(min_length=1, max_length=120, pattern=r"^[a-zA-Z0-9:._-]+$")
    canvasId: UUID
    nodeId: UUID
    outputKey: Literal["text", "image", "video", "audio"] | None = None


AgentAttachmentInput = Annotated[ImageAttachmentInput | TextAttachmentInput | VideoAttachmentInput, Field(discriminator="kind")]


VideoTime = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
VisualStrategy = Literal["overview", "detail"]


class VideoFrameInput(DataModel):
    assetId: UUID
    referenceAssetId: UUID | None = None
    strategy: VisualStrategy | None = None
    startSeconds: VideoTime | None = None
    endSeconds: VideoTime | None = None
    count: Annotated[StrictInt, Field(ge=1, le=4)] | None = None
    timestampsSeconds: list[VideoTime] | None = Field(default=None, min_length=1, max_length=4)

    @model_validator(mode="after")
    def validateSelection(self) -> "VideoFrameInput":
        if self.timestampsSeconds is not None:
            if self.startSeconds is not None or self.endSeconds is not None or self.count is not None:
                raise ValueError("指定时间点与区间采样参数不能同时使用")
            self.timestampsSeconds = sorted(set(self.timestampsSeconds))
        if self.referenceAssetId == self.assetId:
            raise ValueError("参考图必须是独立的图片资产")
        if self.referenceAssetId and (self.count or len(self.timestampsSeconds or [])) > 3:
            raise ValueError("联合观察包含一张参考图，最多可选三个视频时间点，请分批核查")
        return self

    @property
    def observationStrategy(self) -> VisualStrategy:
        targeted = self.timestampsSeconds is not None or self.startSeconds is not None or self.endSeconds is not None
        return self.strategy or ("detail" if targeted else "overview")


class HistoryInput(DataModel):
    messageId: Utf8Text | None = Field(default=None, min_length=1, max_length=200)
    beforeMessageId: Utf8Text | None = Field(default=None, min_length=1, max_length=200)
    query: Utf8Text | None = Field(default=None, min_length=1, max_length=200)
    offset: Annotated[StrictInt, Field(ge=0)] = 0
    limit: Annotated[StrictInt, Field(ge=1, le=2000)] = 2000

    @model_validator(mode="after")
    def validateSelection(self) -> "HistoryInput":
        if self.messageId is not None and (self.beforeMessageId is not None or self.query is not None):
            raise ValueError("按消息读取时不能同时搜索或翻阅目录")
        if self.messageId is None and self.offset:
            raise ValueError("offset 仅用于读取指定消息")
        return self


class ReferenceInput(DataModel):
    refId: UUID | None = None
    part: Literal["content", "config"] = "content"
    beforeMessageId: Utf8Text | None = Field(default=None, min_length=1, max_length=200)
    query: Utf8Text | None = Field(default=None, min_length=1, max_length=200)
    offset: Annotated[StrictInt, Field(ge=0)] = 0
    limit: Annotated[StrictInt, Field(ge=1, le=16000)] = 8000

    @model_validator(mode="after")
    def validateSelection(self) -> "ReferenceInput":
        if self.refId is not None and (self.beforeMessageId is not None or self.query is not None):
            raise ValueError("按 refId 读取内容时不能同时搜索或翻阅目录")
        if self.refId is None and self.offset:
            raise ValueError("offset 仅用于按 refId 分段读取内容；翻阅目录请使用 beforeMessageId")
        if self.refId is None and self.part == "config":
            raise ValueError("读取节点配置必须指定 refId")
        return self


class TextUploadInput(CommandInput):
    name: Name
    format: Literal["txt", "md"]
    sha256: str
    byteSize: int


class AgentConversationInput(DataModel):
    conversationId: UUID


AgentMode = Literal["auto", "direct", "planned"]
maxAgentCalls = 500
AgentCallLimit = Annotated[StrictInt, Field(ge=1, le=maxAgentCalls)]


class AgentSendInput(DataModel):
    requestId: UUID
    canvasId: UUID
    prompt: Annotated[Utf8Text, Field(max_length=16000)] = ""
    attachments: list[AgentAttachmentInput] = Field(default_factory=list, max_length=8)
    mentions: list[NodeMentionInput] = Field(default_factory=list, max_length=20)
    mode: AgentMode = "auto"
    team: TeamName | None = None
    modelLimit: AgentCallLimit | None = 50
    toolLimit: AgentCallLimit | None = 50

    @field_validator("prompt")
    @classmethod
    def validatePromptBytes(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 32768:
            raise ValueError("消息不能超过 32 KiB")
        return value

    @model_validator(mode="after")
    def validateInput(self) -> "AgentSendInput":
        if not self.prompt.strip() and not self.attachments and not self.mentions:
            raise ValueError("请填写消息或添加附件、节点提及")
        tokens = re.findall(r"\{\{mention:([^{}]+)\}\}", self.prompt)
        identities = [mention.refId for mention in self.mentions]
        if len(set(identities)) != len(identities) or tokens != identities:
            raise ValueError("提及标签必须与引用列表的身份、数量和顺序一致")
        return self


class AgentResumeInput(DataModel):
    requestId: UUID
    waitId: str | None = Field(default=None, min_length=1, max_length=200)
    answer: Annotated[Utf8Text, Field(min_length=1, max_length=8000)] | None = None
    decision: Literal["approve", "reject"] | None = None
    extraModelCalls: Annotated[StrictInt, Field(ge=0, le=maxAgentCalls)] = 0
    extraToolCalls: Annotated[StrictInt, Field(ge=0, le=maxAgentCalls)] = 0
