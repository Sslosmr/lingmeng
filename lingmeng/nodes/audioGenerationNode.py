"""音频生成节点的音乐与旁白配置、引用和输入快照。"""

from typing import Annotated, Literal
from unicodedata import name
from uuid import UUID

from fastapi.encoders import jsonable_encoder
from pydantic import Field, FiniteFloat, StrictInt, StrictStr, model_validator

from lingmeng.apiErrors import ApiError
from lingmeng.media.audioModel import audioTextMaxBytes, listModels, speechApiKey, speechConfigVersion, speechConnectionId, speechEndpoint, speechMaxCharacters
from lingmeng.config import ApiConfig
from lingmeng.nodes.nodeModels import (
    DataModel, NodeHandle, NodeSource, NodeState, ReferenceOrder,
    TextToken, Utf8Text, safeInteger,
)
from lingmeng.nodes.generationReferences import referenceKey, sourcePairs
from lingmeng.nodes.textNode import NodeDocument


class AudioSelection(DataModel):
    providerId: Literal["apimart"]
    modelId: Literal["flowmusic"]


class TextReferenceToken(DataModel):
    type: Literal["reference"]
    sourceNodeId: UUID
    sourceHandle: Literal["text"]


AudioPromptToken = Annotated[TextToken | TextReferenceToken, Field(discriminator="type")]


class AudioReferenceOrder(ReferenceOrder):
    lyrics: list[StrictStr] = Field(max_length=100)


class AudioGenerationConfig(DataModel):
    model: AudioSelection | None
    bpm: Annotated[StrictInt, Field(ge=1, le=safeInteger)] | None = None
    length: Annotated[StrictInt, Field(ge=1, le=240)] = 60
    seed: Annotated[Utf8Text, Field(max_length=200)] | None = None
    title: Annotated[Utf8Text, Field(max_length=200)] = ""
    # 风格描述与歌词有独立的编辑区和输入端口。
    promptModel: list[list[AudioPromptToken]]
    lyricsModel: list[list[AudioPromptToken]]
    referenceOrder: AudioReferenceOrder

    @model_validator(mode="after")
    def validateText(self) -> "AudioGenerationConfig":
        for lines in (self.promptModel, self.lyricsModel):
            textBytes = max(0, len(lines) - 1)
            for line in lines:
                for token in line:
                    if isinstance(token, TextToken):
                        textBytes += len(token.text.encode("utf-8"))
            if textBytes > audioTextMaxBytes:
                raise ValueError("每个音乐文本编辑区不能超过 64 KiB")
        for order in (self.referenceOrder.inValues, self.referenceOrder.lyrics):
            if len(order) != len(set(order)):
                raise ValueError("同一输入端口的引用顺序不能重复")
        return self

    def normalizeReferences(self, sources: list[NodeSource], repair: bool = False) -> "AudioGenerationConfig":
        if len(sources) > 100:
            raise ApiError(422, "unsupportedCapability", "一个音乐生成节点最多连接 100 个文本来源")
        result = self.model_copy(deep=True)
        result.promptModel, result.referenceOrder.inValues = normalizeTextReferences(
            result.promptModel, result.referenceOrder.inValues, sourcePairs(sources), repair,
        )
        result.lyricsModel, result.referenceOrder.lyrics = normalizeTextReferences(
            result.lyricsModel, result.referenceOrder.lyrics, sourcePairs(sources, "lyrics"), repair,
        )
        return result


class SpeechConfig(DataModel):
    mode: Literal["speech"]
    voice: Literal["stella", "tide"] = "stella"

    def normalizeReferences(self, sources: list[NodeSource], repair: bool = False) -> "SpeechConfig":
        if len(sources) > 1 or any(source.targetHandle != "in" or source.sourceHandle != "text" for source in sources):
            raise ApiError(422, "invalidReference", "朗读只能连接一个文本节点")
        return self


class MusicEditInstruction(DataModel):
    instruction: Annotated[Utf8Text, Field(max_length=4000)] = ""


class MusicExtend(MusicEditInstruction):
    action: Literal["extend"]
    start: Annotated[FiniteFloat, Field(strict=True, ge=0, le=3600)]
    length: Annotated[FiniteFloat, Field(strict=True, gt=0, le=164)]


class MusicCover(MusicEditInstruction):
    action: Literal["cover"]
    strength: Annotated[FiniteFloat, Field(strict=True, ge=0, le=1)]


class MusicReplace(MusicEditInstruction):
    action: Literal["replace"]
    start: Annotated[FiniteFloat, Field(strict=True, ge=0, le=3600)]
    end: Annotated[FiniteFloat, Field(strict=True, gt=0, le=3600)]


class MusicConvert(DataModel):
    action: Literal["convert"]
    format: Literal["mp3", "wav"]


class MusicStems(DataModel):
    action: Literal["stems"]


class MusicEditConfig(DataModel):
    mode: Literal["musicEdit"]
    edit: Annotated[MusicExtend | MusicCover | MusicReplace | MusicConvert | MusicStems, Field(discriminator="action")]

    def normalizeReferences(self, sources: list[NodeSource], repair: bool = False) -> "MusicEditConfig":
        if len(sources) > 1 or any(source.targetHandle != "in" or source.sourceHandle != "audio" for source in sources):
            raise ApiError(422, "invalidReference", "Flow Music 编辑只能连接一个音频来源")
        return self

    def requireSource(self, duration: float) -> None:
        edit = self.edit
        if isinstance(edit, MusicEditInstruction) and not edit.instruction.strip():
            raise ApiError(422, "validationFailed", "请输入音乐编辑指令")
        if isinstance(edit, MusicExtend) and edit.start > duration:
            raise ApiError(422, "invalidReference", "续写起点不能超过原曲时长")
        if isinstance(edit, MusicReplace) and not edit.start < edit.end <= duration:
            raise ApiError(422, "invalidReference", "替换范围须满足开始时间早于结束时间，且在原曲时长内")


class AudioGenerationNode(NodeState):
    type: Literal["remote-audioGenerationNode"]
    config: AudioGenerationConfig | SpeechConfig | MusicEditConfig

    @staticmethod
    def defaultConfig() -> AudioGenerationConfig:
        return AudioGenerationConfig(
            model=None, title="", bpm=None, length=60, seed=None,
            promptModel=[], lyricsModel=[],
            referenceOrder=AudioReferenceOrder.model_validate({"in": [], "lyrics": []}),
        )

    @staticmethod
    def handles(mode: str = "music") -> list[NodeHandle]:
        if mode == "speech":
            return [
                NodeHandle(id="in", type="target", dataType="STRING", label="朗读正文"),
                NodeHandle(id="audio", type="source", dataType="AUDIO", label="语音输出"),
            ]
        if mode == "musicEdit":
            return [
                NodeHandle(id="in", type="target", dataType="AUDIO", label="Flow Music 来源"),
                NodeHandle(id="audio", type="source", dataType="AUDIO", label="音频输出"),
            ]
        return [
            NodeHandle(id="in", type="target", dataType="STRING", label="音乐风格文本"),
            NodeHandle(id="lyrics", type="target", dataType="STRING", label="歌词文本"),
            NodeHandle(id="audio", type="source", dataType="AUDIO", label="音乐输出"),
        ]

    def requireModel(self, config: ApiConfig) -> None:
        if isinstance(self.config, SpeechConfig):
            if speechApiKey(config) is None:
                raise ApiError(422, "unsupportedCapability", "请先在后端配置 DeepSeek 官方文本模型")
            return
        if not listModels(config) or (isinstance(self.config, AudioGenerationConfig) and self.config.model is None):
            raise ApiError(422, "unsupportedCapability", "请选择当前可用音乐模型")

    def buildInputSnapshot(
        self, canvasRevision: int, documents: list[NodeDocument], config: ApiConfig,
    ) -> dict:
        self.requireModel(config)
        if isinstance(self.config, MusicEditConfig):
            raise ApiError(422, "invalidReference", "Flow Music 编辑需要原曲快照")
        if isinstance(self.config, SpeechConfig):
            if len(documents) != 1 or not documents[0].content.strip():
                raise ApiError(422, "invalidReference", "请连接一个有正文的文本节点")
            document = documents[0]
            text = document.content
            if len(text) > speechMaxCharacters or len(text.encode("utf-8")) > audioTextMaxBytes or sum(
                2 if name(character, "").startswith(("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH")) else 1 for character in text
            ) > speechMaxCharacters:
                raise ApiError(422, "speechTextTooLong", "朗读正文最多 10000 个计费字符，汉字按 2 个计")
            return jsonable_encoder({
                "snapshotVersion": 7,
                "nodeType": self.type,
                "canvasRevision": canvasRevision,
                "configRevision": self.configRevision,
                "modelConfigVersion": speechConfigVersion,
                "providerConnectionId": speechConnectionId,
                "providerBase": speechEndpoint,
                "config": self.config.model_dump(mode="json"),
                "speechText": text,
                "documentVersions": [{"documentId": document.id, "revision": document.revision}],
                "mediaReferences": [],
            })
        documentsByKey = {}
        for document in documents:
            if not document.content.strip():
                raise ApiError(422, "invalidReference", "引用正文不能为空", documentId=str(document.id))
            documentsByKey[referenceKey(document.nodeId)] = document
        soundPrompt = renderText(self.config.promptModel, self.config.referenceOrder.inValues, documentsByKey)
        lyrics = renderText(self.config.lyricsModel, self.config.referenceOrder.lyrics, documentsByKey)
        if not soundPrompt and not lyrics:
            raise ApiError(422, "validationFailed", "音乐风格描述和歌词至少填写一项")
        return jsonable_encoder({
            "snapshotVersion": 4,
            "nodeType": self.type,
            "canvasRevision": canvasRevision,
            "configRevision": self.configRevision,
            "modelConfigVersion": config.mediaConfigVersion,
            "providerConnectionId": config.mediaConnectionId,
            "providerBase": config.mediaApiBase,
            "config": self.config.model_dump(mode="json", by_alias=True),
            "soundPrompt": soundPrompt,
            "lyrics": lyrics,
            "documentVersions": [{"documentId": document.id, "revision": document.revision} for document in documents],
            "documents": [document.model_dump() for document in documents],
            "mediaReferences": [],
        })

    def buildMusicEditSnapshot(self, canvasRevision: int, asset: dict, clipId: str, config: ApiConfig) -> dict:
        if not isinstance(self.config, MusicEditConfig):
            raise ValueError("错误的音乐编辑配置")
        self.config.requireSource(asset["duration"])
        return jsonable_encoder({
            "snapshotVersion": 8,
            "nodeType": self.type,
            "canvasRevision": canvasRevision,
            "configRevision": self.configRevision,
            "modelConfigVersion": config.mediaConfigVersion,
            "providerConnectionId": config.mediaConnectionId,
            "providerBase": config.mediaApiBase,
            "config": self.config.model_dump(mode="json"),
            "musicSource": {"assetId": asset["id"], "clipId": clipId, "duration": asset["duration"]},
            "documentVersions": [],
            "mediaReferences": [],
        })


def normalizeTextReferences(
    lines: list[list[AudioPromptToken]], suppliedOrder: list[str],
    sources: list[tuple[str, str]], repair: bool,
) -> tuple[list[list[AudioPromptToken]], list[str]]:
    validKeys = [referenceKey(nodeId, handle) for nodeId, handle in sorted(sources)]
    if not repair:
        for key in suppliedOrder:
            if key not in validKeys:
                raise ApiError(422, "invalidReference", "文本引用必须属于对应风格或歌词输入端口")
        for line in lines:
            for token in line:
                if isinstance(token, TextReferenceToken) and referenceKey(token.sourceNodeId) not in validKeys:
                    raise ApiError(422, "invalidReference", "文本引用必须属于对应风格或歌词输入端口")
    order = [key for key in suppliedOrder if key in validKeys]
    for key in validKeys:
        if key not in order:
            order.append(key)
    result = []
    for line in lines:
        kept = []
        for token in line:
            if isinstance(token, TextToken) or referenceKey(token.sourceNodeId) in validKeys:
                kept.append(token)
        result.append(kept)
    return result, order


def appendText(parts: list[str], text: str, currentBytes: int) -> int:
    # 在拼接前累计字节，重复引用大段正文也不会先分配巨型字符串。
    nextBytes = currentBytes + len(text.encode("utf-8"))
    if nextBytes > audioTextMaxBytes:
        raise ApiError(413, "payloadTooLarge", "风格描述和歌词展开后分别不能超过 64 KiB")
    parts.append(text)
    return nextBytes


def renderText(lines: list[list[AudioPromptToken]], order: list[str], documents: dict[str, NodeDocument]) -> str:
    """把引用正文直接放入文本，避免将 {{ref 1}} 等编辑器标记送去演唱。"""
    parts: list[str] = []
    textBytes = 0
    used = set()
    for index, line in enumerate(lines):
        if index:
            textBytes = appendText(parts, "\n", textBytes)
        for token in line:
            if isinstance(token, TextToken):
                textBytes = appendText(parts, token.text, textBytes)
            else:
                key = referenceKey(token.sourceNodeId)
                textBytes = appendText(parts, documents[key].content, textBytes)
                used.add(key)
    # 已连线但未插入编辑区的正文仍参与生成；按用户保存的顺序追加。
    for key in order:
        if key not in used:
            if parts:
                textBytes = appendText(parts, "\n\n", textBytes)
            textBytes = appendText(parts, documents[key].content, textBytes)
    return "".join(parts).strip()
