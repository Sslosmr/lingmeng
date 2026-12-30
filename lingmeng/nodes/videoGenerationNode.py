"""视频生成节点：配置、帧角色、模型校验与输入快照。"""

from typing import Annotated, Literal
from uuid import UUID

from fastapi.encoders import jsonable_encoder
from pydantic import Field, StrictInt, model_validator

from lingmeng.apiErrors import ApiError
from lingmeng.config import ApiConfig
from lingmeng.nodes.nodeModels import (
    DataModel, ImageReference, NodeHandle, NodeSource, NodeState,
    PromptToken, ReferenceOrder, TextToken,
)
from lingmeng.nodes import generationReferences
from lingmeng.nodes.textNode import NodeDocument
from lingmeng.media.videoModel import listModels


class VideoSelection(DataModel):
    providerId: Literal["apimart"]
    modelId: Literal["MiniMax-H3-Max"]


class VideoGenerationConfig(DataModel):
    """视频专属参数。帧角色由 mode 和图片顺序确定，不复用旧文件模式的隐含规则。"""

    model: VideoSelection | None
    mode: Literal["text", "firstFrame", "lastFrame", "firstLastFrame", "reference", "mixed"]
    duration: Annotated[StrictInt, Field(ge=5, le=15)]
    resolution: Literal["480P", "768P", "1080P"]
    ratio: Literal["21:9", "16:9", "4:3", "1:1", "3:4", "9:16", "adaptive"]
    promptModel: list[list[PromptToken]]
    referenceOrder: ReferenceOrder

    @model_validator(mode="after")
    def validatePrompt(self) -> "VideoGenerationConfig":
        characters = max(0, len(self.promptModel) - 1)
        for line in self.promptModel:
            for token in line:
                if isinstance(token, TextToken):
                    characters += len(token.text)
        if characters > 7000:
            raise ValueError("视频提示词不能超过 7000 个字符")
        if len(set(self.referenceOrder.inValues)) != len(self.referenceOrder.inValues):
            raise ValueError("引用顺序不能重复")
        if self.mode == "text" and self.ratio == "adaptive":
            raise ValueError("文生视频必须选择具体画幅")
        return self

    def normalizeReferences(self, sources: list[NodeSource], repair: bool = False) -> "VideoGenerationConfig":
        for handle in ("video", "audio"):
            if sum(source.sourceHandle == handle for source in sources) > 3:
                raise ApiError(422, "invalidReference", "参考视频、参考音频各最多三段")
        result = self.model_copy(deep=True)
        result.promptModel, result.referenceOrder.inValues = generationReferences.normalizeReferences(
            result.promptModel, result.referenceOrder.inValues,
            generationReferences.sourcePairs(sources), repair, maxImages=9,
        )
        return result


class VideoImageReference(ImageReference):
    role: Literal["first_frame", "last_frame", "reference_image"]


class TimedVideoReference(DataModel):
    sourceNodeId: UUID
    sourceHandle: Literal["video", "audio"]
    assetId: UUID
    storageKey: str
    mimeType: Literal["video/mp4", "audio/wav", "audio/mpeg"]
    byteSize: int
    sha256: str
    duration: float


class VideoGenerationNode(NodeState):
    type: Literal["remote-videoGenerationNode"]
    config: VideoGenerationConfig

    @staticmethod
    def defaultConfig() -> VideoGenerationConfig:
        return VideoGenerationConfig(
            model=None, mode="text", duration=5, resolution="768P", ratio="16:9",
            promptModel=[], referenceOrder=ReferenceOrder.model_validate({"in": []}),
        )

    @staticmethod
    def handles() -> list[NodeHandle]:
        return [
            NodeHandle(id="in", type="target", dataType=["STRING", "IMAGE", "VIDEO", "AUDIO"], label="文本、图片、视频、音频输入"),
            NodeHandle(id="video", type="source", dataType="VIDEO", label="视频输出"),
        ]

    def requireModel(self, config: ApiConfig) -> None:
        if not listModels(config) or self.config.model is None:
            raise ApiError(422, "unsupportedCapability", "请配置当前可用视频模型")

    def imageRoles(self, imageCount: int) -> list[str]:
        """只在生成时要求图片数量匹配，允许用户先连线、再选择模式。"""
        mode = self.config.mode
        if mode in {"reference", "mixed"}:
            minimum = 1 if mode == "reference" else 0
            if not minimum <= imageCount <= 9:
                raise ApiError(422, "invalidReference", "图片参考须为 1～9 张，混合参考最多 9 张")
            return ["reference_image"] * imageCount
        rolesByMode = {
            "text": [],
            "firstFrame": ["first_frame"],
            "lastFrame": ["last_frame"],
            "firstLastFrame": ["first_frame", "last_frame"],
        }
        roles = rolesByMode[mode]
        if imageCount != len(roles):
            raise ApiError(422, "invalidReference", "图片数量与视频模式不符：文生 0 张，首帧或尾帧 1 张，首尾帧 2 张")
        return roles

    def buildInputSnapshot(
        self, canvasRevision: int, documents: list[NodeDocument],
        images: list[ImageReference], config: ApiConfig, timedAssets: list[dict] | None = None,
    ) -> dict:
        self.requireModel(config)
        for image in images:
            if image.byteSize > 20971520:
                raise ApiError(422, "referenceImageTooLarge", "视频输入图片不能超过 20 MiB")
            if min(image.width, image.height) < 256 or max(image.width, image.height) > 5760:
                raise ApiError(422, "referenceImageSizeInvalid", "视频输入图片的宽和高必须为 256～5760 像素")
            if not 0.4 <= image.width / image.height <= 2.5:
                raise ApiError(422, "referenceImageRatioInvalid", "视频输入图片的宽高比必须为 0.4～2.5")
        roles = self.imageRoles(len(images))
        timed = self.timedReferences(timedAssets or [], len(images))
        timedNames = {}
        for handle, label in (("video", "参考视频"), ("audio", "参考音频")):
            for index, item in enumerate(reference for reference in timed if reference.sourceHandle == handle):
                timedNames[generationReferences.referenceKey(item.sourceNodeId, handle)] = f"第 {index + 1} 段{label}"
        imageNames: list[str] = []
        for index, role in enumerate(roles):
            if role == "first_frame":
                imageNames.append("首帧图片")
            elif role == "last_frame":
                imageNames.append("尾帧图片")
            else:
                # MiniMax 用结构化角色字段，提示词以自然语言描述参考图在数组中的位置。
                imageNames.append(f"第 {index + 1} 张参考图片")
        content = generationReferences.buildPrompt(
            self.config.promptModel, self.config.referenceOrder.inValues, documents, images, imageNames, timedNames,
        )
        if len(content.finalPrompt) > 7000:
            raise ApiError(422, "payloadTooLarge", "视频完整提示词（含引用正文和图片称呼）不能超过 7000 个字符")
        references = []
        for image, role in zip(content.images, roles):
            # 角色单独保存。以后调换连线或替换上游图片，都不修改已提交的输入。
            reference = VideoImageReference(**image.model_dump(), role=role)
            references.append(reference.model_dump())
        return jsonable_encoder({
            "snapshotVersion": 8 if self.config.mode == "mixed" else 5,
            "nodeType": self.type,
            "canvasRevision": canvasRevision,
            "configRevision": self.configRevision,
            "modelConfigVersion": config.mediaConfigVersion,
            "providerConnectionId": config.mediaConnectionId,
            "providerBase": config.mediaApiBase,
            "config": self.config.model_dump(mode="json", by_alias=True),
            "prompt": content.prompt,
            "finalPrompt": content.finalPrompt,
            "documentVersions": content.documentVersions,
            "documents": [document.model_dump() for document in content.documents],
            "mediaReferences": [*references, *(item.model_dump() for item in timed)],
        })

    def timedReferences(self, assets: list[dict], imageCount: int) -> list[TimedVideoReference]:
        if self.config.mode != "mixed":
            if assets:
                raise ApiError(422, "invalidReference", "音视频参考只适用于混合参考模式")
            return []
        counts = {"video": 0, "audio": 0}
        durations = {"video": 0.0, "audio": 0.0}
        byKey = {}
        for item in assets:
            handle = item["mediaType"]
            duration = item["duration"]
            if duration is None or not 2 <= duration <= 15:
                raise ApiError(422, "invalidReference", "每段参考视频或音频须为 2～15 秒，请先截取")
            counts[handle] += 1
            durations[handle] += duration
            if handle == "video":
                width, height = item["width"], item["height"]
                if (item["mimeType"] != "video/mp4" or item["videoCodec"] != "h264" or item["byteSize"] > 50000000
                        or not width or not height or not 256 <= min(width, height) <= max(width, height) <= 5760
                        or not 0.4 <= width / height <= 2.5):
                    raise ApiError(422, "invalidReference", "参考视频须为 50 MB 内的 H.264 MP4，宽高 256～5760，宽高比 0.4～2.5")
            elif item["mimeType"] not in {"audio/wav", "audio/mpeg"} or item["byteSize"] > 15000000:
                raise ApiError(422, "invalidReference", "参考音频须为 15 MB 内的 WAV 或 MP3")
            key = generationReferences.referenceKey(item["nodeId"], handle)
            byKey[key] = TimedVideoReference(sourceNodeId=item["nodeId"], sourceHandle=handle, assetId=item["id"],
                                             storageKey=item["storageKey"], mimeType=item["mimeType"], byteSize=item["byteSize"],
                                             sha256=item["sha256"], duration=duration)
        if not (imageCount or counts["video"]):
            raise ApiError(422, "invalidReference", "混合参考需要至少一张参考图或一段参考视频")
        if max(counts.values()) > 3 or max(durations.values()) > 15:
            raise ApiError(422, "invalidReference", "参考视频、参考音频各最多三段，各自总时长不超过 15 秒")
        ordered = [byKey[key] for key in self.config.referenceOrder.inValues if key in byKey]
        if len(ordered) != len(byKey):
            raise ApiError(422, "invalidReference", "引用顺序缺少视频或音频来源")
        return ordered
