"""图片生成节点：配置、端口、模型校验与输入快照。"""

from typing import Literal
from uuid import UUID

from fastapi.encoders import jsonable_encoder
from pydantic import SerializerFunctionWrapHandler, StrictStr, model_serializer, model_validator
from pydantic_core import PydanticCustomError
from sqlalchemy import select
from sqlalchemy.engine import Connection

from lingmeng.apiErrors import ApiError
from lingmeng.config import ApiConfig
from lingmeng.media.imageModel import imageRatios, imageSizes, listModels
from lingmeng.models import assets
from lingmeng.nodes.nodeModels import (
    DataModel, ImageReference, NodeHandle, NodeSource, NodeState,
    PromptToken, ReferenceOrder, TextToken,
)
from lingmeng.nodes import generationReferences
from lingmeng.nodes.textNode import NodeDocument


class ImageSelection(DataModel):
    providerId: Literal["apimart"]
    modelId: Literal["flux-3-image-klein"]


class ImageInpaintConfig(DataModel):
    sourceNodeId: UUID
    sourceAssetId: UUID
    originalAssetId: UUID
    guideAssetId: UUID
    maskAssetId: UUID

    def readAssets(self, connection: Connection, projectId: UUID) -> tuple[ImageReference, ImageReference, ImageReference]:
        assetIds = (self.originalAssetId, self.guideAssetId, self.maskAssetId)
        rows = connection.execute(select(
            assets.c.id, assets.c.storageKey, assets.c.byteSize, assets.c.sha256, assets.c.width, assets.c.height,
        ).where(
            assets.c.id.in_(assetIds), assets.c.projectId == projectId,
            assets.c.mediaType == "image", assets.c.mimeType == "image/png",
        )).mappings()
        byId = {row["id"]: row for row in rows}
        if len(byId) != 3:
            raise ApiError(422, "invalidReference", "重绘需要当前项目的原图、引导图和蒙版 PNG 素材")
        if len({(row["width"], row["height"]) for row in byId.values()}) != 1:
            raise ApiError(422, "invalidReference", "重绘原图、引导图和蒙版的尺寸必须一致")

        def reference(assetId: UUID) -> ImageReference:
            row = byId[assetId]
            return ImageReference(sourceNodeId=self.sourceNodeId, sourceHandle="image", assetId=assetId,
                                  storageKey=row["storageKey"], mimeType="image/png", byteSize=row["byteSize"],
                                  sha256=row["sha256"], width=row["width"], height=row["height"])

        return reference(self.originalAssetId), reference(self.guideAssetId), reference(self.maskAssetId)


class ImageGenerationConfig(DataModel):
    model: ImageSelection | None
    size: StrictStr | None
    ratio: StrictStr | None
    promptModel: list[list[PromptToken]]
    referenceOrder: ReferenceOrder
    inpaint: ImageInpaintConfig | None = None

    @model_serializer(mode="wrap")
    def serializeConfig(self, serializer: SerializerFunctionWrapHandler) -> dict:
        value = serializer(self)
        # 普通图片配置保留原有 JSON 结构与命令哈希。
        if self.inpaint is None:
            value.pop("inpaint", None)
        return value

    @model_validator(mode="after")
    def validatePrompt(self) -> "ImageGenerationConfig":
        if self.size is not None and self.size not in imageSizes:
            raise ValueError("图片分辨率不受支持")
        if self.ratio is not None and self.ratio not in imageRatios:
            raise ValueError("图片比例不受支持")
        textSize = 0
        for line in self.promptModel:
            for token in line:
                if isinstance(token, TextToken):
                    textSize += len(token.text.encode("utf-8"))
        # 行与行之间会插入一个换行符，也要计入实际 UTF-8 大小。
        newlineBytes = max(0, len(self.promptModel) - 1)
        if textSize + newlineBytes > 65536:
            raise PydanticCustomError("payloadTooLarge", "提示词不能超过 64 KiB")
        if len(set(self.referenceOrder.inValues)) != len(self.referenceOrder.inValues):
            raise ValueError("引用顺序不能重复")
        return self

    def normalizeReferences(self, sources: list[NodeSource], repair: bool = False) -> "ImageGenerationConfig":
        result = self.model_copy(deep=True)
        result.promptModel, result.referenceOrder.inValues = generationReferences.normalizeReferences(
            result.promptModel, result.referenceOrder.inValues,
            generationReferences.sourcePairs(sources), repair,
        )
        return result


class ImageGenerationNode(NodeState):
    type: Literal["remote-imageGenerationNode"]
    config: ImageGenerationConfig

    @staticmethod
    def defaultConfig() -> ImageGenerationConfig:
        return ImageGenerationConfig(
            model=None, size=None, ratio=None, promptModel=[],
            referenceOrder=ReferenceOrder.model_validate({"in": []}),
        )

    @staticmethod
    def handles() -> list[NodeHandle]:
        return [
            NodeHandle(id="in", type="target", dataType=["STRING", "IMAGE"], label="文本/图片输入"),
            NodeHandle(id="image", type="source", dataType="IMAGE", label="图片输出"),
        ]

    def requireModel(self, config: ApiConfig) -> None:
        if not listModels(config) or self.config.model is None:
            raise ApiError(422, "unsupportedCapability", "请配置当前可用图片模型")
        if not self.config.size or not self.config.ratio:
            raise ApiError(422, "validationFailed", "生成前必须选择分辨率和比例")

    def buildInputSnapshot(
        self, canvasRevision: int, documents: list[NodeDocument],
        images: list[ImageReference], config: ApiConfig,
        inpaintAssets: tuple[ImageReference, ImageReference, ImageReference] | None = None,
    ) -> dict:
        """固定实际使用的正文、图片和顺序；旧任务缺少 snapshotVersion 时仍按 M1 读取。"""
        self.requireModel(config)
        imageNames = [f"Image {number}" for number in range(1, len(images) + 1)]
        mediaReferences = images
        mask = None
        if inpaintAssets is not None:
            original, guide, mask = inpaintAssets
            remaining = [image for image in images if image.sourceNodeId != original.sourceNodeId]
            mediaReferences = [original, guide, *remaining]
            if len(mediaReferences) > 10:
                raise ApiError(422, "unsupportedCapability", "局部重绘含原图和引导图，最多再接入 8 张参考图")
            # 引用文本沿用画布顺序，供应商始终先收到原图和引导图。
            sourceKey = generationReferences.referenceKey(original.sourceNodeId, "image")
            imageKeys = {generationReferences.referenceKey(image.sourceNodeId, "image") for image in images}
            numbers = iter(range(3, len(mediaReferences) + 1))
            imageNames = [f"Image {1 if key == sourceKey else next(numbers)}"
                          for key in self.config.referenceOrder.inValues if key in imageKeys]
        for image in mediaReferences:
            if image.byteSize > 20971520 or max(image.width, image.height) > 10000:
                raise ApiError(422, "referenceImageTooLarge", "参考图片不能超过 20 MiB，且每条边不超过 10000 像素")
        content = generationReferences.buildPrompt(
            self.config.promptModel, self.config.referenceOrder.inValues, documents, images, imageNames,
        )
        mediaReferences = content.images
        if inpaintAssets is not None:
            mediaReferences = [original, guide, *(image for image in content.images if image.sourceNodeId != original.sourceNodeId)]
            content.finalPrompt = (
                "对第一张原图进行局部重绘。第二张是同一原图的引导图，红色涂抹标出了要修改的区域。"
                "只修改标注区域，保留原图布局、比例及区域外内容，不要留下红色标注，返回完整图片。\n\n"
                f"重绘要求：\n{content.finalPrompt}"
            )
        return jsonable_encoder({
            "snapshotVersion": 6 if mask is not None else 5,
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
            # 由外层 jsonable_encoder 转时间，继续保留旧快照的 +00:00 表达。
            "documents": [document.model_dump() for document in content.documents],
            "mediaReferences": [image.model_dump() for image in mediaReferences],
            **({"inpaintMask": mask.model_dump()} if mask is not None else {}),
        })
