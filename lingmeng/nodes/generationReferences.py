"""图片与视频生成共用的稳定引用、提示词和临时地址规则。"""

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from urllib.parse import quote
from uuid import UUID

from pydantic import ValidationError

from lingmeng.apiErrors import ApiError
from lingmeng.nodes.nodeModels import (
    ImageReference, NodeSource, PreparedReference, PromptToken, ReferenceToken, TextToken,
)
from lingmeng.nodes.textNode import NodeDocument


def sourcePairs(sources: list[NodeSource], targetHandle: str = "in") -> list[tuple[str, str]]:
    return [(str(source.sourceNodeId), source.sourceHandle) for source in sources if source.targetHandle == targetHandle]


def referenceKey(sourceNodeId: str | UUID, sourceHandle: str = "text") -> str:
    """与前端相同的编码；节点改名和引用重排不会改变身份。"""
    encoded = json.dumps([str(sourceNodeId), sourceHandle], separators=(",", ":"))
    return quote(encoded, safe="~()*!.'-")


def derivePrompt(promptModel: list[list[PromptToken]], referenceOrder: list[str]) -> str:
    """仅供编辑器摘要展示；供应商提示词由 buildPrompt 展开稳定 token。"""
    promptLines: list[str] = []
    for line in promptModel:
        parts: list[str] = []
        for token in line:
            if isinstance(token, TextToken):
                parts.append(token.text)
            else:
                key = referenceKey(token.sourceNodeId, token.sourceHandle)
                number = referenceOrder.index(key) + 1
                parts.append("{{ref %s}}" % number)
        promptLines.append("".join(parts))
    return "\n".join(promptLines)


def normalizeReferences(
    promptModel: list[list[PromptToken]], suppliedOrder: list[str],
    sources: list[tuple[str, str]], repair: bool = False, maxImages: int = 10,
) -> tuple[list[list[PromptToken]], list[str]]:
    """新配置严格校验；删除边后的 repair 模式清理失效引用，保留普通文本。"""
    validKeys: list[str] = []
    for nodeId, handle in sorted(sources):
        validKeys.append(referenceKey(nodeId, handle))
    if len(validKeys) > 100:
        raise ApiError(422, "unsupportedCapability", "一个生成节点最多连接 100 个来源")
    imageCount = 0
    for nodeId, handle in sources:
        if handle == "image":
            imageCount += 1
    if imageCount > maxImages:
        raise ApiError(422, "unsupportedCapability", f"当前模型最多支持 {maxImages} 张图片输入")

    if not repair:
        for key in suppliedOrder:
            if key not in validKeys:
                raise ApiError(422, "invalidReference", "引用必须指向本节点当前有效的连线")
        for line in promptModel:
            for token in line:
                if isinstance(token, ReferenceToken):
                    key = referenceKey(token.sourceNodeId, token.sourceHandle)
                    if key not in validKeys:
                        raise ApiError(422, "invalidReference", "引用必须指向本节点当前有效的连线")

    order: list[str] = []
    for key in suppliedOrder:
        if key in validKeys:
            order.append(key)
    for key in validKeys:
        if key not in suppliedOrder:
            order.append(key)
    if repair:
        repairedLines = []
        for line in promptModel:
            repairedLine = []
            for token in line:
                if isinstance(token, TextToken) or referenceKey(token.sourceNodeId, token.sourceHandle) in validKeys:
                    repairedLine.append(token)
            repairedLines.append(repairedLine)
        promptModel = repairedLines
    return promptModel, order


def referencesReady(snapshot: dict, prepared: list[dict], now: datetime) -> bool:
    """临时地址将过期时重新准备原资源，不能更改原快照或重新提交收费任务。"""
    references = snapshot.get("mediaReferences", [])
    if len(references) != len(prepared):
        return False
    for reference, value in zip(references, prepared):
        try:
            item = PreparedReference.model_validate(value)
        except ValidationError:
            return False
        if str(item.assetId) != reference["assetId"] or item.expiresAt.tzinfo is None:
            return False
        if item.expiresAt <= now + timedelta(minutes=2):
            return False
    return True


@dataclass
class PromptContent:
    prompt: str
    finalPrompt: str
    documents: list[NodeDocument]
    images: list[ImageReference]
    documentVersions: list[dict]


def appendPromptText(parts: list[str], text: str, currentBytes: int) -> int:
    # 引用正文可以重复出现，必须在拼接前限制实际字节数，避免先分配巨型字符串。
    nextBytes = currentBytes + len(text.encode("utf-8"))
    if nextBytes > 1048576:
        raise ApiError(413, "payloadTooLarge", "完整生成提示词不能超过 1 MiB")
    parts.append(text)
    return nextBytes


def buildPrompt(
    promptModel: list[list[PromptToken]], referenceOrder: list[str],
    documents: list[NodeDocument], images: list[ImageReference], imageNames: list[str],
    timedNames: dict[str, str] | None = None,
) -> PromptContent:
    """文本 token 原样保留，正文引用直接展开，图片引用使用具体模型的称呼。"""
    if len(imageNames) != len(images):
        raise ApiError(422, "invalidReference", "图片称呼必须完整覆盖当前图片输入")
    documentsByKey: dict[str, NodeDocument] = {}
    for document in documents:
        if not document.content.strip():
            raise ApiError(422, "invalidReference", "引用正文不能为空", documentId=str(document.id))
        documentsByKey[referenceKey(document.nodeId)] = document

    imagesByKey: dict[str, ImageReference] = {}
    for image in images:
        imagesByKey[referenceKey(image.sourceNodeId, image.sourceHandle)] = image

    orderedDocuments: list[NodeDocument] = []
    orderedImages: list[ImageReference] = []
    referenceTexts: dict[str, str] = {}
    versions: list[dict] = []
    for key in referenceOrder:
        document = documentsByKey.get(key)
        image = imagesByKey.get(key)
        if document is not None:
            orderedDocuments.append(document)
            referenceTexts[key] = document.content
            versions.append({"documentId": document.id, "revision": document.revision})
        elif image is not None:
            orderedImages.append(image)
            # 图片顺序来自 referenceOrder，文本引用不会占用图片编号或首尾帧角色。
            referenceTexts[key] = imageNames[len(orderedImages) - 1]
        elif timedNames and key in timedNames:
            referenceTexts[key] = timedNames[key]
        else:
            raise ApiError(422, "invalidReference", "引用来源尚无可用输出")

    parts: list[str] = []
    textBytes = 0
    usedReferences: set[str] = set()
    for index, line in enumerate(promptModel):
        if index:
            textBytes = appendPromptText(parts, "\n", textBytes)
        for token in line:
            if isinstance(token, TextToken):
                textBytes = appendPromptText(parts, token.text, textBytes)
            else:
                key = referenceKey(token.sourceNodeId, token.sourceHandle)
                text = referenceTexts.get(key)
                if text is None:
                    raise ApiError(422, "invalidReference", "提示词引用必须属于当前有输出的来源")
                textBytes = appendPromptText(parts, text, textBytes)
                usedReferences.add(key)

    # 保留“已连接即参与”的规则；未插入编辑区的来源按素材顺序追加一次。
    for key in referenceOrder:
        if key not in usedReferences:
            if parts:
                textBytes = appendPromptText(parts, "\n\n", textBytes)
            textBytes = appendPromptText(parts, referenceTexts[key], textBytes)
    finalPrompt = "".join(parts)
    if not finalPrompt.strip():
        raise ApiError(422, "validationFailed", "提示词不能为空")

    return PromptContent(derivePrompt(promptModel, referenceOrder), finalPrompt, orderedDocuments, orderedImages, versions)
