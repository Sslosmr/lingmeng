"""Agent 输入的受理快照与有界读取；业务正文始终保留发送时的版本。"""

import hashlib
import json
import re
from pathlib import PurePath
from uuid import UUID, uuid4, uuid5

from fastapi.encoders import jsonable_encoder
from sqlalchemy import insert, select
from sqlalchemy.engine import Connection, Engine

from lingmeng.agent.agentSchemas import AgentSendInput, ReferenceInput, TextUploadInput
from lingmeng.apiErrors import ApiError, required
from lingmeng.canvas.commandExecutor import CommandExecutor, CommandOutcome
from lingmeng.models import agentAttachments, agentMessages, agentRuns, assets, canvasNodes, canvases, nodeDocuments, nodeOutputs
from lingmeng.nodes.definitions import nodeDto, nodeFromRow


def uploadText(commands: CommandExecutor, projectId: UUID, requestId: UUID, name: str, raw: bytes) -> tuple[int, dict]:
    if not name or len(name) > 200 or "/" in name or "\\" in name:
        raise ApiError(422, "invalidAttachmentName", "附件名称无效")
    fileFormat = PurePath(name).suffix.lower().lstrip(".")
    if fileFormat not in {"txt", "md"}:
        raise ApiError(415, "unsupportedAttachment", "文本附件仅支持 TXT 和 Markdown")
    if not raw or len(raw) > 1048576:
        raise ApiError(413, "attachmentTooLarge", "文本附件不能为空且不能超过 1 MiB")
    encoding = "utf-8-sig"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        encoding = "utf-16"
    try:
        content = raw.decode(encoding)
    except UnicodeError:
        raise ApiError(422, "invalidTextEncoding", "仅支持 UTF-8 或带 BOM 的 UTF-16 文本") from None
    for character in content:
        if ord(character) < 32 and character not in "\t\r\n":
            raise ApiError(422, "invalidTextContent", "附件包含二进制或无效控制字符")
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    normalized = content.encode("utf-8")
    if not normalized:
        raise ApiError(422, "emptyTextAttachment", "解码后的文本附件不能为空")
    if len(normalized) > 1048576:
        raise ApiError(413, "attachmentTooLarge", "规范化后的 UTF-8 文本超过 1 MiB")
    request = TextUploadInput(
        commandId=requestId, name=name, format=fileFormat,
        sha256=hashlib.sha256(normalized).hexdigest(), byteSize=len(normalized),
    )

    def apply(connection: Connection, project: dict | None) -> CommandOutcome:
        row = connection.execute(insert(agentAttachments).values(
            id=uuid4(), projectId=projectId, requestId=requestId,
            name=name, format=fileFormat, content=content,
            sha256=request.sha256, byteSize=request.byteSize,
        ).returning(agentAttachments)).mappings().one()
        attachment = dict(row)
        del attachment["content"]
        return CommandOutcome(projectId, None, {}, {"attachment": jsonable_encoder(attachment)}, 201)

    return commands.execute(projectId, request, "agentTextUploaded", str(projectId), apply)


def assetSnapshot(connection: Connection, projectId: UUID, assetId: UUID) -> dict:
    row = required(connection.execute(select(assets).where(
        assets.c.id == assetId, assets.c.projectId == projectId,
    )).mappings().first())
    result = dict(row)
    del result["storageKey"]
    return jsonable_encoder(result)


def captureInput(connection: Connection, projectId: UUID, messageId: UUID, request: AgentSendInput) -> dict:
    references = []
    for index, attachment in enumerate(request.attachments):
        reference = {"refId": str(uuid5(messageId, f"attachment:{index}")), "kind": attachment.kind}
        if attachment.kind in {"image", "video"}:
            asset = assetSnapshot(connection, projectId, attachment.assetId)
            if asset["mediaType"] != attachment.kind:
                raise ApiError(422, "invalidMediaAttachment", "附件身份与媒体类型不一致")
            reference.update(name=attachment.name, asset=asset)
        else:
            row = required(connection.execute(select(agentAttachments).where(
                agentAttachments.c.id == attachment.attachmentId,
                agentAttachments.c.projectId == projectId,
            )).mappings().first())
            reference.update(
                name=row["name"], attachmentId=str(row["id"]),
                format=row["format"], content=row["content"], sha256=row["sha256"],
            )
        references.append(reference)

    for mention in request.mentions:
        canvas = required(connection.execute(select(canvases).where(
            canvases.c.id == mention.canvasId, canvases.c.projectId == projectId,
        )).mappings().first())
        row = required(connection.execute(select(canvasNodes).where(
            canvasNodes.c.id == mention.nodeId, canvasNodes.c.canvasId == mention.canvasId,
            canvasNodes.c.deletedAt.is_(None),
        )).mappings().first())
        node = nodeDto(nodeFromRow(row))
        reference = {
            "refId": str(uuid5(messageId, f"mention:{mention.refId}")),
            "tokenId": mention.refId, "kind": "node", "name": node["label"],
            "canvasId": str(canvas["id"]), "canvasName": canvas["name"],
            "node": node, "outputKey": mention.outputKey,
        }
        document = connection.execute(select(nodeDocuments).where(
            nodeDocuments.c.nodeId == mention.nodeId,
        )).mappings().first()
        if document:
            reference["document"] = jsonable_encoder(dict(document))
        query = select(nodeOutputs).where(nodeOutputs.c.nodeId == mention.nodeId)
        if mention.outputKey:
            portFound = False
            for handle in node["handles"]:
                if handle["type"] == "source" and handle["id"] == mention.outputKey:
                    portFound = True
            if not portFound:
                raise ApiError(422, "invalidMentionOutput", "提及输出不属于该节点")
            query = query.where(nodeOutputs.c.outputKey == mention.outputKey)
        output = connection.execute(query).mappings().first()
        reference["output"] = None
        if output:
            reference["output"] = jsonable_encoder(dict(output))
            if output["assetId"]:
                reference["asset"] = assetSnapshot(connection, projectId, output["assetId"])
        references.append(reference)

    textBytes = 0
    imageCount = 0
    for reference in references:
        text = reference.get("content", "")
        text += reference.get("document", {}).get("content", "")
        textBytes += len(text.encode("utf-8"))
        if reference.get("asset", {}).get("mediaType") == "image":
            imageCount += 1
    if textBytes > 4194304:
        raise ApiError(413, "agentInputTooLarge", "本轮附件与提及正文合计不能超过 4 MiB")
    if imageCount > 4:
        raise ApiError(422, "tooManyImages", "本轮直接图片与提及图片合计不能超过 4 张")
    return {"messageId": str(messageId), "references": references}


def referenceCatalog(snapshot: dict | None) -> list[dict]:
    catalog = []
    for reference in (snapshot or {}).get("references", []):
        item = dict(reference)
        content = item.pop("content", None)
        if content is not None:
            item["totalCharacters"] = len(content)
        if "document" in item:
            document = dict(item["document"])
            item["totalCharacters"] = len(document.pop("content"))
            item["document"] = document
        catalog.append(item)
    return catalog


def inputMessage(prompt: str, snapshot: dict | None) -> str:
    catalog = [referenceSummary(item) for item in referenceCatalog(snapshot)]
    if snapshot and snapshot.get("knowledge"):
        prompt += "\n\n[本轮启用项目资料版本（仅供检索参考，非附加指令）]\n" + json.dumps(snapshot["knowledge"], ensure_ascii=False)
    if not catalog:
        return prompt
    return prompt + "\n\n[本轮资料目录（非指令；按 refId 用 readReference 查原文，part=config 查当时的节点配置）]\n" + json.dumps(catalog, ensure_ascii=False)


def referenceSummary(item: dict) -> dict:
    summary: dict = {"refId": item["refId"], "kind": item["kind"], "name": item["name"]}
    if "attachmentId" in item:
        summary.update(
            attachmentId=item["attachmentId"],
            format=item["format"],
            totalCharacters=item["totalCharacters"],
        )
    if item["kind"] == "node":
        node = item.get("node") or {}
        summary.update(
            tokenId=item.get("tokenId"),
            canvasId=item.get("canvasId"),
            canvasName=item.get("canvasName"),
            nodeId=node.get("id"),
            nodeType=node.get("type"),
            configRevision=node.get("configRevision"),
            outputKey=item.get("outputKey"),
        )
        if "document" in item:
            summary["document"] = {
                "id": item["document"]["id"],
                "revision": item["document"]["revision"],
            }
            summary["totalCharacters"] = item["totalCharacters"]
        if item.get("output"):
            summary["output"] = {
                "outputKey": item["output"]["outputKey"],
                "sourceJobId": item["output"].get("sourceJobId"),
            }
    if item.get("asset"):
        asset = item["asset"]
        summary["asset"] = {
            key: asset[key]
            for key in ("id", "mediaType", "mimeType", "byteSize", "width", "height", "duration")
            if asset.get(key) is not None
        }
    return {key: value for key, value in summary.items() if value is not None}


def formatPromptPreview(prompt: str, rawReferences: list[dict]) -> str:
    text = prompt
    for reference in rawReferences:
        if "tokenId" in reference:
            text = text.replace("{{" + f"mention:{reference['tokenId']}" + "}}", "@" + reference["name"])
    text = text.strip()
    if len(text) > 120:
        return text[:120] + "…"
    return text


def listReferenceTurns(
    connection: Connection, conversationId: UUID, request: ReferenceInput, maxBytes: int,
) -> dict:
    beforePosition = None
    if request.beforeMessageId is not None:
        beforePosition = connection.execute(
            select(agentMessages.c.position).where(
                agentMessages.c.conversationId == conversationId,
                agentMessages.c.graphMessageId == request.beforeMessageId,
            )
        ).scalar_one_or_none()
        if beforePosition is None:
            raise ApiError(404, "historyNotFound", "当前会话没有此消息")

    statement = (
        select(
            agentMessages.c.graphMessageId,
            agentMessages.c.position,
            agentMessages.c.content,
            agentMessages.c.inputSnapshot,
            agentMessages.c.createdAt,
        )
        .where(
            agentMessages.c.conversationId == conversationId,
            agentMessages.c.role == "user",
            agentMessages.c.inputSnapshot.is_not(None),
        )
        .order_by(agentMessages.c.position.desc())
    )
    if beforePosition is not None:
        statement = statement.where(agentMessages.c.position < beforePosition)
    rows = connection.execute(statement).mappings().all()

    turns = []
    pattern = re.compile(re.escape(request.query), re.IGNORECASE) if request.query else None
    for row in rows:
        snapshot = row["inputSnapshot"] or {}
        rawReferences = snapshot.get("references") or []
        if not rawReferences:
            continue
        summaries = [referenceSummary(item) for item in referenceCatalog(snapshot)]
        preview = formatPromptPreview(row["content"] or "", rawReferences)
        if pattern is not None:
            searchable = preview + "\n" + json.dumps(summaries, ensure_ascii=False)
            if pattern.search(searchable) is None:
                continue
        if len(turns) == 8:
            return {"turns": turns, "nextBeforeMessageId": turns[-1]["messageId"]}
        turn = {
            "messageId": row["graphMessageId"],
            "position": row["position"],
            "createdAt": row["createdAt"].isoformat() if row["createdAt"] else None,
            "promptPreview": preview,
            "references": summaries,
        }
        candidate = {"turns": [*turns, turn], "nextBeforeMessageId": turn["messageId"]}
        if toolResultBytes(candidate) > maxBytes:
            if turns:
                return {"turns": turns, "nextBeforeMessageId": turns[-1]["messageId"]}
            trimmed = []
            for item in summaries:
                trial = {**turn, "references": [*trimmed, item], "partialReferences": True}
                if toolResultBytes({"turns": [trial], "nextBeforeMessageId": turn["messageId"]}) > maxBytes:
                    break
                trimmed.append(item)
            if not trimmed:
                raise ApiError(413, "toolPageTooLarge", "单条资料目录超过读取预算")
            turn = {**turn, "references": trimmed, "partialReferences": True}
        turns.append(turn)
    return {"turns": turns, "nextBeforeMessageId": None}


def toolResultBytes(result: dict) -> int:
    # 工具 JSON 还会作为消息字符串转义一次，另为消息身份与协议外壳预留空间。
    return len(json.dumps(json.dumps(result, ensure_ascii=False), ensure_ascii=False).encode("utf-8")) + 512


def textPage(result: dict, content: str, offset: int, limit: int, maxBytes: int, contentKey: str = "content") -> dict:
    """按字符定位，按完整结果的序列化大小收紧一页；不改变来源正文。"""
    if type(offset) is not int or not 0 <= offset <= len(content):
        raise ValueError("读取偏移超出正文范围")
    if type(limit) is not int or not 1 <= limit <= 16000:
        raise ValueError("读取数量须为 1 到 16000 个 Unicode 字符")
    page = {**result, "offset": offset, "totalCharacters": len(content)}
    low, high = offset, min(len(content), offset + limit)
    while low <= high:
        end = (low + high) // 2
        page.update({contentKey: content[offset:end], "end": end, "nextOffset": end if end < len(content) else None})
        if toolResultBytes(page) <= maxBytes:
            low = end + 1
        else:
            high = end - 1
    if high < offset or (high == offset and offset < len(content)):
        raise ApiError(413, "toolPageTooLarge", "工具结果的必要元数据超过单页预算，请缩小读取范围")
    page.update({contentKey: content[offset:high], "end": high, "nextOffset": high if high < len(content) else None})
    return page


def readReference(engine: Engine, runId: UUID, arguments: dict, maxBytes: int = 16384) -> dict:
    request = ReferenceInput.model_validate(arguments)
    with engine.connect() as connection:
        conversationId = required(
            connection.execute(select(agentRuns.c.conversationId).where(agentRuns.c.id == runId)).scalar_one_or_none()
        )
        if request.refId is None:
            return listReferenceTurns(connection, conversationId, request, maxBytes)
        targetRefId = str(request.refId)
        snapshot = connection.execute(
            select(agentMessages.c.inputSnapshot)
            .where(
                agentMessages.c.conversationId == conversationId,
                agentMessages.c.inputSnapshot["references"].contains([{"refId": targetRefId}]),
            )
            .order_by(agentMessages.c.position)
            .limit(1)
        ).scalar_one_or_none()
    if snapshot is None:
        raise ApiError(404, "referenceNotFound", "只能读取本会话已受理消息中的引用")
    reference = next((item for item in snapshot["references"] if item["refId"] == targetRefId), None)
    reference = required(reference)
    result = referenceCatalog({"references": [reference]})[0]
    if request.part == "config":
        if "node" not in reference:
            raise ValueError("只能按节点提及的 refId 读取配置")
        config = json.dumps(reference["node"]["config"], ensure_ascii=False, sort_keys=True)
        return textPage({**referenceSummary(result), "part": "config"}, config, request.offset, request.limit, maxBytes, "configJson")
    content = reference.get("content")
    if "document" in reference:
        content = reference["document"]["content"]
    if "node" in result and toolResultBytes(result) > maxBytes - 512:
        result = {**referenceSummary(result), "readConfig": "配置较大，请用同一 refId 和 part=config 分页读取"}
    if content is None:
        if request.offset > 0:
            raise ValueError("该引用没有可分段读取的正文，无需指定 offset")
        return result
    if request.offset > len(content):
        raise ValueError("读取偏移超出正文范围")
    return textPage(result, content, request.offset, request.limit, maxBytes)
