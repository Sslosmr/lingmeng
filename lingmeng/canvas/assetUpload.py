"""素材上传：文件校验和发布在事务外，资源、回执和事件在事务内提交。"""

import hashlib
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import BinaryIO
from uuid import UUID, uuid4

from fastapi.encoders import jsonable_encoder
from sqlalchemy import insert
from sqlalchemy.engine import Connection

from lingmeng.apiErrors import ApiError
from lingmeng.canvas.commandExecutor import CommandExecutor, CommandOutcome
from lingmeng.media.media import MediaError, inspectImage
from lingmeng.media.mediaInspection import canonicalMime, inspectAudioVideo, mediaFormats
from lingmeng.models import assets
from lingmeng.schemas import AssetUpload, MediaAssetUpload


def saveUpload(
    root: Path, projectId: UUID, source: BinaryIO, declaredMime: str, probePath: Path | None = None,
) -> tuple[UUID, dict]:
    """从 UploadFile 的暂存文件分块复制，业务临时文件与正式文件位于同一磁盘。"""
    declaredMime = canonicalMime(declaredMime)
    isImage = declaredMime in {"image/png", "image/jpeg", "image/webp"}
    if not isImage and declaredMime not in mediaFormats:
        raise ApiError(415, "unsupportedMediaType", "支持 PNG/JPEG/WebP 图片、MP4/WebM 视频和 MP3/WAV/M4A 音频")
    maxBytes = 52428800 if isImage else 104857600

    root = root.resolve()
    directory = (root / str(projectId) / "uploads").resolve()
    if not directory.is_relative_to(root):
        raise ApiError(403, "mediaPathDenied", "素材存储目录越界")
    directory.mkdir(parents=True, exist_ok=True)
    if not directory.resolve().is_relative_to(root):
        raise ApiError(403, "mediaPathDenied", "素材存储目录越界")

    descriptor, name = tempfile.mkstemp(prefix="pending", dir=directory)
    temporary = Path(name)
    try:
        digest = hashlib.sha256()
        byteSize = 0
        source.seek(0)
        # os.fdopen 接管 mkstemp 的文件描述符，with 结束时会自动关闭它。
        with os.fdopen(descriptor, "wb") as destination:
            while True:
                chunk = source.read(65536)
                if not chunk:
                    break
                byteSize += len(chunk)
                if byteSize > maxBytes:
                    raise ApiError(413, "payloadTooLarge", "图片不能超过 50 MiB，音视频不能超过 100 MiB")
                digest.update(chunk)
                destination.write(chunk)
            destination.flush()
            os.fsync(destination.fileno())
        if byteSize == 0:
            raise ApiError(422, "mediaEmpty", "素材不能为空")

        if isImage:
            try:
                extension, mimeType, width, height = inspectImage(temporary)
            except MediaError as error:
                raise ApiError(422, error.result["code"], error.result["message"]) from None
            if mimeType != declaredMime:
                raise ApiError(422, "mediaMimeMismatch", "声明的图片类型与文件实际格式不一致")
            metadata = {"mediaType": "image", "mimeType": mimeType, "width": width, "height": height}
        else:
            info = inspectAudioVideo(temporary, declaredMime, probePath)
            # asdict 把数据类的具名字段转成数据库写入所用的字典。
            metadata = asdict(info)
            extension = metadata.pop("extension")

        assetId = uuid4()
        target = directory / f"{assetId}.{extension}"
        if not target.resolve().is_relative_to(root):
            raise ApiError(403, "mediaPathDenied", "素材存储位置越界")
        # 硬链接一次性发布完整文件；目标已存在会失败，绝不覆盖旧资源。
        os.link(temporary, target)
        return assetId, {
            "storageKey": target.relative_to(root).as_posix(),
            **metadata,
            "byteSize": byteSize,
            "sha256": digest.hexdigest(),
        }
    finally:
        # 这里只清理本次临时文件。正式资源即使事务结果未知也保留，避免误删。
        temporary.unlink(missing_ok=True)


def createUploadedAsset(
    commands: CommandExecutor, root: Path, projectId: UUID, requestId: UUID,
    source: BinaryIO, declaredMime: str, probePath: Path | None = None,
) -> tuple[int, dict]:
    assetId, metadata = saveUpload(root, projectId, source, declaredMime, probePath)
    requestValues = dict(metadata)
    del requestValues["storageKey"]
    if metadata["mediaType"] == "image":
        del requestValues["mediaType"]
        request = AssetUpload(requestId=requestId, **requestValues)
    else:
        request = MediaAssetUpload(requestId=requestId, **requestValues)

    def apply(connection: Connection, project: dict | None) -> CommandOutcome:
        # CommandExecutor 会把它放在统一事务内执行；这里不用自己 commit。
        # **metadata 将字典展开成命名参数，相当于逐个写 mimeType=...、width=...。
        statement = (
            insert(assets)
            .values(id=assetId, projectId=projectId, sourceJobId=None, **metadata)
            .returning(assets)
        )
        asset = connection.execute(statement).mappings().one()
        assetData = jsonable_encoder({
            "id": asset["id"],
            "projectId": projectId,
            "mediaType": asset["mediaType"],
            "sourceJobId": None,
            "mimeType": asset["mimeType"],
            "byteSize": asset["byteSize"],
            "sha256": asset["sha256"],
            "width": asset["width"],
            "height": asset["height"],
            "createdAt": asset["createdAt"],
        })
        if asset["mediaType"] != "image":
            for field in ("duration", "videoCodec", "audioCodec", "sampleRate", "channels"):
                assetData[field] = asset[field]
        response = {"requestId": str(requestId), "asset": assetData}
        return CommandOutcome(
            projectId=projectId, eventType="assetCreated", eventPayload=response,
            responseData=response, httpStatus=201,
        )

    # 文件名不参与请求 hash；同内容的重发即使使用另一个文件名，也返回原资源。
    # ACT: 并发重发可能留下未登记文件，本阶段保留它，后续有明确需求再做垃圾回收。
    return commands.execute(projectId, request, "assetUploaded", str(projectId), apply)
