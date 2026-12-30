"""HTTP 接口层：解析请求、调用业务函数、包装响应。

@router.get/post/... 将下面的函数注册为对应接口。
body 的 Pydantic 类型负责字段校验；版本冲突和项目边界仍由业务函数检查。
"""

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from sqlalchemy import select
from starlette.datastructures import UploadFile

from lingmeng.canvas.assetUpload import createUploadedAsset
from lingmeng.apiErrors import ApiError, required
from lingmeng.canvas.canvas import CanvasService
from lingmeng.generation.generation import GenerationMediaType, GenerationService
from lingmeng.models import assets, generationJobs
from lingmeng.schemas import (
    CanvasCommand, CreateInput, DocumentCommand, GenerationInput,
    JobCommand, RedispatchCommand, ResolveCommand, safeInteger,
)


router = APIRouter(prefix="/api/v2")


def getCanvasService(request: Request) -> CanvasService:
    return request.app.state.canvas


def getGenerationService(request: Request) -> GenerationService:
    return request.app.state.generation


# Depends 让 FastAPI 提供已创建的服务，函数参数保留准确类型，编辑器可直接跳转。
CanvasDependency = Annotated[CanvasService, Depends(getCanvasService)]
GenerationDependency = Annotated[GenerationService, Depends(getGenerationService)]


def success(data: dict) -> dict:
    return {"code": 200, "data": data, "message": "成功"}


def committed(result: tuple[int, dict]) -> JSONResponse:
    # 业务函数返回 (HTTP 状态, 响应体)，不能只设置 JSON 中的 code。
    status, body = result
    return JSONResponse(status_code=status, content=body)


@router.post("/projects")
def addProject(body: CreateInput, canvas: CanvasDependency) -> JSONResponse:
    return committed(canvas.createProject(body))


@router.get("/projects")
def listProjects(canvas: CanvasDependency) -> dict:
    return success({"projects": canvas.listProjects()})


@router.post("/projects/{projectId}/canvases")
def addCanvas(projectId: UUID, body: CreateInput, canvas: CanvasDependency) -> JSONResponse:
    return committed(canvas.createCanvas(projectId, body))


@router.get("/projects/{projectId}/canvases")
def listCanvases(projectId: UUID, canvas: CanvasDependency) -> dict:
    return success({"canvases": canvas.listCanvases(projectId)})


@router.get("/projects/{projectId}/snapshot")
def projectSnapshot(projectId: UUID, canvas: CanvasDependency) -> dict:
    return success(canvas.readSnapshot(projectId=projectId))


@router.get("/canvases/{canvasId}")
def canvasSnapshot(canvasId: UUID, canvas: CanvasDependency) -> dict:
    return success(canvas.readSnapshot(canvasId=canvasId))


@router.post("/canvases/{canvasId}/commands")
def canvasCommand(canvasId: UUID, body: CanvasCommand, canvas: CanvasDependency, request: Request) -> JSONResponse:
    return committed(canvas.submitCommand(canvasId, body, request.app.state.config))


@router.get("/nodeDocuments/{documentId}")
def readDocument(documentId: UUID, canvas: CanvasDependency) -> dict:
    return success({"document": canvas.readDocument(documentId)})


@router.put("/nodeDocuments/{documentId}")
def documentCommand(documentId: UUID, body: DocumentCommand, canvas: CanvasDependency) -> JSONResponse:
    return committed(canvas.changeDocument(documentId, body))


@router.get("/models")
def models(generation: GenerationDependency, mediaType: GenerationMediaType = "image") -> dict:
    return success({"models": generation.listModels(mediaType)})


@router.post("/generationJobs")
def addGeneration(body: GenerationInput, generation: GenerationDependency) -> JSONResponse:
    return committed(generation.createGeneration(body))


@router.get("/generationJobs/{jobId}")
def readGeneration(jobId: UUID, generation: GenerationDependency) -> dict:
    return success(generation.readGeneration(jobId))


@router.get("/generationJobs/{jobId}/archive")
def generationArchive(jobId: UUID, projectId: UUID, request: Request) -> FileResponse:
    with request.app.state.database.connect() as connection:
        value = required(connection.scalar(select(generationJobs.c.providerResult).where(
            generationJobs.c.id == jobId, generationJobs.c.projectId == projectId, generationJobs.c.status == "succeeded",
        )))
    archive = required(value.get("archive"))
    root = (request.app.state.config.dataDirectory / "media").resolve()
    path = (root / archive["storageKey"]).resolve()
    if not path.is_relative_to(root / str(projectId) / str(jobId)) or not path.is_file() or path.stat().st_size != archive["byteSize"]:
        raise ApiError(404, "resourceNotFound", "分轨归档不可用")
    return FileResponse(path, media_type="application/zip", filename=f"flowMusicStems-{jobId}.zip",
                        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})


@router.post("/generationJobs/{jobId}/cancel")
def cancelGeneration(jobId: UUID, body: JobCommand, generation: GenerationDependency) -> JSONResponse:
    return committed(generation.controlJob(jobId, body, "cancel"))


@router.post("/generationJobs/{jobId}/resolve")
def resolveGeneration(jobId: UUID, body: ResolveCommand, generation: GenerationDependency) -> JSONResponse:
    return committed(generation.controlJob(jobId, body, "resolve"))


@router.post("/generationJobs/{jobId}/redispatch")
def redispatchGeneration(jobId: UUID, body: RedispatchCommand, generation: GenerationDependency) -> JSONResponse:
    return committed(generation.controlJob(jobId, body, "redispatch"))


@router.get("/assets/{assetId}/content")
def assetContent(assetId: UUID, projectId: UUID, request: Request) -> FileResponse:
    with request.app.state.database.connect() as connection:
        query = select(assets).where(assets.c.id == assetId, assets.c.projectId == projectId)
        asset = dict(required(connection.execute(query).mappings().first()))

    # 只接受数据库中的存储位置，解析后仍需确认没有越过媒体根目录。
    root = (request.app.state.config.dataDirectory / "media").resolve()
    path = (root / asset["storageKey"]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ApiError(404, "resourceNotFound", "资源不可用")
    return FileResponse(
        path,
        media_type=asset["mimeType"],
        filename=f"{assetId}.{path.suffix.lstrip('.')}",
        content_disposition_type="inline",
        headers={
            "Cache-Control": "private, max-age=31536000, immutable",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/projects/{projectId}/assets")
async def uploadAsset(projectId: UUID, request: Request, canvas: CanvasDependency) -> JSONResponse:

    # 手动解析表单，是为了先检查项目范围，再接收大文件。
    # 若直接把 UploadFile 写成路由参数，框架会在进入本函数前读取表单。
    await asyncio.to_thread(canvas.requireProject, projectId)
    contentType = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if contentType != "multipart/form-data":
        raise ApiError(415, "unsupportedMediaType", "上传须使用 multipart/form-data")
    async with request.form(max_files=1, max_fields=1, max_part_size=1024) as form:
        if set(form.keys()) != {"file", "requestId"} or len(form.multi_items()) != 2:
            raise ApiError(422, "validationFailed", "上传须且仅须包含 file 和 requestId")
        file = form["file"]
        requestValue = form["requestId"]
        if not isinstance(file, UploadFile) or not isinstance(requestValue, str):
            raise ApiError(422, "validationFailed", "上传文件或请求身份无效")
        try:
            requestId = UUID(requestValue)
        except ValueError:
            raise ApiError(422, "validationFailed", "requestId 必须为 UUID") from None
        root = request.app.state.config.dataDirectory / "media"
        # 文件复制、解码和完整短事务都在同一个后台线程执行，不阻塞 HTTP 事件循环。
        result = await asyncio.to_thread(
            createUploadedAsset, canvas.commands, root, projectId, requestId,
            file.file, file.content_type or "", request.app.state.config.mediaProbePath,
        )
        return committed(result)


@router.get("/projects/{projectId}/events")
async def events(projectId: UUID, request: Request, canvas: CanvasDependency, after: str | None = None) -> StreamingResponse:
    if (
        after is None
        or not after.isascii()
        or not after.isdecimal()
        or len(after) > 16
        or int(after) > safeInteger
        or "last-event-id" in request.headers
    ):
        raise ApiError(400, "invalidCursor", "必须仅通过 after 提供非负安全整数游标")

    initialCursor = int(after)
    # 先读取一批，确保无效项目/游标能在发送流式响应头之前返回普通错误。
    # 同步数据库操作放到线程中，不能阻塞异步连接的事件循环。
    initialBatch = await asyncio.to_thread(canvas.readEvents, projectId, initialCursor)

    async def stream() -> AsyncIterator[str]:
        # 每个 SSE 连接独立保存自己的游标和当前批次。
        cursor = initialCursor
        batch = initialBatch
        heartbeat = time.monotonic()
        while not await request.is_disconnected():
            for event in batch:
                eventData = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
                # yield 每次交出一段 SSE 文本，连接保持开启，后续还能继续发送。
                yield f"id: {event['sequence']}\nevent: {event['type']}\ndata: {eventData}\n\n"
                cursor = event["sequence"]
                heartbeat = time.monotonic()
            if not batch:
                if time.monotonic() - heartbeat >= 15:
                    yield ": heartbeat\n\n"
                    heartbeat = time.monotonic()
                await asyncio.sleep(1)
            batch = await asyncio.to_thread(canvas.readEvents, projectId, cursor)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )
