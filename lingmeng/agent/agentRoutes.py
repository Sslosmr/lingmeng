"""A1 数据库对话接口；项目身份在每个入口校验。"""

import asyncio
import shutil
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.datastructures import UploadFile
from sqlalchemy import select

from lingmeng.agent.agentSchemas import AgentConversationInput, AgentResumeInput, AgentSendInput
from lingmeng.agent.agentService import AgentService
from lingmeng.agent.agentSkills import skillCatalog
from lingmeng.agent.agentTeams import teamCatalog
from lingmeng.routes import success
from lingmeng.routes import committed
from lingmeng.agent.agentInputs import uploadText
from lingmeng.agent.agentMemory import MemoryCommand, MemoryEntryCommand, MemorySettings, changeProjectMemory, readEntrySource, readProjectMemory, setMemoryEnabled
from lingmeng.apiErrors import ApiError, required
from lingmeng.models import agentAttachments
from lingmeng.nodes.director3dModel import DirectorModelRequest, completeDirectorTurn


router = APIRouter(prefix="/api/v2")


def getAgentService(request: Request) -> AgentService:
    return request.app.state.agent


AgentDependency = Annotated[AgentService, Depends(getAgentService)]


@router.get("/projects/{projectId}/agentMemory")
def readMemory(projectId: UUID, request: Request, response: Response) -> dict:
    memory = readProjectMemory(request.app.state.database, request.app.state.config.dataDirectory, projectId)
    response.headers["Cache-Control"] = "no-store"
    return success({"memory": memory})


@router.put("/projects/{projectId}/agentMemory")
def saveMemory(projectId: UUID, body: MemoryCommand, request: Request) -> JSONResponse:
    return committed(changeProjectMemory(request.app.state.commands, request.app.state.config.dataDirectory, projectId, body))


@router.put("/projects/{projectId}/agentMemory/entries")
def updateEntry(projectId: UUID, body: MemoryEntryCommand, request: Request) -> JSONResponse:
    return committed(changeProjectMemory(request.app.state.commands, request.app.state.config.dataDirectory, projectId, body))


@router.get("/projects/{projectId}/agentMemory/entries/{memoryId}/source")
def entrySource(projectId: UUID, memoryId: UUID, request: Request, response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    return success({"source": readEntrySource(request.app.state.database, request.app.state.config.dataDirectory, projectId, memoryId)})


@router.put("/projects/{projectId}/agentMemory/settings")
def saveMemorySettings(projectId: UUID, body: MemorySettings, request: Request) -> JSONResponse:
    return committed(setMemoryEnabled(request.app.state.commands, projectId, body))


@router.get("/agentCapabilities")
def capabilities(request: Request) -> dict:
    config = request.app.state.config
    return success({
        "images": config.agentSupportsImages, "imageFormats": ["image/png", "image/jpeg", "image/webp"],
        "videos": config.agentSupportsImages and bool(config.agentFfmpegPath or shutil.which("ffmpeg")) and bool(config.mediaProbePath or shutil.which("ffprobe")),
        "videoFormats": ["video/mp4", "video/webm"], "maxVideoBytes": 104857600,
        "maxVideoFrames": 4, "maxRunVideoFrames": 24,
        "textFormats": ["txt", "md"], "maxAttachments": 8, "maxMentions": 20,
        "maxImages": 4, "maxTextBytes": 1048576,
        "imageMaxDimension": config.agentImageMaxDimension,
        "skills": skillCatalog(), "teams": teamCatalog,
    })


@router.post("/canvases/{canvasId}/nodes/{nodeId}/directorModel")
async def directorModel(canvasId: UUID, nodeId: UUID, body: DirectorModelRequest, agent: AgentDependency) -> dict:
    return success(await completeDirectorTurn(agent, canvasId, nodeId, body))


@router.post("/projects/{projectId}/agentAttachments")
async def uploadAttachment(projectId: UUID, request: Request, agent: AgentDependency):
    await asyncio.to_thread(agent.actions.canvas.requireProject, projectId)
    if not request.headers.get("content-type", "").startswith("multipart/form-data"):
        raise ApiError(415, "unsupportedMediaType", "附件须使用 multipart/form-data")
    async with request.form(max_files=1, max_fields=1, max_part_size=1024) as form:
        if set(form.keys()) != {"file", "requestId"} or len(form.multi_items()) != 2:
            raise ApiError(422, "validationFailed", "附件须且仅须包含 file 和 requestId")
        file = form["file"]
        requestValue = form["requestId"]
        if not isinstance(file, UploadFile) or not isinstance(requestValue, str):
            raise ApiError(422, "validationFailed", "附件或请求身份无效")
        try:
            requestId = UUID(requestValue)
        except ValueError:
            raise ApiError(422, "validationFailed", "requestId 必须为 UUID") from None
        raw = await file.read(1048577)
        result = await asyncio.to_thread(uploadText, agent.actions.canvas.commands, projectId, requestId, file.filename or "", raw)
        return committed(result)


@router.get("/projects/{projectId}/agentAttachments/{attachmentId}")
def readAttachment(projectId: UUID, attachmentId: UUID, request: Request) -> dict:
    with request.app.state.database.connect() as connection:
        row = required(connection.execute(select(agentAttachments).where(
            agentAttachments.c.id == attachmentId, agentAttachments.c.projectId == projectId,
        )).mappings().first())
        return success({"content": row["content"], "name": row["name"], "sha256": row["sha256"]})


@router.post("/projects/{projectId}/agentConversations")
def createConversation(projectId: UUID, body: AgentConversationInput, agent: AgentDependency) -> dict:
    return success({"conversation": agent.createConversation(projectId, body.conversationId)})


@router.get("/projects/{projectId}/agentConversations")
def listConversations(projectId: UUID, agent: AgentDependency) -> dict:
    return success({"conversations": agent.listConversations(projectId)})


@router.get("/projects/{projectId}/agentConversations/{conversationId}")
def readConversation(projectId: UUID, conversationId: UUID, agent: AgentDependency) -> dict:
    return success(agent.readConversation(projectId, conversationId))


@router.post("/projects/{projectId}/agentConversations/{conversationId}/runs")
async def send(projectId: UUID, conversationId: UUID, body: AgentSendInput, agent: AgentDependency) -> dict:
    return success({"run": await agent.send(projectId, conversationId, body)})


@router.get("/projects/{projectId}/agentRuns/{runId}")
def readRun(projectId: UUID, runId: UUID, agent: AgentDependency) -> dict:
    return success({"run": agent.readRun(projectId, runId)})


@router.get("/projects/{projectId}/agentRuns/{runId}/sessionFile")
async def readChildSessionFile(projectId: UUID, runId: UUID, agent: AgentDependency) -> Response:
    run = await asyncio.to_thread(agent.loadRun, projectId, runId)
    if not run["parentRunId"]:
        raise ApiError(404, "resourceNotFound", "子会话不存在")
    return Response(await agent.childSessionFile(run), media_type="application/x-ndjson",
                    headers={"Content-Disposition": f'attachment; filename="{run["conversationId"]}.jsonl"', "Cache-Control": "no-store"})


@router.post("/projects/{projectId}/agentRuns/{runId}/resume")
async def resume(projectId: UUID, runId: UUID, body: AgentResumeInput, agent: AgentDependency) -> dict:
    return success({"run": await agent.resume(projectId, runId, body)})


@router.post("/projects/{projectId}/agentRuns/{runId}/stop")
async def stop(projectId: UUID, runId: UUID, agent: AgentDependency) -> dict:
    return success({"run": await agent.stop(projectId, runId)})


@router.get("/projects/{projectId}/agentRuns/{runId}/events")
async def events(projectId: UUID, runId: UUID, agent: AgentDependency) -> StreamingResponse:
    await asyncio.to_thread(agent.readRun, projectId, runId)
    return StreamingResponse(agent.events(projectId, runId), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
