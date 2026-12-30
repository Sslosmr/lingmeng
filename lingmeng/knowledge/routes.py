"""资料 HTTP 接口。上传限定格式与大小，原件内容不作为任意路径使用。"""

import asyncio
from typing import Annotated
from uuid import UUID, uuid5

from fastapi import APIRouter, Depends, Query, Request
from starlette.datastructures import UploadFile

from lingmeng.apiErrors import ApiError
from lingmeng.knowledge.parsing import documentFileLimit
from lingmeng.knowledge.schemas import ConfirmScopeInput, DisableInput, ImportInput, ReindexInput, SearchInput
from lingmeng.knowledge.service import KnowledgeService
from lingmeng.routes import committed, success
from lingmeng.schemas import CommandInput


router = APIRouter(prefix="/api/v2/projects/{projectId}/knowledge")


def getKnowledge(request: Request) -> KnowledgeService:
    return request.app.state.knowledge


KnowledgeDependency = Annotated[KnowledgeService, Depends(getKnowledge)]


async def startAcceptedVersion(projectId: UUID, result: tuple[int, dict], request: Request, startKey: str = "firstStart"):
    versionId = UUID(result[1]["data"]["version"]["id"])
    indexer = request.app.state.knowledgeIndexer
    current = await asyncio.to_thread(indexer.service.getVersion, projectId, versionId)
    if current["status"] == "pending":
        try:
            await indexer.start(projectId, versionId, CommandInput(commandId=uuid5(versionId, startKey)), pendingOnly=True)
        except ApiError as error:
            # 原件已受理。执行槽繁忙或目标已改变时由资料列表显示当前状态，不伪装上传失败。
            if error.body["data"]["errorCode"] not in {"knowledgeBusy", "knowledgeObsolete", "knowledgeStateConflict"}:
                raise
    return committed(result)


@router.get("")
def listDocuments(projectId: UUID, service: KnowledgeDependency):
    return success(service.listDocuments(projectId))


@router.get("/sources")
def listSources(projectId: UUID, service: KnowledgeDependency):
    return success(service.listSources(projectId))


async def upload(projectId: UUID, request: Request, service: KnowledgeService, documentId: UUID | None = None):
    if not request.headers.get("content-type", "").startswith("multipart/form-data"):
        raise ApiError(415, "unsupportedMediaType", "资料须使用 multipart/form-data")
    expectedFields = {"file", "requestId", "expectedVersionId"} if documentId else {"file", "requestId"}
    async with request.form(max_files=1, max_fields=2, max_part_size=1024) as form:
        if set(form.keys()) != expectedFields or len(form.multi_items()) != len(expectedFields):
            raise ApiError(422, "validationFailed", "资料上传字段无效")
        file = form["file"]
        if not isinstance(file, UploadFile):
            raise ApiError(422, "validationFailed", "file 必须为文件")
        try:
            requestId = UUID(str(form["requestId"]))
            expectedVersionId = UUID(str(form["expectedVersionId"])) if documentId else None
        except ValueError:
            raise ApiError(422, "validationFailed", "请求和版本身份须为 UUID") from None
        raw = await file.read(documentFileLimit + 1)
        result = await asyncio.to_thread(service.acceptUpload, projectId, requestId, file.filename or "", raw,
                                         documentId, expectedVersionId)
    return await startAcceptedVersion(projectId, result, request)


@router.post("/documents")
async def uploadDocument(projectId: UUID, request: Request, service: KnowledgeDependency):
    return await upload(projectId, request, service)


@router.post("/documents/{documentId}/versions")
async def replaceDocument(projectId: UUID, documentId: UUID, request: Request, service: KnowledgeDependency):
    return await upload(projectId, request, service, documentId)


@router.post("/import")
async def importDocument(projectId: UUID, body: ImportInput, request: Request, service: KnowledgeDependency):
    result = await asyncio.to_thread(service.importSource, projectId, body)
    return await startAcceptedVersion(projectId, result, request)


@router.post("/documents/{documentId}/disable")
def disableDocument(projectId: UUID, documentId: UUID, body: DisableInput, service: KnowledgeDependency):
    return committed(service.disable(projectId, documentId, body))


@router.post("/documents/{documentId}/reindex")
async def reindexDocument(projectId: UUID, documentId: UUID, body: ReindexInput, request: Request, service: KnowledgeDependency):
    result = await asyncio.to_thread(service.reindex, projectId, documentId, body)
    return await startAcceptedVersion(projectId, result, request)


@router.get("/versions/{versionId}")
def getVersion(projectId: UUID, versionId: UUID, service: KnowledgeDependency):
    return success({"version": service.getVersion(projectId, versionId)})


@router.post("/versions/{versionId}/retry")
async def retryVersion(projectId: UUID, versionId: UUID, body: CommandInput, request: Request):
    return committed(await request.app.state.knowledgeIndexer.start(projectId, versionId, body))


@router.post("/versions/{versionId}/cancel")
async def cancelVersion(projectId: UUID, versionId: UUID, body: CommandInput, request: Request):
    return committed(await request.app.state.knowledgeIndexer.cancel(projectId, versionId, body))


@router.post("/versions/{versionId}/confirmScope")
async def confirmScope(projectId: UUID, versionId: UUID, body: ConfirmScopeInput, request: Request, service: KnowledgeDependency):
    result = await asyncio.to_thread(service.confirmScope, projectId, versionId, body)
    return await startAcceptedVersion(projectId, result, request, "confirmedStart")


@router.post("/search")
async def search(projectId: UUID, body: SearchInput, request: Request):
    return success(await request.app.state.knowledgeRetrieval.search(projectId, body))


@router.get("/searches/{retrievalId}")
def getSearch(projectId: UUID, retrievalId: UUID, request: Request):
    return success(request.app.state.knowledgeRetrieval.getSearch(projectId, retrievalId))


@router.get("/searches/{retrievalId}/evidence/{evidenceId}")
def getEvidence(projectId: UUID, retrievalId: UUID, evidenceId: UUID, request: Request):
    return success(request.app.state.knowledgeRetrieval.getEvidence(projectId, retrievalId, evidenceId))


@router.get("/versions/{versionId}/content")
def readContent(projectId: UUID, versionId: UUID, service: KnowledgeDependency,
                offset: Annotated[int, Query(ge=0)] = 0, limit: Annotated[int, Query(ge=1, le=8000)] = 8000):
    return success(service.readContent(projectId, versionId, offset, limit))
