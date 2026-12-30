"""会话、运行状态、并行委派和手动恢复。"""

import asyncio
import hashlib
import json
import logging
from collections.abc import AsyncIterator
from contextvars import Context
from uuid import UUID, uuid4
from weakref import WeakValueDictionary
from urllib.parse import urlsplit

from fastapi.encoders import jsonable_encoder
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.types import Command
from sqlalchemy import func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as postgresInsert
from sqlalchemy.engine import Engine

from lingmeng.agent.agentGraph import createAgentGraph
from lingmeng.agent.agentActions import AgentActions
from lingmeng.agent.agentChildSessions import acceptChildren, writeChildSession
from lingmeng.agent.agentDelegation import childToolResult, createDelegationGraph
from lingmeng.knowledge.retrieval import KnowledgeRetrieval
from lingmeng.knowledge.citations import collectEvidence, evidenceMarker, messageCitations
from lingmeng.agent.agentPlanning import initialPlanningState, planningDto
from lingmeng.agent.agentSchemas import AgentResumeInput, AgentSendInput
from lingmeng.agent.agentSkills import readSelectedSkill
from lingmeng.agent.agentInputs import captureInput, inputMessage
from lingmeng.agent.agentContext import contextDto
from lingmeng.apiErrors import ApiError, required
from lingmeng.canvas.canvas import CanvasService
from lingmeng.canvas.commandExecutor import readProject
from lingmeng.config import ApiConfig
from lingmeng.generation.generation import GenerationService
from lingmeng.models import agentConversations, agentMessages, agentRuns, canvases, knowledgeDocuments, knowledgeVersions


activeStatuses = {"accepted", "running", "waiting", "paused"}


def runDto(run: dict) -> dict:
    return jsonable_encoder({
        "id": run["id"], "conversationId": run["conversationId"],
        "parentRunId": run.get("parentRunId"),
        "canvasId": run["canvasId"], "status": run["status"],
        "modelCalls": run["modelCalls"], "toolCalls": run["toolCalls"],
        "modelLimit": run["modelLimit"], "toolLimit": run["toolLimit"], "requestedMode": run["requestedMode"],
        "waitId": run["waitId"], "waitQuestion": run["waitQuestion"],
        "waitPayload": run["waitPayload"],
        "planning": run["planning"],
        "context": run["context"],
        "error": run["error"], "createdAt": run["createdAt"],
        "updatedAt": run["updatedAt"],
    })


class AgentService:
    def __init__(self, engine: Engine, canvas: CanvasService, generation: GenerationService, config: ApiConfig, checkpointer: object, knowledge: KnowledgeRetrieval) -> None:
        self.engine = engine
        self.config = config
        self.conversationLocks: WeakValueDictionary[UUID, asyncio.Lock] = WeakValueDictionary()
        self.activeRuns: dict[UUID, asyncio.Task] = {}
        self.stoppingRuns: set[UUID] = set()
        self.subscribers: dict[UUID, set[asyncio.Queue[dict]]] = {}

        model = None
        if config.agentApiKey and config.agentModel:
            modelOptions = {}
            if config.agentBaseUrl and urlsplit(config.agentBaseUrl).hostname == "api.deepseek.com":
                # ChatOpenAI 不保存 DeepSeek 的 reasoning_content；关闭其思考模式以保留完整工具协议。
                modelOptions["extra_body"] = {"thinking": {"type": "disabled"}}
            model = ChatOpenAI(
                model=config.agentModel,
                api_key=config.agentApiKey.get_secret_value(),
                base_url=config.agentBaseUrl,
                timeout=60,
                # 重试由图节点显式计数并保存，避免 SDK 隐藏重试绕过本轮调用额度。
                max_retries=0,
                streaming=True,
                max_tokens=config.agentOutputTokenReserve,
                **modelOptions,
            )
        self.model = model
        self.actions = AgentActions(canvas, generation, config, knowledge)
        self.childGraph = createDelegationGraph(model, self.actions, checkpointer)
        self.graph = createAgentGraph(self.actions, model, checkpointer, self.publish, self.runDelegationBatch)

    def recoverInterruptedRuns(self) -> None:
        # ACT: 只有一个 API 执行进程。重启后不自动接管，用户核实状态再手动继续。
        with self.engine.begin() as connection:
            connection.execute(
                update(agentRuns)
                .where(agentRuns.c.status.in_(["accepted", "running"]))
                .values(status="paused", error="服务进程已重启，请手动继续", updatedAt=func.now())
            )

    def createConversation(self, projectId: UUID, conversationId: UUID) -> dict:
        with self.engine.begin() as connection:
            readProject(connection, projectId)
            connection.execute(
                postgresInsert(agentConversations)
                .values(id=conversationId, projectId=projectId, name="新对话")
                .on_conflict_do_nothing(index_elements=["id"])
            )
            row = required(connection.execute(
                select(agentConversations).where(
                    agentConversations.c.id == conversationId,
                    agentConversations.c.projectId == projectId,
                )
            ).mappings().first())
            return jsonable_encoder(dict(row))

    def listConversations(self, projectId: UUID) -> list[dict]:
        with self.engine.connect() as connection:
            readProject(connection, projectId)
            rows = connection.execute(
                select(agentConversations)
                .where(agentConversations.c.projectId == projectId)
                .where(~select(agentRuns.c.id).where(
                    agentRuns.c.conversationId == agentConversations.c.id, agentRuns.c.parentRunId.is_not(None),
                ).exists())
                .order_by(agentConversations.c.updatedAt.desc(), agentConversations.c.id.desc())
            ).mappings()
            return [jsonable_encoder(dict(row)) for row in rows]

    def readConversation(self, projectId: UUID, conversationId: UUID) -> dict:
        with self.engine.connect() as connection:
            conversation = required(connection.execute(
                select(agentConversations).where(
                    agentConversations.c.id == conversationId,
                    agentConversations.c.projectId == projectId,
                )
            ).mappings().first())
            messages = connection.execute(
                select(agentMessages)
                .where(agentMessages.c.conversationId == conversationId)
                .order_by(agentMessages.c.position)
            ).mappings()
            run = connection.execute(
                select(agentRuns)
                .where(agentRuns.c.conversationId == conversationId)
                .order_by(agentRuns.c.createdAt.desc(), agentRuns.c.id.desc())
                .limit(1)
            ).mappings().first()
            parentConversationId = None
            children = []
            if run is not None and run["parentRunId"]:
                parentConversationId = connection.execute(
                    select(agentRuns.c.conversationId).where(agentRuns.c.id == run["parentRunId"])
                ).scalar_one()
            elif run is not None:
                children = self.childRuns(connection, conversationId)
            return {
                "conversation": jsonable_encoder(dict(conversation)),
                "messages": [jsonable_encoder(dict(message)) for message in messages],
                "run": runDto(dict(run)) if run else None,
                "parentConversationId": jsonable_encoder(parentConversationId),
                "children": jsonable_encoder(children),
            }

    def childRuns(self, connection, conversationId: UUID) -> list[dict]:
        parent = agentRuns.alias("parentRun")
        return [dict(row) for row in connection.execute(
            select(agentRuns.c.id, agentRuns.c.conversationId, agentRuns.c.parentRunId,
                   agentRuns.c.status, agentRuns.c.error, agentRuns.c.prompt.label("name"))
            .join_from(agentRuns, parent, agentRuns.c.parentRunId == parent.c.id)
            .where(parent.c.conversationId == conversationId)
            .order_by(parent.c.createdAt.desc(), agentRuns.c.createdAt, agentRuns.c.id)
        ).mappings()]

    def readRun(self, projectId: UUID, runId: UUID) -> dict:
        return runDto(self.loadRun(projectId, runId))

    def loadRun(self, projectId: UUID, runId: UUID) -> dict:
        with self.engine.connect() as connection:
            row = required(connection.execute(
                select(agentRuns)
                .join(agentConversations, agentConversations.c.id == agentRuns.c.conversationId)
                .where(agentRuns.c.id == runId, agentConversations.c.projectId == projectId)
            ).mappings().first())
            return {**row, "projectId": projectId}

    def acceptRun(self, projectId: UUID, conversationId: UUID, request: AgentSendInput) -> tuple[dict, bool]:
        requestBody = {
            "canvasId": str(request.canvasId), "prompt": request.prompt,
            "modelLimit": request.modelLimit, "toolLimit": request.toolLimit,
        }
        # 自动是旧接口的隐含模式，沿用旧请求身份格式。
        if request.mode != "auto":
            requestBody["mode"] = request.mode
        if request.team:
            requestBody["team"] = request.team
        if request.attachments:
            requestBody["attachments"] = [item.model_dump(mode="json") for item in request.attachments]
        if request.mentions:
            requestBody["mentions"] = [item.model_dump(mode="json") for item in request.mentions]
        requestHash = hashlib.sha256(json.dumps(requestBody, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        with self.engine.begin() as connection:
            conversation = required(connection.execute(
                select(agentConversations)
                .where(agentConversations.c.id == conversationId, agentConversations.c.projectId == projectId)
                .with_for_update()
            ).mappings().first())
            if connection.execute(select(agentRuns.c.id).where(
                agentRuns.c.conversationId == conversationId, agentRuns.c.parentRunId.is_not(None),
            ).limit(1)).first():
                raise ApiError(409, "childConversationReadOnly", "子会话由父任务推进，请在主对话中操作")
            old = connection.execute(
                select(agentRuns).where(
                    agentRuns.c.conversationId == conversationId,
                    agentRuns.c.requestId == request.requestId,
                )
            ).mappings().first()
            if old:
                if old["requestHash"] != requestHash and request.mode == "auto":
                    legacyBody = dict(requestBody)
                    for field, default in (("modelLimit", 20), ("toolLimit", 40)):
                        if field not in request.model_fields_set:
                            legacyBody[field] = default
                    requestHash = hashlib.sha256(json.dumps(legacyBody, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                if old["requestHash"] != requestHash:
                    raise ApiError(409, "requestIdConflict", "同一请求身份不能更换内容")
                return dict(old), False
            if not self.config.agentApiKey or not self.config.agentModel:
                raise ApiError(503, "agentModelUnavailable", "请先配置 Agent 模型与密钥")
            active = connection.execute(
                select(agentRuns.c.id).where(
                    agentRuns.c.conversationId == conversationId,
                    agentRuns.c.status.in_(activeStatuses),
                ).limit(1)
            ).first()
            if active:
                raise ApiError(409, "runActive", "请先完成或停止当前会话的任务")
            canvas = connection.execute(
                select(canvases.c.id).where(
                    canvases.c.id == request.canvasId,
                    canvases.c.projectId == projectId,
                )
            ).first()
            required(canvas)

            runId = uuid4()
            userMessageId = uuid4()
            # 与画布/任务写入使用同一项目锁，所有引用来自同一个受理视图。
            project = readProject(connection, projectId, lock=True)
            inputSnapshot = captureInput(connection, projectId, userMessageId, request)
            if request.team:
                inputSnapshot["team"] = request.team
            selectedSkill = readSelectedSkill(request.prompt)
            if selectedSkill:
                inputSnapshot["selectedSkill"] = selectedSkill
            if project["knowledgeRevision"]:
                published = connection.execute(
                    select(knowledgeDocuments.c.id, knowledgeVersions.c.name, knowledgeVersions.c.versionNumber)
                    .join(knowledgeVersions, knowledgeVersions.c.id == knowledgeDocuments.c.activeVersionId)
                    .where(knowledgeDocuments.c.projectId == projectId, knowledgeDocuments.c.disabledAt.is_(None))
                    .order_by(knowledgeVersions.c.versionNumber.desc(), knowledgeDocuments.c.id)
                    .limit(17)
                ).all()
                inputSnapshot["knowledge"] = {
                    "knowledgeRevision": project["knowledgeRevision"], "partial": len(published) > 16,
                    "documents": [{"documentId": str(identity), "title": title, "versionNumber": version}
                                  for identity, title, version in published[:16]],
                }
            for reference in inputSnapshot["references"]:
                if reference.get("asset", {}).get("mediaType") == "image" and not self.config.agentSupportsImages:
                    raise ApiError(422, "visionUnavailable", "当前 Agent 未启用图片输入能力，草稿和上传附件可保留后重试")
            nextPosition = connection.execute(
                select(func.count()).select_from(agentMessages)
                .where(agentMessages.c.conversationId == conversationId)
            ).scalar_one()
            row = connection.execute(
                insert(agentRuns).values(
                    id=runId, conversationId=conversationId, requestId=request.requestId,
                    requestHash=requestHash, canvasId=request.canvasId,
                    prompt=request.prompt, status="running",
                    modelLimit=request.modelLimit, toolLimit=request.toolLimit, requestedMode=request.mode,
                    planning=planningDto(initialPlanningState(request.mode, request.team), "running") if request.team else None,
                ).returning(agentRuns)
            ).mappings().one()
            connection.execute(insert(agentMessages).values(
                id=userMessageId, conversationId=conversationId, runId=runId,
                graphMessageId=str(userMessageId), position=nextPosition,
                role="user", content=request.prompt, inputSnapshot=inputSnapshot,
            ))
            name = conversation["name"]
            if name == "新对话":
                name = request.prompt.strip()
                for reference in inputSnapshot["references"]:
                    if "tokenId" in reference:
                        name = name.replace("{{mention:" + reference["tokenId"] + "}}", "@" + reference["name"])
                name = name[:80]
                if not name:
                    name = inputSnapshot["references"][0]["name"][:80]
            connection.execute(
                update(agentConversations)
                .where(agentConversations.c.id == conversationId)
                .values(name=name, updatedAt=func.now())
            )
            return {**row, "projectId": projectId}, True

    async def send(self, projectId: UUID, conversationId: UUID, request: AgentSendInput) -> dict:
        async with self.conversationLocks.setdefault(conversationId, asyncio.Lock()):
            admission = asyncio.create_task(asyncio.to_thread(self.acceptRun, projectId, conversationId, request))
            try:
                run, created = await asyncio.shield(admission)
            except asyncio.CancelledError:
                # HTTP 中断时，已经受理的任务仍要启动。
                result = (await asyncio.gather(admission, return_exceptions=True))[0]
                if isinstance(result, tuple) and result[1]:
                    self.start(result[0], None, initialize=True)
                raise
            if created:
                self.start(run, None, initialize=True)
            return runDto(run)

    def initialState(self, run: dict, projectId: UUID) -> dict:
        with self.engine.connect() as connection:
            message = connection.execute(select(agentMessages).where(
                agentMessages.c.runId == run["id"], agentMessages.c.role == "user",
            )).mappings().one()
        snapshot = message["inputSnapshot"] or {}
        imageSources = []
        for reference in snapshot.get("references", []):
            asset = reference.get("asset", {})
            if asset.get("mediaType") == "image":
                imageSources.append({"assetId": asset["id"], "sha256": asset["sha256"], "refId": reference["refId"]})
        return {
            "messages": [HumanMessage(content=inputMessage(run["prompt"], snapshot), id=message["graphMessageId"])],
            "inputMessageId": message["graphMessageId"],
            "citationAliases": {},
            "selectedSkill": snapshot.get("selectedSkill", {}),
            "publishedVersions": {d["documentId"]: d["versionNumber"] for d in snapshot.get("knowledge", {}).get("documents", [])
                                  if d["versionNumber"] > 1},
            "runId": str(run["id"]), "projectId": str(projectId), "canvasId": str(run["canvasId"]),
            "modelCalls": 0, "toolCalls": 0,
            "modelLimit": run["modelLimit"], "toolLimit": run["toolLimit"],
            "failureKey": "", "failureCount": 0, "pauseReason": "", "toolRequest": {},
            "imageSources": imageSources, "imageViews": [],
            "videoFrameCount": 0, "videoRequests": {},
            "delegationCount": 0,
            **initialPlanningState(run["requestedMode"], snapshot.get("team")),
        }

    def start(self, run: dict, value: dict | Command | None, initialize: bool = False) -> None:
        self.trackRun(run["id"], asyncio.create_task(self.execute(run, value, initialize)))

    def trackRun(self, runId: UUID, task: asyncio.Task) -> None:
        self.activeRuns[runId] = task

        def finished(completed: asyncio.Task) -> None:
            if self.activeRuns.get(runId) is completed:
                del self.activeRuns[runId]
                self.stoppingRuns.discard(runId)

        task.add_done_callback(finished)

    def saveStatus(self, runId: UUID, status: str, state: dict | None = None, wait: dict | None = None,
                   error: str | None = None, *, preserveResume: bool = False) -> None:
        values = {"status": status, "error": error, "updatedAt": func.now()}
        if state:
            values["modelCalls"] = state.get("modelCalls", 0)
            values["toolCalls"] = state.get("toolCalls", 0)
            values["modelLimit"] = state["modelLimit"]
            values["toolLimit"] = state["toolLimit"]
            values["planning"] = planningDto(state, status)
            values["context"] = contextDto(state)
        if wait:
            values["waitId"] = wait.get("waitId")
            values["waitQuestion"] = wait.get("question")
            values["waitPayload"] = wait
        else:
            values["waitId"] = None
            values["waitQuestion"] = None
            values["waitPayload"] = None
        if status not in {"accepted", "running"} and not preserveResume:
            values["pendingResume"] = None
        with self.engine.begin() as connection:
            connection.execute(update(agentRuns).where(agentRuns.c.id == runId).values(**values))
            if status == "cancelled":
                connection.execute(update(agentRuns)
                    .where(agentRuns.c.parentRunId == runId, agentRuns.c.status.in_(activeStatuses))
                    .values(status="cancelled", error=None, updatedAt=func.now()))
            conversationId = connection.execute(
                select(agentRuns.c.conversationId).where(agentRuns.c.id == runId)
            ).scalar_one()
            if state:
                availableEvidence: set[tuple[str, str]] = set()
                citationSearches: dict[str, dict] = {}
                for position, message in enumerate(state.get("messages", [])):
                    if not message.id:
                        continue
                    role = None
                    toolName = None
                    toolArgs = None
                    toolCallId = None
                    if isinstance(message, HumanMessage):
                        role = "user"
                    elif isinstance(message, AIMessage):
                        role = "assistant"
                        if message.tool_calls:
                            toolName = message.tool_calls[0]["name"]
                            toolArgs = message.tool_calls[0]["args"]
                            toolCallId = message.tool_calls[0]["id"]
                    elif isinstance(message, ToolMessage):
                        role = "tool"
                        toolName = message.name
                        toolCallId = message.tool_call_id
                        if toolName == "readProjectMemory":
                            receipt = json.loads(message.content)
                            if receipt.get("memoryId") and not receipt.get("error"):
                                toolArgs = {"memoryId": receipt["memoryId"]}
                    if role is None:
                        continue
                    content = message.content
                    if not isinstance(content, str):
                        content = json.dumps(content, ensure_ascii=False, default=str)
                    citations = []
                    if role == "tool":
                        collectEvidence(toolName, content, availableEvidence)
                    elif role == "assistant":
                        citations = messageCitations(
                            connection, conversationId, content, availableEvidence, citationSearches, state.get("delegatedCitations"),
                        )
                    connection.execute(
                        postgresInsert(agentMessages).values(
                            id=uuid4(), conversationId=conversationId, runId=runId,
                            graphMessageId=message.id, position=position,
                            role=role, content=content,
                            citations=citations,
                            toolName=toolName, toolArgs=toolArgs, toolCallId=toolCallId,
                        ).on_conflict_do_nothing(constraint="agentMessageGraphIdentity")
                    )
            connection.execute(
                update(agentConversations)
                .where(agentConversations.c.id == conversationId)
                .values(updatedAt=func.now())
            )

    async def persistStatus(self, runId: UUID, status: str, state: dict, wait: dict | None = None, error: str | None = None) -> None:
        task = asyncio.create_task(asyncio.to_thread(self.saveStatus, runId, status, state, wait, error))
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            # 状态写入要先结束，随后才能记录停止或暂停。
            await asyncio.gather(task, return_exceptions=True)
            raise

    async def childSessionFile(self, run: dict) -> bytes:
        async with self.conversationLocks.setdefault(run["conversationId"], asyncio.Lock()):
            task = asyncio.create_task(asyncio.to_thread(writeChildSession, self.engine, self.config.dataDirectory, run))
            try:
                path = await asyncio.shield(task)
            except asyncio.CancelledError:
                await asyncio.gather(task, return_exceptions=True)
                raise
            return await asyncio.to_thread(path.read_bytes)

    async def snapshotChildSession(self, run: dict) -> None:
        try:
            await self.childSessionFile(run)
        except OSError as error:
            logging.getLogger("toonflowApi").warning("子会话文件保存失败（%s）", type(error).__name__)

    def publishChild(self, run: dict, status: str, error: str | None = None) -> None:
        self.publish(run["id"], {"type": "state", "status": status})
        self.publish(run["parentRunId"], {"type": "child", "child": jsonable_encoder({
            "id": run["id"], "conversationId": run["conversationId"], "parentRunId": run["parentRunId"],
            "status": status, "name": run["prompt"], "error": error,
        })})

    async def runDelegationBatch(self, parentId: UUID, projectId: UUID, canvasId: UUID, specs: list[dict]) -> dict:
        admission = asyncio.create_task(asyncio.to_thread(acceptChildren, self.engine, parentId, projectId, canvasId, specs))
        try:
            rows = await asyncio.shield(admission)
        except asyncio.CancelledError:
            await asyncio.gather(admission, return_exceptions=True)
            raise
        parent = await asyncio.to_thread(self.loadRun, projectId, parentId)
        tasks = []
        for run, spec in zip(rows, specs, strict=True):
            # 子图独立调用，避免继承父图节点的检查点上下文。
            task = asyncio.create_task(self.executeChild(run, spec, parent["conversationId"]), context=Context())
            self.trackRun(run["id"], task)
            tasks.append(task)
            self.publishChild(run, run["status"], run["error"])
        group = asyncio.gather(*tasks, return_exceptions=True)
        try:
            results = await asyncio.shield(group)
        except asyncio.CancelledError:
            for run, task in zip(rows, tasks, strict=True):
                if parentId in self.stoppingRuns and not task.done():
                    self.stoppingRuns.add(run["id"])
                if not task.done() and not task.cancelling():
                    task.cancel()
            await asyncio.shield(group)
            raise
        errors = [item for item in results if isinstance(item, BaseException)]
        if errors:
            raise RuntimeError("子任务运行中断，可继续原委派") from errors[0]
        return {
            "status": "completed" if all(item["status"] == "completed" for item in results) else "failed",
            "modelCalls": sum(item["modelCalls"] for item in results),
            "toolCalls": sum(item["toolCalls"] for item in results),
            "tasks": results,
        }

    async def executeChild(self, run: dict, spec: dict, parentConversationId: UUID) -> dict:
        runId = run["id"]
        config = {"configurable": {"thread_id": str(run["conversationId"])}}
        request = spec["task"]["request"]
        references = request.get("knowledgeRefs", [])
        state = {}
        status = run["status"]
        error = run["error"]
        try:
            checkpoint = await self.childGraph.aget_state(config)
            state = checkpoint.values
            if status in activeStatuses:
                await self.snapshotChildSession(run)
                initial = None
                if not state:
                    initial = {
                        "runId": str(runId), "projectId": str(run["projectId"]), "canvasId": str(run["canvasId"]),
                        "subTask": spec["task"],
                        "modelLimit": spec["modelLimit"], "toolLimit": spec["toolLimit"], "modelCalls": 0, "toolCalls": 0,
                        "delegatedCitations": {"conversationId": str(parentConversationId), "refs": references},
                    }
                if status == "paused" and checkpoint.next == ("execute",) and "preparedWrite" not in state.get("subTask", {}):
                    # 模型或读取可能已执行，重做前重新计数；写请求使用已预留的额度和原命令身份。
                    await self.childGraph.aupdate_state(config, {}, as_node="execute")
                if initial or checkpoint.next:
                    async for state in self.childGraph.astream(initial, config, stream_mode="values", durability="sync"):
                        await self.persistStatus(runId, "running", {**state, "messages": state["subTask"]["messages"]})
                        if status != "running":
                            status = "running"
                            self.publishChild(run, status)
                result = state["subTask"]["result"] or {"status": "failed", "error": "子任务未返回结果"}
                error = result.get("error")
                status = "completed"
                await self.persistStatus(runId, status, {**state, "messages": state["subTask"]["messages"]}, error=error)
        except asyncio.CancelledError:
            saved = await asyncio.to_thread(self.loadRun, run["projectId"], runId)
            if saved["status"] in activeStatuses:
                status = "cancelled" if runId in self.stoppingRuns else "paused"
                state = (await self.childGraph.aget_state(config)).values
                task = state.get("subTask", {})
                if status == "cancelled" and task.get("preparedWrite"):
                    receipt = await asyncio.to_thread(self.actions.readReceipt, state, task["preparedWrite"])
                    if receipt is not None:
                        call = task["messages"][-1].tool_calls[0]
                        state["subTask"] = task = childToolResult(task, call, receipt)
                await self.persistStatus(runId, status, {**state, "messages": task.get("messages", [])},
                                         error="服务进程已停止，请从主对话继续" if status == "paused" else None)
            else:
                status = saved["status"]
            await self.snapshotChildSession(run)
            self.publishChild(run, status)
            raise
        await self.snapshotChildSession(run)
        self.publishChild(run, status, error)
        if status == "cancelled":
            result = {"status": "cancelled", "error": "子任务已停止"}
        else:
            result = state["subTask"]["result"] or {"status": "failed", "error": "子任务未返回结果"}
        return {
            **result, "conversationId": str(run["conversationId"]), "runId": str(runId),
            "role": request["role"], "goal": request["goal"],
            "modelCalls": state.get("modelCalls", run["modelCalls"]), "toolCalls": state.get("toolCalls", run["toolCalls"]),
            "materialCitations": [evidenceMarker(item["retrievalId"], item["evidenceId"]) for item in references],
            "writes": state.get("subTask", {}).get("writes", []),
        }

    async def execute(self, run: dict, value: dict | Command | None, initialize: bool) -> None:
        runId = run["id"]
        # 总调用额度由图节点判断，不能再用 LangGraph 的默认步数截断较长任务。
        graphConfig = {"configurable": {"thread_id": str(run["conversationId"])}, "recursion_limit": 2**31 - 1}
        try:
            if initialize:
                value = await asyncio.to_thread(self.initialState, run, run["projectId"])
            self.publish(runId, {"type": "state", "status": "running"})
            result = {}
            wait = None
            async for state in self.graph.astream(value, graphConfig, stream_mode="values", durability="sync"):
                if state.get("__interrupt__"):
                    wait = state["__interrupt__"][0].value
                    continue
                result = state
                # ACT: 单执行者逐步保存完整历史投影；摘要只选择模型输入，不删原消息。
                await self.persistStatus(runId, "running", state)
                self.publish(runId, {
                    "type": "progress", "planning": planningDto(state, "running"),
                    "context": contextDto(state),
                    "modelCalls": state.get("modelCalls", 0), "toolCalls": state.get("toolCalls", 0),
                })
            if wait:
                status = "waiting"
                error = None
            elif result.get("pauseReason"):
                status = "paused"
                error = result["pauseReason"]
            else:
                status = "completed"
                error = None
            await self.persistStatus(runId, status, result, wait, error)
            self.publish(runId, {"type": "state", "status": status})
        except asyncio.CancelledError:
            saved = await asyncio.to_thread(self.loadRun, run["projectId"], runId)
            if saved["status"] in {"completed", "cancelled"}:
                self.publish(runId, {"type": "state", "status": saved["status"]})
                return
            if runId in self.stoppingRuns:
                status = "cancelled"
                state = await self.cancelPendingTool(graphConfig, runId)
                error = None
            elif saved["status"] in {"waiting", "paused"}:
                self.publish(runId, {"type": "state", "status": saved["status"]})
                return
            else:
                status = "paused"
                state = (await self.graph.aget_state(graphConfig)).values
                error = "服务进程已停止，请手动继续"
            if state.get("runId") != str(runId):
                state = {}
            await asyncio.to_thread(self.saveStatus, runId, status, state, None, error, preserveResume=status == "paused")
            self.publish(runId, {"type": "state", "status": status})
        except Exception as error:
            logging.getLogger("toonflowApi").error("Agent 执行暂停（%s）", type(error).__name__)
            snapshot = await self.graph.aget_state(graphConfig)
            state = snapshot.values if snapshot.values.get("runId") == str(runId) else {}
            await asyncio.to_thread(self.saveStatus, runId, "paused", state, None,
                                    "执行中断，请核对模型配置后手动继续", preserveResume=True)
            self.publish(runId, {"type": "state", "status": "paused"})

    async def cancelPendingTool(self, graphConfig: dict, runId: UUID) -> dict:
        snapshot = await self.graph.aget_state(graphConfig)
        state = snapshot.values
        if state.get("runId") != str(runId):
            return {}
        if not state.get("messages"):
            return state
        last = state["messages"][-1]
        if not isinstance(last, AIMessage) or not last.tool_calls:
            return state
        messages = []
        for index, call in enumerate(last.tool_calls):
            result = {"error": "用户已停止本轮任务"}
            prepared = state.get("toolRequest", {})
            if index == 0 and prepared.get("callId") == call["id"]:
                receipt = await asyncio.to_thread(self.actions.readReceipt, state, prepared)
                if receipt is not None:
                    result = receipt
            messages.append(ToolMessage(
                content=json.dumps(result, ensure_ascii=False, default=str),
                tool_call_id=call["id"], name=call["name"], id=str(uuid4()),
            ))
        await self.graph.aupdate_state(graphConfig, {"messages": messages, "pauseReason": ""}, as_node="tool")
        return (await self.graph.aget_state(graphConfig)).values

    def recordResume(self, runId: UUID, request: AgentResumeInput, pending: dict | None) -> None:
        requestBody = request.model_dump(mode="json", exclude={"requestId"})
        requestHash = hashlib.sha256(json.dumps(requestBody, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        with self.engine.begin() as connection:
            row = required(connection.execute(
                select(agentRuns).where(agentRuns.c.id == runId).with_for_update()
            ).mappings().first())
            history = list(row["resumeHistory"])
            for item in history:
                if item["requestId"] == str(request.requestId):
                    if item["requestHash"] != requestHash:
                        raise ApiError(409, "requestIdConflict", "同一继续请求不能更换内容")
                    return
            history.append({"requestId": str(request.requestId), "requestHash": requestHash})
            connection.execute(
                update(agentRuns)
                .where(agentRuns.c.id == runId)
                .values(
                    status="running", pendingResume=pending,
                    resumeHistory=history[-20:], error=None, updatedAt=func.now(),
                )
            )

    async def resume(self, projectId: UUID, runId: UUID, request: AgentResumeInput) -> dict:
        run = await asyncio.to_thread(self.loadRun, projectId, runId)
        if run["parentRunId"]:
            raise ApiError(409, "childConversationReadOnly", "请在主对话中继续本次委派")
        async with self.conversationLocks.setdefault(run["conversationId"], asyncio.Lock()):
            run = await asyncio.to_thread(self.loadRun, projectId, runId)
            requestBody = request.model_dump(mode="json", exclude={"requestId"})
            requestHash = hashlib.sha256(json.dumps(requestBody, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            for item in run["resumeHistory"]:
                if item["requestId"] == str(request.requestId):
                    if item["requestHash"] != requestHash:
                        raise ApiError(409, "requestIdConflict", "同一继续请求不能更换内容")
                    return runDto(run)
            if not self.config.agentApiKey or not self.config.agentModel:
                raise ApiError(503, "agentModelUnavailable", "请先配置 Agent 模型与密钥")
            task = self.activeRuns.get(runId)
            if task and not task.done():
                raise ApiError(409, "runActive", "当前任务仍在执行，请稍后继续")
            if run["status"] not in {"waiting", "paused"}:
                raise ApiError(409, "runNotResumable", "当前任务不能继续")

            graphConfig = {"configurable": {"thread_id": str(run["conversationId"])}}
            snapshot = await self.graph.aget_state(graphConfig)
            currentWait = None
            for task in snapshot.tasks:
                for interruption in task.interrupts:
                    currentWait = interruption.value
            pending = run["pendingResume"]
            value: dict | Command | None
            if pending:
                if currentWait and currentWait.get("waitId") == pending["waitId"]:
                    value = Command(resume=pending["answer"])
                elif currentWait:
                    await asyncio.to_thread(self.saveStatus, runId, "waiting", snapshot.values, currentWait)
                    return await asyncio.to_thread(self.readRun, projectId, runId)
                elif snapshot.next:
                    value = None
                else:
                    status = "paused" if snapshot.values.get("pauseReason") else "completed"
                    await asyncio.to_thread(self.saveStatus, runId, status, snapshot.values, None, snapshot.values.get("pauseReason"))
                    return await asyncio.to_thread(self.readRun, projectId, runId)
            elif run["status"] == "waiting":
                if not currentWait or currentWait.get("waitId") != run["waitId"]:
                    raise ApiError(409, "runStateChanged", "等待状态已变化，请刷新")
                if request.waitId != run["waitId"]:
                    raise ApiError(409, "runStateChanged", "等待身份已变化，请刷新")
                kind = currentWait.get("kind", "question")
                if kind == "question":
                    if not request.answer or not request.answer.strip():
                        raise ApiError(422, "invalidAnswer", "请回答当前问题")
                    answer = request.answer.strip()
                elif kind == "generationConfirm":
                    if request.decision not in {"approve", "reject"}:
                        raise ApiError(422, "invalidDecision", "请明确确认或拒绝本次生成")
                    answer = request.decision
                elif kind == "jobs":
                    jobs, ready = await asyncio.to_thread(self.actions.readJobs, snapshot.values, currentWait["jobIds"])
                    if not ready:
                        return runDto(run)
                    answer = "continue"
                else:
                    raise ApiError(409, "runStateChanged", "不支持的等待类型")
                pending = {"requestId": str(request.requestId), "waitId": run["waitId"], "answer": answer}
                value = Command(resume=pending["answer"])
            elif not snapshot.values or snapshot.values.get("runId") != str(runId):
                value = await asyncio.to_thread(self.initialState, run, projectId)
            elif snapshot.next:
                value = None
            elif snapshot.values.get("pauseReason"):
                modelLimit = snapshot.values["modelLimit"]
                toolLimit = snapshot.values["toolLimit"]
                extraModelCalls = request.extraModelCalls if modelLimit is not None else 0
                extraToolCalls = request.extraToolCalls if toolLimit is not None else 0
                if "额度" in snapshot.values["pauseReason"] and not (extraModelCalls or extraToolCalls):
                    raise ApiError(422, "budgetRequired", "请先追加调用额度")
                value = {
                    "runId": str(runId), "projectId": str(projectId), "canvasId": str(run["canvasId"]),
                    "modelLimit": modelLimit + extraModelCalls if modelLimit is not None else None,
                    "toolLimit": toolLimit + extraToolCalls if toolLimit is not None else None,
                    "failureKey": "", "failureCount": 0, "pauseReason": "",
                    "context": {**snapshot.values.get("context", {}), "recoveryKey": "", "overflowAttempts": 0,
                                "inputBudget": self.config.agentInputLimit, "retryModel": False},
                }
            else:
                await asyncio.to_thread(self.saveStatus, runId, "completed", snapshot.values)
                return await asyncio.to_thread(self.readRun, projectId, runId)

            if value is None and {"model", "summarizeContext"}.intersection(snapshot.next):
                # 故障后重新预留模型额度，再从当前阶段继续。
                value = {"pauseReason": ""}
            admission = asyncio.create_task(asyncio.to_thread(self.recordResume, runId, request, pending))
            try:
                await asyncio.shield(admission)
            except asyncio.CancelledError:
                result = (await asyncio.gather(admission, return_exceptions=True))[0]
                if result is None:
                    self.start(run, value)
                raise
            self.start(run, value)
            run["status"] = "running"
            return runDto(run)

    async def stop(self, projectId: UUID, runId: UUID) -> dict:
        run = await asyncio.to_thread(self.loadRun, projectId, runId)
        if run["parentRunId"]:
            raise ApiError(409, "childConversationReadOnly", "请在主对话中停止本次委派")
        async with self.conversationLocks.setdefault(run["conversationId"], asyncio.Lock()):
            run = await asyncio.to_thread(self.loadRun, projectId, runId)
            if run["status"] in {"completed", "cancelled"}:
                return runDto(run)
            task = self.activeRuns.get(runId)
            if task and not task.done():
                if runId not in self.stoppingRuns:
                    self.stoppingRuns.add(runId)
                    task.cancel()
                await asyncio.shield(asyncio.gather(task, return_exceptions=True))
            else:
                graphConfig = {"configurable": {"thread_id": str(run["conversationId"])}}
                state = await self.cancelPendingTool(graphConfig, runId)
                await asyncio.to_thread(self.saveStatus, runId, "cancelled", state)
                self.publish(runId, {"type": "state", "status": "cancelled"})
            return await asyncio.to_thread(self.readRun, projectId, runId)

    async def close(self) -> None:
        active = list(self.activeRuns.items())
        for runId, task in active:
            if runId not in self.stoppingRuns and not task.cancelling():
                task.cancel()
        await asyncio.gather(*(task for _, task in active), return_exceptions=True)

    def publish(self, runId: UUID, event: dict) -> None:
        for queue in self.subscribers.get(runId, set()):
            if queue.full() and event["type"] == "delta":
                continue
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(event)

    async def events(self, projectId: UUID, runId: UUID) -> AsyncIterator[str]:
        queue: asyncio.Queue[dict] = asyncio.Queue(maxsize=200)
        self.subscribers.setdefault(runId, set()).add(queue)
        try:
            state = await asyncio.to_thread(self.readRun, projectId, runId)
            event = {"type": "state", "run": state}
            if not state["parentRunId"]:
                def readChildren() -> list[dict]:
                    with self.engine.connect() as connection:
                        return self.childRuns(connection, UUID(state["conversationId"]))

                event["children"] = jsonable_encoder(await asyncio.to_thread(readChildren))
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            while state["status"] in {"accepted", "running"}:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15)
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                    if event["type"] == "state":
                        state = await asyncio.to_thread(self.readRun, projectId, runId)
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"
                    state = await asyncio.to_thread(self.readRun, projectId, runId)
        finally:
            subscribers = self.subscribers.get(runId)
            if subscribers:
                subscribers.discard(queue)
                if not subscribers:
                    self.subscribers.pop(runId, None)
