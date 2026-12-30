"""任务执行与恢复：领取 -> 续租 -> 提交结果；失联后核对原步骤。

所有业务变化都在项目锁保护的短事务内提交；供应商 HTTP 位于 worker。
公共状态转换集中在本文件末尾，不在发布器或消费者中拼装任务状态。
"""

from datetime import datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection, Engine

from lingmeng.apiErrors import ApiError, required
from lingmeng.canvas.commandExecutor import appendEvent, readProject
from lingmeng.config import ApiConfig
from lingmeng.generation.generationState import (
    AcceptedResult, ClaimedStep, JobStatus, PendingResult, ProblemResult,
    ReadyResult, StepAction, StepResult, StoredResult, jobDto, terminalStates,
)
from lingmeng.media.imageModel import listModels
from lingmeng.media.videoModel import listModels as listVideoModels
from lingmeng.media.audioModel import listModels as listAudioModels
from lingmeng.media.audioModel import listSpeechModels, speechConfigVersion, speechConnectionId, speechEndpoint
from lingmeng.models import assets, audioClips, canvasNodes, canvases, generationJobs, nodeOutputs
from lingmeng.nodes.audioGenerationNode import AudioGenerationNode
from lingmeng.nodes.definitions import nodeFromRow
from lingmeng.nodes.generationReferences import referencesReady
from lingmeng.nodes.nodeTypes import CanvasNode
from lingmeng.nodes.videoGenerationNode import VideoGenerationNode
from lingmeng.generation import taskOutbox as outbox
from lingmeng.schemas import StepMessage


class GenerationExecution:
    """worker 和发布器共用的持久执行入口；不持有跨调用的数据库连接。"""

    def __init__(self, engine: Engine, config: ApiConfig) -> None:
        self.engine = engine
        self.config = config

    def claimStep(self, message: StepMessage) -> ClaimedStep | None:
        """根据数据库状态领取执行权；返回 None 表示这次投递无需执行业务。"""
        with self.engine.begin() as connection:
            try:
                _, _, job = lockJob(connection, message.jobId)
            except ApiError as error:
                if error.status == 404:
                    raise ValueError("消息引用不存在") from None
                raise

            dispatch = outbox.lockOutbox(connection, message.jobId, message.stepVersion, message.outboxId)
            if dispatch is None:
                raise ValueError("消息身份不匹配")
            if job["status"] in terminalStates or job["stepVersion"] != message.stepVersion:
                return None
            if dispatch["action"] != job["nextAction"] or job["nextAction"] not in {"prepare", "submit", "query", "verify", "persist"}:
                raise ValueError("步骤动作不匹配")

            now = connection.scalar(select(func.now()))
            if dispatch["publishStatus"] == "blocked" or (job["leaseUntil"] is not None and job["leaseUntil"] > now):
                return None
            if job["nextRunAt"] > now:
                outbox.deferOutbox(connection, dispatch["id"], job["nextRunAt"])
                return None

            snapshot = job["inputSnapshot"]
            speech = "speechText" in snapshot
            if snapshot.get("snapshotVersion", 1) not in {1, 2, 3, 4, 5, 6, 7, 8}:
                job = waitForReview(connection, job, "snapshotVersionUnsupported")
            elif (
                job["providerConnectionId"] != (speechConnectionId if speech else self.config.mediaConnectionId)
                or snapshot["modelConfigVersion"] != (speechConfigVersion if speech else self.config.mediaConfigVersion)
                or snapshot["providerBase"] != (speechEndpoint if speech else self.config.mediaApiBase)
                or not self.availableModels(snapshot)
            ):
                job = waitForReview(connection, job, "connectionConfigMismatch", recovery=job["nextAction"] == "persist")
            elif job["nextAction"] == "submit" and job["submitIntentAt"] is not None:
                # 上次进程可能已发出请求。缺少 taskId 并不能证明供应商没有受理。
                job = waitForReview(connection, job, "submitResultUnknown")
            elif job["nextAction"] == "submit" and not referencesReady(snapshot, job["preparedReferences"], now):
                job = schedule(connection, job, "prepare")
            else:
                phaseByAction = {
                    "prepare": "preparingReferences",
                    "submit": "submitting",
                    "query": "querying",
                    "verify": "verifying",
                    "persist": "persisting",
                }
                values = {
                    "executionToken": uuid4(),
                    "leaseUntil": now + timedelta(seconds=60),
                    "status": "running",
                    "phase": phaseByAction[job["nextAction"]],
                    "waitReason": None,
                }
                if job["nextAction"] == "submit":
                    # 必须先提交这条意图，再出事务调用供应商。
                    values["submitIntentAt"] = now
                job = saveJob(connection, job, **values)
                appendEvent(connection, job["projectId"], "generationJobUpdated", {"job": jobDto(job)})
                return ClaimedStep(
                    jobId=job["id"], stepVersion=job["stepVersion"],
                    executionToken=job["executionToken"], action=job["nextAction"], job=job,
                )

            appendEvent(connection, job["projectId"], "generationJobUpdated", {"job": jobDto(job)})
            return None

    def renewLease(self, step: ClaimedStep) -> bool:
        """只有仍持有当前步骤执行权的 worker 能续租；续租不产生业务状态事件。"""
        with self.engine.begin() as connection:
            statement = (
                update(generationJobs)
                .where(
                    generationJobs.c.id == step.jobId,
                    generationJobs.c.stepVersion == step.stepVersion,
                    generationJobs.c.executionToken == step.executionToken,
                    generationJobs.c.leaseUntil > func.now(),
                )
                .values(leaseUntil=func.now() + timedelta(seconds=60))
            )
            result = connection.execute(statement)
            return result.rowcount == 1

    def completeStep(self, step: ClaimedStep, result: StepResult) -> bool:
        """保存一个执行步骤的结果；返回 False 表示执行权已失效，拒绝迟到回写。"""
        with self.engine.begin() as connection:
            canvas, node, job = lockJob(connection, step.jobId)
            now = connection.scalar(select(func.now()))
            if (
                job["status"] in terminalStates
                or job["stepVersion"] != step.stepVersion
                or job["executionToken"] != step.executionToken
                or job["leaseUntil"] is None
                or job["leaseUntil"] <= now
            ):
                return False

            job = self.applyStepResult(connection, canvas, node, job, result, now)

            appendEvent(connection, job["projectId"], "generationJobUpdated", {"job": jobDto(job)})
            return True

    def applyStepResult(
        self, connection: Connection, canvas: dict, node: CanvasNode,
        job: dict, result: StepResult, now: datetime,
    ) -> dict:
        if result["kind"] == "prepared":
            return schedule(
                connection, job, "submit",
                preparedReferences=result["references"], errorCode=None, errorMessage=None,
            )
        if result["kind"] == "accepted":
            return self.acceptProviderTask(connection, job, result, now)
        if result["kind"] == "pending":
            return self.recordProviderPending(connection, job, result, now)
        if result["kind"] == "ready":
            return self.preparePersistence(connection, job, result)
        if result["kind"] == "stored":
            return self.storeResult(connection, canvas, node, job, result)
        if result["kind"] in {"failed", "cancelled"}:
            return finishTerminal(connection, job, result["kind"], result.get("code"), result.get("message"))
        if result["kind"] == "verification":
            return waitForReview(connection, job, result["code"], recovery=job["nextAction"] == "persist")
        if result["kind"] == "retry":
            return self.retryStep(connection, job, result)
        raise ValueError("不支持的执行结果")

    def acceptProviderTask(self, connection: Connection, job: dict, result: AcceptedResult, now: datetime) -> dict:
        # 供应商已受理，保存原 taskId；后续只查询这个任务。
        usedQuery = select(generationJobs.c.id).where(
            generationJobs.c.providerConnectionId == job["providerConnectionId"],
            generationJobs.c.providerTaskId == result["taskId"],
            generationJobs.c.id != job["id"],
        )
        if connection.execute(usedQuery).first():
            return waitForReview(connection, job, "providerTaskConflict")
        return schedule(
            connection, job, "query", 5,
            providerTaskId=result["taskId"],
            providerAcceptedAt=now,
            verificationReason=None,
            errorCode=None,
            errorMessage=None,
        )

    def recordProviderPending(self, connection: Connection, job: dict, result: PendingResult, now: datetime) -> dict:
        # 超出观察时间表示需要核实，不代表远端已经失败。
        observationSeconds = 600
        if job["inputSnapshot"]["nodeType"] in {"remote-videoGenerationNode", "remote-audioGenerationNode"}:
            observationSeconds = 900
        if job["providerAcceptedAt"] and (now - job["providerAcceptedAt"]).total_seconds() >= observationSeconds:
            return waitForReview(connection, job, "observationTimeout")
        return schedule(
            connection, job, "query", 5,
            waitReason=None,
            progress=result.get("progress", 0),
            verificationReason=None,
            errorCode=None,
            errorMessage=None,
        )

    def preparePersistence(self, connection: Connection, job: dict, result: ReadyResult) -> dict:
        plannedAssetId = job["plannedAssetId"] or uuid4()
        return schedule(
            connection, job, "persist",
            waitReason=None,
            providerResult=result["result"],
            plannedAssetId=plannedAssetId,
            verificationReason=None,
            progress=100,
        )

    def storeResult(self, connection: Connection, canvas: dict, node: CanvasNode, job: dict, result: StoredResult) -> dict:
        # 文件已保存；在同一事务中登记资源、更新输出并完成任务。
        asset = result["asset"]
        if asset["mimeType"] == "application/zip":
            if job["inputSnapshot"].get("config", {}).get("edit", {}).get("action") != "stems":
                return waitForReview(connection, job, "providerArchiveInvalid", recovery=True)
            return finishTerminal(connection, job, "succeeded", progress=100,
                                  providerResult={**job["providerResult"], "archive": asset})
        mediaType = "video" if isinstance(node, VideoGenerationNode) else "image"
        if isinstance(node, AudioGenerationNode):
            mediaType = "audio"
        connection.execute(insert(assets).values(
            id=job["plannedAssetId"],
            projectId=job["projectId"],
            sourceJobId=job["id"],
            **asset,
        ))
        if isinstance(node, AudioGenerationNode) and "speechText" not in job["inputSnapshot"]:
            connection.execute(insert(audioClips).values(
                assetId=job["plannedAssetId"], projectId=job["projectId"],
                providerConnectionId=job["providerConnectionId"], modelId="flowmusic",
                clipId=job["providerResult"]["clipId"],
            ))
        if node.deletedAt is None and node.activeJobId == job["id"]:
            output = {
                "nodeId": job["nodeId"],
                "outputKey": mediaType,
                "dataType": mediaType,
                "documentId": None,
                "assetId": job["plannedAssetId"],
                "sourceJobId": job["id"],
            }
            statement = (
                insert(nodeOutputs)
                .values(projectId=job["projectId"], canvasId=job["canvasId"], **output)
                .on_conflict_do_update(
                    index_elements=[nodeOutputs.c.nodeId, nodeOutputs.c.outputKey],
                    set_={**output, "updatedAt": func.now()},
                )
            )
            connection.execute(statement)
            revision = canvas["revision"] + 1
            connection.execute(
                update(canvases)
                .where(canvases.c.id == canvas["id"])
                .values(revision=revision, updatedAt=func.now())
            )
            outputChange = {
                "type": "nodeOutputUpdated",
                "nodeId": job["nodeId"],
                "output": {**output, "mimeType": asset["mimeType"]},
            }
            appendEvent(connection, job["projectId"], "canvasChanged", {
                "canvasId": job["canvasId"],
                "baseRevision": canvas["revision"],
                "revision": revision,
                "changes": [outputChange],
            })
        # 节点被删除时也保留任务产物，但不恢复节点或重新绑定输出。
        job = saveJob(connection, job, resultAssetId=job["plannedAssetId"], progress=100)
        job = finishTerminal(connection, job, "succeeded")
        return job

    def retryStep(self, connection: Connection, job: dict, result: ProblemResult) -> dict:
        action = job["nextAction"]
        if action == "verify":
            action = "query"
        attempts = dict(job["attempts"])
        attempts[action] = attempts.get(action, 0) + 1

        # ACT: 仅供应商明确未受理或连接建立前失败允许再次 submit；其他提交异常直接核实。
        if attempts[action] > 5:
            job = saveJob(connection, job, attempts=attempts)
            if action in {"prepare", "submit"}:
                return finishTerminal(connection, job, "failed", "notAccepted", "生成尚未受理，安全重试预算耗尽")
            reason = "recoveryBudgetExhausted" if action == "persist" else "queryUnavailable"
            return waitForReview(connection, job, reason, recovery=action == "persist")

        # 指数退避加随机抖动，具体时间落库，重启后仍按原计划执行。
        delay = max(result.get("delay", 0), 2 ** attempts[action]) + result.get("jitter", 0)
        values = {
            "attempts": attempts,
            "status": "waiting",
            "phase": "retryBackoff",
            "waitReason": result["code"],
            "errorCode": result["code"],
            "errorMessage": result["message"],
        }
        if action == "submit":
            values["submitIntentAt"] = None
        if result.get("refresh"):
            # 产物 URL 过期时查询原任务换链接，不重新生成。
            action = "query"
        return schedule(connection, job, action, delay, **values)

    def reconcileJobs(self) -> None:
        """发布器定期核对失联任务，修复可安全补投的原步骤。"""
        with self.engine.connect() as connection:
            query = (
                select(generationJobs.c.id)
                .where(
                    generationJobs.c.status.not_in(terminalStates),
                    generationJobs.c.nextAction.is_not(None),
                    generationJobs.c.nextRunAt <= func.now(),
                )
                .order_by(generationJobs.c.nextRunAt)
                .limit(100)
            )
            jobIds = list(connection.execute(query).scalars())

        for jobId in jobIds:
            with self.engine.begin() as connection:
                _, _, job = lockJob(connection, jobId)
                now = connection.scalar(select(func.now()))
                # 初次扫描与加锁之间状态可能变化，取得锁后必须重新判断。
                if (
                    job["status"] in terminalStates
                    or not job["nextAction"]
                    or job["nextRunAt"] > now
                    or (job["leaseUntil"] and job["leaseUntil"] > now)
                ):
                    continue

                if job["executionToken"]:
                    if job["nextAction"] == "submit" and job["submitIntentAt"] is not None:
                        job = waitForReview(connection, job, "submitLeaseExpired")
                        appendEvent(connection, job["projectId"], "generationJobUpdated", {"job": jobDto(job)})
                        continue
                    connection.execute(
                        update(generationJobs)
                        .where(generationJobs.c.id == jobId)
                        .values(executionToken=None, leaseUntil=None)
                    )

                outbox.recoverOutbox(connection, job, now)

    def availableModels(self, snapshot: dict) -> list[dict]:
        if "speechText" in snapshot:
            return listSpeechModels(self.config)
        if snapshot["nodeType"] == "remote-audioGenerationNode":
            return listAudioModels(self.config)
        if snapshot["nodeType"] == "remote-videoGenerationNode":
            return listVideoModels(self.config)
        if snapshot["nodeType"] == "remote-imageGenerationNode":
            return listModels(self.config)
        return []


def lockJob(connection: Connection, jobId: UUID) -> tuple[dict, CanvasNode, dict]:
    """涉及多表的任务事务按 项目 -> 画布 -> 节点 -> 任务 的固定顺序加锁。"""
    identityQuery = select(
        generationJobs.c.projectId,
        generationJobs.c.canvasId,
        generationJobs.c.nodeId,
    ).where(generationJobs.c.id == jobId)
    identity = required(connection.execute(identityQuery).mappings().first())
    readProject(connection, identity["projectId"], lock=True)

    canvasQuery = select(canvases).where(canvases.c.id == identity["canvasId"]).with_for_update()
    canvas = dict(required(connection.execute(canvasQuery).mappings().first()))
    nodeQuery = select(canvasNodes).where(canvasNodes.c.id == identity["nodeId"]).with_for_update()
    node = nodeFromRow(required(connection.execute(nodeQuery).mappings().first()))
    jobQuery = select(generationJobs).where(generationJobs.c.id == jobId).with_for_update()
    job = dict(required(connection.execute(jobQuery).mappings().first()))
    return canvas, node, job


def saveJob(connection: Connection, job: dict, **values: object) -> dict:
    """保存一次业务状态变化；**values 收集 status=... 等命名参数。"""
    job.update(values, stateVersion=job["stateVersion"] + 1)
    statement = (
        update(generationJobs)
        .where(generationJobs.c.id == job["id"])
        .values(**values, stateVersion=job["stateVersion"], updatedAt=func.now())
        .returning(generationJobs)
    )
    return dict(connection.execute(statement).mappings().one())


def finishTerminal(
    connection: Connection,
    job: dict,
    status: JobStatus,
    errorCode: str | None = None,
    errorMessage: str | None = None,
    **values: object,
) -> dict:
    """完成任务并清除执行意图；只释放仍属于本任务的节点活动名额。"""
    completedAt = connection.scalar(select(func.now()))
    job = saveJob(
        connection, job,
        status=status,
        phase=status,
        nextAction=None,
        nextRunAt=None,
        executionToken=None,
        leaseUntil=None,
        waitReason=None,
        verificationReason=None,
        recoveryAction=None,
        completedAt=completedAt,
        errorCode=errorCode,
        errorMessage=errorMessage,
        **values,
    )
    statement = (
        update(canvasNodes)
        .where(canvasNodes.c.id == job["nodeId"], canvasNodes.c.activeJobId == job["id"])
        .values(activeJobId=None)
    )
    connection.execute(statement)
    return job


def schedule(connection: Connection, job: dict, action: StepAction, delay: float = 0, **values: object) -> dict:
    """推进到下一步，同时记录下一步 outbox；等待时间保存在数据库中。"""
    # 这里只描述已安排、尚未领取的阶段；领取后的阶段由 claimStep 设置。
    # 重试仍是原 action，但显式覆盖为 waiting/retryBackoff。
    status, phase = {
        "prepare": ("queued", "preparingReferences"),
        "submit": ("queued", "preparing"),
        "query": ("running", "providerPending"),
        "verify": ("waiting", "verification"),
        "persist": ("running", "persisting"),
    }[action]
    values = {"status": status, "phase": phase, **values}
    due = connection.scalar(select(func.now())) + timedelta(seconds=delay)
    job = saveJob(
        connection, job,
        nextAction=action,
        nextRunAt=due,
        stepVersion=job["stepVersion"] + 1,
        executionToken=None,
        leaseUntil=None,
        **values,
    )
    outbox.addOutbox(connection, job)
    return job


def waitForReview(connection: Connection, job: dict, reason: str, recovery: bool = False) -> dict:
    """停止自动调度，但保留节点活动任务，等待核实或恢复原产物保存。"""
    phase = "verification"
    verificationReason = reason
    recoveryAction = None
    if recovery:
        phase = "recoveryRequired"
        verificationReason = None
        recoveryAction = "persist"
    return saveJob(
        connection, job,
        status="waiting",
        phase=phase,
        waitReason=reason,
        verificationReason=verificationReason,
        recoveryAction=recoveryAction,
        nextAction=None,
        nextRunAt=None,
        executionToken=None,
        leaseUntil=None,
    )
