"""任务协议与步骤结果。这里只描述数据，不连接数据库或调用供应商。

status 是任务生命周期，nextAction 是执行动作，phase 是展示阶段；
StepResult 是一次执行的返回值，不能直接当作任务终态。
"""

from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict
from uuid import UUID

from fastapi.encoders import jsonable_encoder


JobStatus = Literal["queued", "running", "waiting", "cancelling", "succeeded", "failed", "cancelled"]
StepAction = Literal["prepare", "submit", "query", "verify", "persist"]
ProblemKind = Literal["retry", "verification", "failed", "cancelled"]
terminalStates = {"succeeded", "failed", "cancelled"}
jobProgressFields = (
    "id", "projectId", "canvasId", "nodeId", "status", "phase", "waitReason", "stateVersion",
    "resultAssetId", "progress", "errorCode", "errorMessage", "verificationReason", "recoveryAction",
    "createdAt", "updatedAt", "completedAt",
)


@dataclass(frozen=True)
class ClaimedStep:
    """数据库已提交的执行权；供应商只读取 job，续租和完成使用固定身份。"""

    jobId: UUID
    stepVersion: int
    executionToken: UUID
    action: StepAction
    job: dict


class PreparedResult(TypedDict):
    kind: Literal["prepared"]
    references: list[dict]


class AcceptedResult(TypedDict):
    kind: Literal["accepted"]
    taskId: str


class PendingResult(TypedDict):
    kind: Literal["pending"]
    progress: int


class ReadyResult(TypedDict):
    kind: Literal["ready"]
    result: dict


class StoredResult(TypedDict):
    kind: Literal["stored"]
    asset: dict


class ProblemResult(TypedDict):
    kind: ProblemKind
    code: str
    message: str
    delay: NotRequired[float]
    jitter: NotRequired[float]
    refresh: NotRequired[bool]


StepResult = PreparedResult | AcceptedResult | PendingResult | ReadyResult | StoredResult | ProblemResult


def jobDto(job: dict) -> dict:
    """界面投影；保留现有协议，不暴露执行 token 和供应商连接信息。"""
    fields = (*jobProgressFields, "stepVersion", "nextAction", "nextRunAt", "providerTaskId")
    data = {key: job[key] for key in fields}
    if job["status"] == "succeeded" and (job.get("providerResult") or {}).get("archive"):
        data["archiveAvailable"] = True
    data["canCancel"] = job["submitIntentAt"] is None and job["status"] not in terminalStates
    snapshot = job["inputSnapshot"]
    data["inputVersions"] = {
        "canvasRevision": snapshot["canvasRevision"],
        "configRevision": snapshot["configRevision"],
        "modelConfigVersion": snapshot["modelConfigVersion"],
        "documentVersions": snapshot["documentVersions"],
    }
    return jsonable_encoder(data)
