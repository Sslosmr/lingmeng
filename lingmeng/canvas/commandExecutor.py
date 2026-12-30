"""公共命令提交：幂等回执、项目锁、业务事务与项目事件。"""

import hashlib
import json
from dataclasses import dataclass
from typing import Callable
from uuid import UUID

from fastapi.encoders import jsonable_encoder
from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection, Engine

from lingmeng.apiErrors import ApiError, required
from lingmeng.models import commandReceipts, projectEvents, projects
from lingmeng.schemas import CommandInput


@dataclass
class CommandOutcome:
    """事务回调的结果；具名字段代替容易混淆的五元组。"""

    projectId: UUID
    eventType: str | None
    eventPayload: dict
    responseData: dict
    httpStatus: int


def readProject(connection: Connection, projectId: UUID, lock: bool = False) -> dict:
    query = select(projects).where(projects.c.id == projectId)
    if lock:
        # SELECT ... FOR UPDATE：锁持有到当前事务结束。
        query = query.with_for_update()
    row = connection.execute(query).mappings().first()
    return dict(required(row))


def appendEvent(
    connection: Connection, projectId: UUID, eventType: str, payload: dict,
    commandId: UUID | None = None,
) -> None:
    """调用方已持有项目锁；事件和业务修改使用同一个事务。"""
    statement = (
        update(projects)
        .where(projects.c.id == projectId)
        .values(eventSequence=projects.c.eventSequence + 1, updatedAt=func.now())
        .returning(projects.c.eventSequence)
    )
    sequence = connection.execute(statement).scalar_one()
    event = jsonable_encoder({
        "protocolVersion": 1,
        "projectId": projectId,
        "sequence": sequence,
        "type": eventType,
        "commandId": str(commandId) if commandId is not None else None,
        "payload": payload,
    })
    connection.execute(insert(projectEvents).values(
        projectId=projectId,
        sequence=sequence,
        type=eventType,
        payload=event,
    ))


class CommandExecutor:
    """进程内复用 Engine；每次 execute 都创建自己的连接和短事务。"""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def readReceipt(self, projectId: UUID, request: CommandInput, operation: str, target: str) -> tuple[int, dict] | None:
        scopeKey, requestHash = self.identity(projectId, request, operation, target)
        with self.engine.connect() as connection:
            return self.findReceipt(connection, scopeKey, request.commandId, operation, requestHash)

    @staticmethod
    def findReceipt(connection: Connection, scopeKey: str, commandId: UUID, operation: str, requestHash: str) -> tuple[int, dict] | None:
        query = select(commandReceipts).where(commandReceipts.c.scopeKey == scopeKey, commandReceipts.c.commandId == commandId)
        receipt = connection.execute(query).mappings().first()
        if receipt is None:
            return None
        if receipt["requestHash"] != requestHash or receipt["operation"] != operation:
            raise ApiError(409, "commandIdConflict", "同一命令身份不能更换请求内容")
        return receipt["httpStatus"], receipt["response"]

    @staticmethod
    def identity(projectId: UUID | None, request: CommandInput, operation: str, target: str) -> tuple[str, str]:
        hashInput = {
            "protocolVersion": 1,
            "operation": operation,
            "target": target,
            "request": request.model_dump(mode="json", by_alias=True, exclude={"commandId"}),
        }
        serializedRequest = json.dumps(hashInput, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        scopeKey = f"project:{projectId}" if projectId else "local"
        return scopeKey, hashlib.sha256(serializedRequest.encode("utf-8")).hexdigest()

    def execute(
        self,
        projectId: UUID | None,
        request: CommandInput,
        operation: str,
        target: str,
        apply: Callable[[Connection, dict | None], CommandOutcome],
    ) -> tuple[int, dict]:
        """在一个事务内完成：命令防重 -> 业务修改 -> 项目事件 -> 响应回执。

        apply 是调用方传入的业务函数，类似 Java 的函数接口或 C++ 的回调。
        它使用这里的 connection，不自行提交事务。
        CommandOutcome 用具名字段表达事件和响应。中途抛异常时全部回滚。
        """
        scopeKey, requestHash = self.identity(projectId, request, operation, target)

        # with self.engine.begin() 正常退出会提交；异常退出会回滚并释放连接。
        with self.engine.begin() as connection:
            receiptInsert = (
                insert(commandReceipts)
                .values(
                    scopeKey=scopeKey,
                    commandId=request.commandId,
                    operation=operation,
                    requestHash=requestHash,
                )
                .on_conflict_do_nothing()
                .returning(commandReceipts.c.commandId)
            )
            claimed = connection.execute(receiptInsert).first()
            if claimed is None:
                # 同一请求重发只返回旧回执，不能再执行 apply。
                return required(self.findReceipt(connection, scopeKey, request.commandId, operation, requestHash))

            # ACT: 同一项目的写请求在项目行串行化，适用于 M1 小项目；实测出现吞吐瓶颈后再拆分提交序列。
            project = None
            if projectId:
                project = readProject(connection, projectId, lock=True)
            outcome = apply(connection, project)

            if outcome.eventType is not None:
                appendEvent(
                    connection, outcome.projectId, outcome.eventType,
                    outcome.eventPayload, request.commandId,
                )

            response = {"code": 200, "data": jsonable_encoder(outcome.responseData), "message": "成功"}
            receiptUpdate = (
                update(commandReceipts)
                .where(
                    commandReceipts.c.scopeKey == scopeKey,
                    commandReceipts.c.commandId == request.commandId,
                )
                .values(projectId=outcome.projectId, httpStatus=outcome.httpStatus, response=response)
            )
            connection.execute(receiptUpdate)
            return outcome.httpStatus, response
