"""子 Agent 的会话记录和可重建的 JSONL 文件。"""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID, uuid5

from fastapi.encoders import jsonable_encoder
from sqlalchemy import insert, select
from sqlalchemy.engine import Engine

from lingmeng.apiErrors import required
from lingmeng.models import agentConversations, agentMessages, agentRuns


def acceptChildren(engine: Engine, parentId: UUID, projectId: UUID, canvasId: UUID, specs: list[dict]) -> list[dict]:
    rows = []
    with engine.begin() as connection:
        required(connection.execute(
            select(agentRuns.c.conversationId).select_from(agentRuns.join(agentConversations))
            .where(agentRuns.c.id == parentId, agentConversations.c.projectId == projectId, agentRuns.c.canvasId == canvasId)
        ).first())
        snapshot = connection.execute(select(agentMessages.c.inputSnapshot).where(
            agentMessages.c.runId == parentId, agentMessages.c.role == "user",
        ).order_by(agentMessages.c.position).limit(1)).scalar_one_or_none() or {}
        for spec in specs:
            sessionId = UUID(spec["id"])
            runId = uuid5(sessionId, "run")
            existing = connection.execute(select(agentRuns).where(agentRuns.c.id == runId)).mappings().first()
            if existing is not None:
                rows.append({**required(existing if existing["parentRunId"] == parentId else None), "projectId": projectId})
                continue
            request = spec["task"]["request"]
            message = spec["task"]["messages"][0]
            connection.execute(insert(agentConversations).values(id=sessionId, projectId=projectId, name=request["goal"][:200]))
            row = connection.execute(insert(agentRuns).values(
                id=runId, conversationId=sessionId, parentRunId=parentId, requestId=runId,
                requestHash=hashlib.sha256(message.content.encode("utf-8")).hexdigest(), canvasId=canvasId,
                prompt=request["goal"], status="accepted", modelLimit=spec["modelLimit"], toolLimit=spec["toolLimit"],
            ).returning(agentRuns)).mappings().one()
            connection.execute(insert(agentMessages).values(
                id=sessionId, conversationId=sessionId, runId=runId, graphMessageId=message.id,
                position=0, role="user", content=message.content,
                inputSnapshot={"references": snapshot.get("references", [])},
            ))
            rows.append({**row, "projectId": projectId})
    return rows


def writeChildSession(engine: Engine, root: Path, run: dict) -> Path:
    with engine.connect() as connection:
        rows = connection.execute(
            select(agentMessages.c.position, agentMessages.c.role, agentMessages.c.content, agentMessages.c.citations,
                   agentMessages.c.toolName, agentMessages.c.toolArgs, agentMessages.c.toolCallId)
            .where(agentMessages.c.conversationId == run["conversationId"]).order_by(agentMessages.c.position)
        ).mappings().all()
    directory = root / "agentSessions" / str(run["projectId"])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{run['conversationId']}.jsonl"
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=directory, delete=False) as output:
            temporary = Path(output.name)
            header = {key: str(run[key]) for key in ("id", "conversationId", "parentRunId", "projectId", "canvasId")}
            output.write(json.dumps({"type": "session", **header}, ensure_ascii=False) + "\n")
            for row in rows:
                output.write(json.dumps({"type": "message", **jsonable_encoder(dict(row))}, ensure_ascii=False) + "\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path
