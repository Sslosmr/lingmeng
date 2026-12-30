"""只把真实工具返回过、且仍可定位的证据标记投影为可信引用。"""

import json
import re
from uuid import UUID

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from sqlalchemy import select

from lingmeng.models import knowledgeSearches


citationPattern = re.compile(r"\[\[knowledge:([0-9a-fA-F-]{36}):([0-9a-fA-F-]{36})\]\]")
aliasPattern = re.compile(r"\[(E[0-9]+)\]")
pendingAlias = re.compile(r"\[(?:E[0-9]*)?\Z")
unverified = "〔来源未核验〕"


def evidenceMarker(retrievalId: str, evidenceId: str) -> str:
    return f"[[knowledge:{retrievalId}:{evidenceId}]]"


def evidenceItems(toolName: str | None, content: str) -> list[dict]:
    if toolName not in {"searchKnowledge", "readKnowledge", "researchKnowledge"}:
        return []
    try:
        result = json.loads(content)
    except (ValueError, TypeError):
        return []
    if not isinstance(result, dict) or result.get("error"):
        return []
    if toolName == "researchKnowledge":
        evidence = result.get("evidence")
        if not isinstance(evidence, list):
            return []
        return [item for item in evidence if isinstance(item, dict) and isinstance(item.get("retrievalId"), str)
                and isinstance(item.get("evidenceId"), str)]
    retrievalId = result.get("retrievalId")
    evidence = result.get("evidence", []) if toolName == "searchKnowledge" else [result]
    if not isinstance(retrievalId, str) or not isinstance(evidence, list):
        return []
    return [{**item, "retrievalId": retrievalId} for item in evidence
            if isinstance(item, dict) and isinstance(item.get("evidenceId"), str)]


def collectEvidence(toolName: str | None, content: str, available: set[tuple[str, str]]) -> None:
    available.update((item["retrievalId"], item["evidenceId"]) for item in evidenceItems(toolName, content))


def referenceMarker(item: dict) -> str:
    return evidenceMarker(item["retrievalId"], item["evidenceId"])


def knowledgeRecord(record: dict, items: list[dict]) -> dict:
    """把内部定位字段合并为正式标记，方便历史分页、摘要和模型输入统一转换。"""
    record.pop("retrievalId", None)
    if "evidenceId" in record:
        record.pop("evidenceId")
        record["citation"] = referenceMarker(items[0])
    else:
        markers = {item["evidenceId"]: referenceMarker(item) for item in items}
        for item, source in zip(record["evidence"], items):
            item.pop("retrievalId", None)
            item.pop("evidenceId", None)
            item["citation"] = referenceMarker(source)
        if isinstance(record.get("coverage"), list):
            for entry in record["coverage"]:
                if "evidenceIds" in entry:
                    entry["citations"] = [markers[key] for key in entry.pop("evidenceIds") if key in markers]
    return record


def citationCall(call: dict) -> dict:
    args = call["args"]
    if call["name"] == "readKnowledge" and "retrievalId" in args and "evidenceId" in args:
        args = {**args, "citation": referenceMarker(args)}
        del args["retrievalId"], args["evidenceId"]
    elif call["name"] == "delegateTask" and isinstance(args.get("tasks"), list):
        tasks = []
        for task in args["tasks"]:
            if isinstance(task, dict) and isinstance(task.get("knowledgeRefs"), list):
                refs = [referenceMarker(ref) for ref in task["knowledgeRefs"]
                        if isinstance(ref, dict) and "retrievalId" in ref and "evidenceId" in ref]
                task = {**task, "knowledgeRefs": refs}
            tasks.append(task)
        args = {**args, "tasks": tasks}
    return {**call, "args": args}


class CitationAliases:
    """只对可信工具回执或显式委派的证据分配编号。检查点只保存已分配的映射。"""

    def __init__(self, state: dict):
        self.refs = dict(state.get("citationAliases", {}))
        self.names = {tuple(pair): name for name, pair in self.refs.items()}
        self.available = {(item["retrievalId"], item["evidenceId"])
                          for item in state.get("delegatedCitations", {}).get("refs", [])}
        for message in state.get("messages", []):
            if isinstance(message, ToolMessage):
                collectEvidence(message.name, message.content, self.available)

    def shortMarker(self, match: re.Match) -> str:
        pair = match.groups()
        if pair not in self.available:
            return unverified
        if pair not in self.names:
            name = f"E{len(self.refs) + 1}"
            self.names[pair] = name
            self.refs[name] = list(pair)
        return f"[{self.names[pair]}]"

    def project(self, messages: list[AnyMessage]) -> list[AnyMessage]:
        result = []
        for message in messages:
            update = {}
            if isinstance(message.content, str) and "[[knowledge:" in message.content:
                update["content"] = citationPattern.sub(self.shortMarker, message.content)
            if isinstance(message, AIMessage) and message.tool_calls:
                calls = json.dumps([citationCall(call) for call in message.tool_calls], ensure_ascii=False)
                update["tool_calls"] = json.loads(citationPattern.sub(self.shortMarker, calls))
                update["additional_kwargs"] = {key: value for key, value in message.additional_kwargs.items()
                                               if key not in {"tool_calls", "function_call"}}
            result.append(message.model_copy(update=update) if update else message)
        return result

    def restore(self, text: str) -> str:
        def replace(match: re.Match) -> str:
            pair = self.refs.get(match[1])
            return evidenceMarker(*pair) if pair else unverified

        return aliasPattern.sub(replace, citationPattern.sub(unverified, text))

    def reference(self, value: object) -> dict:
        if isinstance(value, str):
            match = aliasPattern.fullmatch(value)
            pair = self.refs.get(match[1] if match else value)
            if pair:
                return {"retrievalId": pair[0], "evidenceId": pair[1]}
        return {"citation": unverified}

    def restoreResponse(self, response: AIMessage) -> None:
        if isinstance(response.content, str):
            response.content = self.restore(response.content)
        response.additional_kwargs.pop("tool_calls", None)
        for call in response.tool_calls:
            args = call["args"]
            if call["name"] == "readKnowledge":
                args.pop("retrievalId", None)
                args.pop("evidenceId", None)
                args.update(self.reference(args.pop("citation", None)))
            if call["name"] == "delegateTask" and isinstance(args.get("tasks"), list):
                for task in args["tasks"]:
                    if not isinstance(task, dict):
                        continue
                    if isinstance(task.get("knowledgeRefs"), list):
                        task["knowledgeRefs"] = [self.reference(ref) for ref in task["knowledgeRefs"]]
                    for key in ("materials", "goal", "constraints", "expectedOutput"):
                        if isinstance(task.get(key), str):
                            task[key] = self.restore(task[key])


def messageCitations(connection, conversationId: UUID, content: str,
                     available: set[tuple[str, str]], searches: dict[str, dict], delegated: dict | None = None) -> list[dict]:
    citations = []
    seen = set()
    inherited = {(item["retrievalId"], item["evidenceId"]) for item in delegated["refs"]} if delegated else set()
    for retrievalId, evidenceId in citationPattern.findall(content):
        identity = (retrievalId, evidenceId)
        if identity in seen or (identity not in available and identity not in inherited):
            continue
        seen.add(identity)
        if retrievalId not in searches:
            owner = UUID(delegated["conversationId"]) if identity in inherited else conversationId
            row = connection.execute(select(knowledgeSearches).where(
                knowledgeSearches.c.id == UUID(retrievalId), knowledgeSearches.c.conversationId == owner,
            )).mappings().first()
            if row is None:
                continue
            searches[retrievalId] = dict(row)
        search = searches[retrievalId]
        evidence = next((item for item in search["response"]["evidence"] if item["evidenceId"] == evidenceId), None)
        evidence = evidence or search["pages"].get(evidenceId)
        if evidence:
            citations.append({"retrievalId": retrievalId, **{key: evidence[key] for key in (
                "evidenceId", "documentId", "versionId", "chunkId", "title", "versionNumber", "locator",
            )}})
    return citations
