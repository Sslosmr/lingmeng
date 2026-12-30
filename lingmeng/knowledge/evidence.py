"""先保留排序后的完整子段，再用剩余预算补上下文。"""

from bisect import bisect_left, bisect_right
from uuid import UUID, uuid5

from sqlalchemy import select
from sqlalchemy.engine import Connection

from lingmeng.agent.agentInputs import toolResultBytes
from lingmeng.apiErrors import ApiError
from lingmeng.knowledge.parsing import lineStarts, locator
from lingmeng.knowledge.service import readVersion
from lingmeng.models import knowledgeChunks


evidenceLimit = 8
expandedRangeLimit = 1600
neighborAllowance = 600


def nearbyRange(chunk: dict, parent: dict, blocks: list[dict]) -> tuple[int, int]:
    start, end = chunk["start"], chunk["end"]
    # ACT: 两侧各最多补一个完整结构块。超长块继续由分页回读，不跨父段或切断段落。
    leftIndex = bisect_left(blocks, start, key=lambda block: block["start"]) - 1
    rightIndex = bisect_right(blocks, end, key=lambda block: block["end"])
    additions = []
    if leftIndex >= 0 and blocks[leftIndex]["start"] >= parent["start"]:
        left = blocks[leftIndex]["start"]
        additions.append((start - left, left, end))
    if rightIndex < len(blocks) and blocks[rightIndex]["end"] <= parent["end"]:
        right = blocks[rightIndex]["end"]
        additions.append((right - end, start, right))
    remaining = min(neighborAllowance, expandedRangeLimit - (end - start))
    for length, newStart, newEnd in sorted(additions):
        if length <= remaining:
            start, end = min(start, newStart), max(end, newEnd)
            remaining -= length
    return start, end


def addContext(
    evidence: list[dict], result: dict, chunks: dict[str, dict], parents: dict[UUID, dict],
    versions: dict[UUID, dict], maxBytes: int, contextMode: str,
) -> list[dict]:
    startsByVersion = {}
    for original in evidence.copy():
        if original not in evidence:
            continue
        chunk = chunks[original["chunkId"]]
        parent = parents.get(chunk["parentId"])
        if parent is None:
            continue
        versionId = chunk["versionId"]
        version = versions[versionId]
        if versionId not in startsByVersion:
            startsByVersion[versionId] = lineStarts(version["content"])
        start, end = nearbyRange(chunk, parent, version["blocks"])
        ranges = [(start, end, "neighbor")]
        if contextMode == "parent" and parent["end"] - parent["start"] <= expandedRangeLimit:
            ranges.insert(0, (parent["start"], parent["end"], "parent"))
        for start, end, kind in ranges:
            # 同一父段的重叠证据合并，来源仍是一段连续原文。按原排名保留第一项身份。
            siblings = [item for item in evidence if chunks[item["chunkId"]]["parentId"] == chunk["parentId"]]
            while True:
                overlaps = [item for item in siblings if item["locator"]["start"] < end and item["locator"]["end"] > start]
                combined = (min(start, *(item["locator"]["start"] for item in overlaps)),
                            max(end, *(item["locator"]["end"] for item in overlaps)))
                if combined == (start, end):
                    break
                start, end = combined
            if len(overlaps) == 1 and (start, end) == (chunk["start"], chunk["end"]):
                continue
            if end - start > expandedRangeLimit:
                continue
            primary = min(overlaps, key=lambda item: item["rank"])
            matchedIds = [chunkId for item in sorted(overlaps, key=lambda item: item["rank"])
                          for chunkId in item.get("matchedChunkIds", [item["chunkId"]])]
            expanded = {
                **primary,
                "locator": locator(startsByVersion[versionId], start, end, chunk["locator"]["headingPath"], version["blocks"]),
                "content": version["content"][start:end],
                "contextKind": "parent" if (start, end) == (parent["start"], parent["end"]) else kind,
                "offset": start - parent["start"],
                "nextOffset": end - parent["start"] if end < parent["end"] else None,
            }
            if len(matchedIds) > 1:
                expanded["matchedChunkIds"] = matchedIds
            updated = [expanded if item is primary else item for item in evidence if item is primary or item not in overlaps]
            if toolResultBytes({**result, "evidence": updated}) + 512 <= maxBytes:
                evidence = updated
                break
    return evidence


def assembleEvidence(
    connection: Connection, projectId: UUID, retrievalId: UUID, result: dict, candidates: list[dict],
    chunks: dict[str, dict], versionMetadata: dict[UUID, dict], maxBytes: int, contextMode: str,
) -> list[dict]:
    versions = {}
    evidence = []
    for candidate in candidates[:evidenceLimit]:
        chunk = chunks[candidate["chunkId"]]
        versionId = chunk["versionId"]
        version = versionMetadata[versionId]
        if versionId not in versions:
            versions[versionId] = readVersion(connection, projectId, versionId)
        item = {
            **candidate, "evidenceId": str(uuid5(retrievalId, candidate["chunkId"])),
            "documentId": str(chunk["documentId"]), "versionId": str(versionId),
            "title": version["name"], "versionNumber": version["versionNumber"], "locator": chunk["locator"],
            "content": versions[versionId]["content"][chunk["start"]:chunk["end"]],
        }
        if toolResultBytes({**result, "evidence": [*evidence, item]}) + 512 > maxBytes:
            break
        evidence.append(item)
    if candidates and not evidence:
        raise ApiError(413, "knowledgeEvidenceTooLarge", "当前工具预算不足以返回一个完整证据片段")
    if contextMode == "chunk":
        return evidence

    parentIds = {chunks[item["chunkId"]]["parentId"] for item in evidence} - {None}
    if not parentIds:
        return evidence
    parents = {row.id: dict(row) for row in connection.execute(select(
        knowledgeChunks.c.id, knowledgeChunks.c.start, knowledgeChunks.c.end,
    ).where(knowledgeChunks.c.projectId == projectId, knowledgeChunks.c.id.in_(parentIds),
            knowledgeChunks.c.kind == "parent")).mappings()}
    return addContext(evidence, result, chunks, parents, versions, maxBytes, contextMode)
