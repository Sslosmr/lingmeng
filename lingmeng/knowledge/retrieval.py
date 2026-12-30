"""按固定版本清单召回、融合并存证。在线向量调用在数据库事务之外完成。"""

import asyncio
import hashlib
import heapq
import json
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future
from threading import Event, Lock
from uuid import UUID, uuid4, uuid5

import bm25s
from sqlalchemy import func, insert, literal_column, or_, select, update

from lingmeng.agent.agentInputs import textPage, toolResultBytes
from lingmeng.apiErrors import ApiError, required
from lingmeng.canvas.commandExecutor import readProject
from lingmeng.knowledge.embedding import embeddingProfile, normalizeQuery
from lingmeng.knowledge.evidence import assembleEvidence, evidenceLimit
from lingmeng.knowledge.lexical import lexicalTokens
from lingmeng.knowledge.parsing import lineStarts, locator, processingConfig
from lingmeng.knowledge.reranking import KnowledgeReranker, candidateText, rerankModel
from lingmeng.knowledge.schemas import ReadInput, SearchInput
from lingmeng.knowledge.service import KnowledgeService, readDocument, readVersion
from lingmeng.models import agentConversations, agentRuns, knowledgeChunks, knowledgeDocuments, knowledgeSearches, knowledgeVersions


def requestHash(request: ReadInput | SearchInput, legacyMode: bool = False) -> str:
    excluded = {"mode"} if legacyMode else set()
    if isinstance(request, SearchInput):
        # 默认值和旧协议含义相同，未完成的 R1/R2 调用仍可用原身份核实。
        if not request.rerank:
            excluded.add("rerank")
        if request.contextMode == "chunk":
            excluded.add("contextMode")
    return hashlib.sha256(request.model_dump_json(exclude=excluded).encode("utf-8")).hexdigest()


def conversationForRun(connection, projectId: UUID, runId: UUID | None) -> UUID | None:
    if runId is None:
        return None
    return required(connection.execute(select(agentRuns.c.conversationId).select_from(
        agentRuns.join(agentConversations),
    ).where(agentRuns.c.id == runId, agentConversations.c.projectId == projectId)).scalar_one_or_none())


def findEvidence(search: dict, evidenceId: UUID) -> dict:
    identity = str(evidenceId)
    evidence = next((item for item in search["response"]["evidence"] if item["evidenceId"] == identity), None)
    return required(evidence or search["pages"].get(identity))


def rankCandidates(routes: dict[str, list[tuple[UUID, float]]], mode: str) -> list[dict]:
    candidates = {}
    for channel, rows in routes.items():
        for rank, (chunkId, score) in enumerate(rows, 1):
            candidate = candidates.setdefault(chunkId, {"chunkId": str(chunkId), "score": 0, "matches": {}})
            candidate["matches"][channel] = {"rank": rank, "score": score}
            candidate["score"] += 1 / (60 + rank) if mode == "hybrid" else score
    ordered = sorted(candidates.values(), key=lambda item: (
        -item["score"], min(match["rank"] for match in item["matches"].values()), item["chunkId"],
    ))[:40]
    return [{**item, "rank": rank} for rank, item in enumerate(ordered, 1)]


class KnowledgeRetrieval:
    def __init__(self, service: KnowledgeService, reranker: KnowledgeReranker) -> None:
        self.service = service
        self.reranker = reranker
        self.cache: OrderedDict[tuple, dict] = OrderedDict()
        self.cacheLock = Lock()
        self.buildingIndexes: dict[tuple, Future] = {}

    async def search(self, projectId: UUID, request: SearchInput, maxBytes: int = 16384,
                     runId: UUID | None = None, callId: str | None = None) -> dict:
        stopped = Event()
        task = asyncio.create_task(asyncio.to_thread(self.searchSync, projectId, request, maxBytes, runId, callId, stopped))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            stopped.set()
            # 等待本次查询结束，避免取消后留下仍可写入结果的线程。
            await asyncio.gather(task, return_exceptions=True)
            raise

    def searchSync(self, projectId: UUID, request: SearchInput, maxBytes: int,
                   runId: UUID | None, callId: str | None, stopped: Event) -> dict:
        started = time.monotonic()

        def requireTime() -> None:
            if stopped.is_set() or time.monotonic() - started > 20:
                raise ApiError(408, "knowledgeSearchTimeout", "资料检索已停止或超过 20 秒，请缩小资料范围后重试")

        digest = requestHash(request)
        # 1. 只读取一次项目范围和发布清单。后续两路都使用这些不可变版本。
        with self.service.engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
            project = readProject(connection, projectId)
            conversationId = conversationForRun(connection, projectId, runId)
            if runId:
                previous = connection.execute(select(knowledgeSearches).where(
                    knowledgeSearches.c.runId == runId, knowledgeSearches.c.callId == callId,
                )).mappings().first()
                if previous:
                    legacyReplay = (not previous["details"] and "mode" not in request.model_fields_set
                                    and previous["requestHash"] == requestHash(request, legacyMode=True))
                    if previous["requestHash"] != digest and not legacyReplay:
                        raise ApiError(409, "knowledgeCallConflict", "同一检索调用不能更换参数")
                    return previous["response"]
            versions = [dict(row) for row in connection.execute(select(
                knowledgeDocuments.c.id.label("documentId"), knowledgeVersions.c.id.label("versionId"),
                knowledgeVersions.c.name, knowledgeVersions.c.versionNumber, knowledgeVersions.c.embeddingConfig,
            ).join(knowledgeVersions, knowledgeDocuments.c.activeVersionId == knowledgeVersions.c.id).where(
                knowledgeDocuments.c.projectId == projectId, knowledgeDocuments.c.disabledAt.is_(None),
            ).order_by(knowledgeDocuments.c.id)).mappings()]
            enabledIds = {row["documentId"] for row in versions}
            if request.documentIds and not set(request.documentIds).issubset(enabledIds):
                raise ApiError(422, "knowledgeScopeUnavailable", "选择的资料不属于本项目当前可检索范围")
            key = (projectId, project["knowledgeRevision"], processingConfig["analyzer"])
            with self.cacheLock:
                cached = self.cache.get(key)
            if cached is None:
                columns = [column for column in knowledgeChunks.c if column.name != "embedding"]
                chunks = [dict(row) for row in connection.execute(select(*columns).where(
                    knowledgeChunks.c.projectId == projectId,
                    knowledgeChunks.c.versionId.in_([row["versionId"] for row in versions]),
                    knowledgeChunks.c.kind == "chunk",
                ).order_by(knowledgeChunks.c.versionId, knowledgeChunks.c.ordinal)).mappings()]
            else:
                chunks = cached["chunks"]
        requireTime()

        scope = set(request.documentIds) if request.documentIds else enabledIds
        selected = [row for row in versions if row["documentId"] in scope]
        denseVersions = [row["versionId"] for row in selected if row["embeddingConfig"] == embeddingProfile]
        missing = [str(row["documentId"]) for row in selected if row["embeddingConfig"] != embeddingProfile]
        coverage = {"documentCount": len(selected), "denseDocumentCount": len(denseVersions)}
        routes = {}
        degraded = []
        usage = {}
        timings = {"snapshotMs": round((time.monotonic() - started) * 1000)}
        query = normalizeQuery(request.query)
        tokens = lexicalTokens(query)
        validQuery = bool(tokens)

        # 2. 两路独立召回。单路故障可以降级，范围与版本清单保持不变。
        if request.mode in {"hybrid", "bm25"}:
            routeStarted = time.monotonic()
            try:
                routes["bm25"] = self.bm25Candidates(key, chunks, tokens, scope, requireTime) if validQuery else []
            except ApiError as error:
                if request.mode == "bm25":
                    raise
                degraded.append(str(error))
            timings["bm25Ms"] = round((time.monotonic() - routeStarted) * 1000)
            requireTime()

        if request.mode in {"hybrid", "dense"}:
            if missing:
                degraded.append(f"{len(missing)} 份资料尚未完成匹配的向量处理，Dense 未覆盖这些资料")
            if not selected:
                routes["dense"] = []
            elif not denseVersions:
                if request.mode == "dense":
                    raise ApiError(409, "knowledgeDenseNotReady", "所选资料尚无可用向量，请先升级混合检索")
            else:
                routeStarted = time.monotonic()
                try:
                    if validQuery:
                        timeout = min(15, 20 - (time.monotonic() - started))
                        vector, usage = self.service.embeddings.query(query, stopped, max(0.1, timeout))
                        timings["embeddingMs"] = round((time.monotonic() - routeStarted) * 1000)
                        requireTime()
                        routes["dense"] = self.denseCandidates(projectId, denseVersions, vector)
                    else:
                        routes["dense"] = []
                except ApiError as error:
                    if request.mode == "dense":
                        raise
                    degraded.append(str(error))
                timings["denseMs"] = round((time.monotonic() - routeStarted) * 1000)
                requireTime()

        if request.mode == "exact":
            routeStarted = time.monotonic()
            routes["exact"] = self.exactCandidates(projectId, [row["versionId"] for row in selected], query) if validQuery else []
            timings["exactMs"] = round((time.monotonic() - routeStarted) * 1000)
        if not routes:
            raise ApiError(503, "knowledgeRetrievalUnavailable", "检索通道暂时不可用，请稍后重试")
        requireTime()

        # 3. 在同一份候选中重排，再装配原文证据；详情不占 Agent 的证据预算。
        candidates = rankCandidates(routes, request.mode)
        chunksById = {str(row["id"]): row for row in chunks}
        versionsById = {row["versionId"]: row for row in versions}
        rerankDetails = None
        if request.rerank:
            rerankStarted = time.monotonic()
            timeout = min(5, 20 - (rerankStarted - started) - 2)
            candidates, rerankDetails = self.rerank(
                request.query.strip(), candidates, chunksById, versionsById, timeout, stopped, degraded,
            )
            timings["rerankMs"] = round((time.monotonic() - rerankStarted) * 1000)
        requireTime()

        retrievalId = uuid5(runId, f"knowledge:{callId}") if runId else uuid4()
        result = {"retrievalId": str(retrievalId), "knowledgeRevision": project["knowledgeRevision"],
                  "mode": request.mode, "channels": list(routes), "coverage": coverage,
                  "evidence": [], "omittedCount": len(candidates), "degradedReasons": degraded,
                  "query": request.query, "elapsedMs": 0}
        if request.rerank:
            result["reranked"] = rerankDetails["status"] == "applied"
        if request.contextMode != "chunk":
            result["contextMode"] = request.contextMode
        evidenceStarted = time.monotonic()
        with self.service.engine.connect() as connection:
            result["evidence"] = assembleEvidence(
                connection, projectId, retrievalId, result, candidates, chunksById, versionsById, maxBytes, request.contextMode,
            )
        result["omittedCount"] -= sum(len(item.get("matchedChunkIds", [item["chunkId"]])) for item in result["evidence"])
        timings["evidenceMs"] = round((time.monotonic() - evidenceStarted) * 1000)
        result["elapsedMs"] = round((time.monotonic() - started) * 1000)

        candidateDetails = []
        for candidate in candidates:
            chunk = chunksById[candidate["chunkId"]]
            version = versionsById[chunk["versionId"]]
            candidateDetails.append({**candidate, "title": version["name"], "versionId": str(chunk["versionId"]),
                                     "locator": chunk["locator"], "preview": chunk["searchText"][:180]})
        details = {
            "normalizedQuery": query, "coverage": {**coverage, "denseMissingDocumentIds": missing},
            "versionManifest": [{**row, "documentId": str(row["documentId"]), "versionId": str(row["versionId"])} for row in selected],
            "config": {"mode": request.mode, "candidateLimit": 40, "rrfConstant": 60, "evidenceLimit": evidenceLimit,
                       "contextMode": request.contextMode,
                       "embedding": embeddingProfile, "analyzer": processingConfig["analyzer"], "exactLimit": 20,
                       "bm25": {"method": "lucene", "k1": 1.2, "b": 0.75}},
            "timings": {**timings, "totalMs": result["elapsedMs"]}, "usage": usage,
            "routes": {name: [{"chunkId": str(chunkId), "rank": rank, "score": score}
                              for rank, (chunkId, score) in enumerate(rows, 1)] for name, rows in routes.items()},
            "candidates": candidateDetails,
            "evidenceBytes": toolResultBytes(result),
        }
        if rerankDetails is not None:
            details["rerank"] = rerankDetails
        # 4. 完成结果与实际返回的证据同事务落库。重做同一工具调用时直接读原回执。
        requireTime()
        with self.service.engine.begin() as connection:
            connection.execute(insert(knowledgeSearches).values(
                id=retrievalId, projectId=projectId, conversationId=conversationId, runId=runId, callId=callId,
                requestHash=digest, query=request.query, versionIds=[str(row["versionId"]) for row in selected],
                response=result, details=details,
            ))
        return result

    def rerank(
        self, query: str, candidates: list[dict], chunks: dict[str, dict], versions: dict[UUID, dict],
        timeout: float, stopped: Event, degraded: list[str],
    ) -> tuple[list[dict], dict]:
        details = {"model": rerankModel, "candidateCount": len(candidates), "status": "skipped"}
        if len(candidates) < 2:
            return candidates, {**details, "reason": "有效候选少于两条"}
        if timeout < 0.5:
            reason = "检索剩余时间不足，保留原候选顺序"
            degraded.append(reason)
            return candidates, {**details, "reason": reason}

        documents = []
        for candidate in candidates:
            chunk = chunks[candidate["chunkId"]]
            documents.append(candidateText(chunk, versions[chunk["versionId"]]["name"]))
        try:
            scores, usage = self.reranker.score(query, documents, timeout, stopped)
        except ApiError as error:
            reason = f"{error}，保留原候选顺序"
            degraded.append(reason)
            return candidates, {**details, "status": "fallback", "reason": reason}

        # 分数相同保留 RRF 顺序。原分数和名次随这批候选一起保存。
        ordered = sorted(zip(candidates, scores, strict=True), key=lambda item: -item[1])
        ranked = [{**item, "retrievalRank": item["rank"], "rerankScore": score, "rank": rank}
                  for rank, (item, score) in enumerate(ordered, 1)]
        return ranked, {**details, "status": "applied", "usage": usage}

    def bm25Index(self, key: tuple, chunks: list[dict], requireTime: Callable[[], None]) -> dict:
        with self.cacheLock:
            cached = self.cache.get(key)
            if cached is not None:
                self.cache.move_to_end(key)
                return cached
            pending = self.buildingIndexes.get(key)
            build = pending is None
            if pending is None:
                pending = self.buildingIndexes[key] = Future()
        if not build:
            while not pending.done():
                requireTime()
                try:
                    return pending.result(timeout=0.1)
                except TimeoutError:
                    continue
            return pending.result()

        try:
            index = None
            if any(chunk["lexicalTokens"] for chunk in chunks):
                index = bm25s.BM25(method="lucene", k1=1.2, b=0.75)
                index.index([chunk["lexicalTokens"] for chunk in chunks], show_progress=False)
            size = sum(len(json.dumps(chunk, ensure_ascii=False, default=str).encode("utf-8")) * 3 for chunk in chunks)
            if index:
                size += sum(value.nbytes for value in index.scores.values() if hasattr(value, "nbytes"))
            if size > 128 * 1024 * 1024:
                raise ApiError(413, "knowledgeIndexTooLarge", "BM25 索引超过当前内存预算，请停用部分资料")
            cached = {"index": index, "chunks": chunks, "size": size}
            with self.cacheLock:
                # ACT: 缓存最多两份、估算合计 128 MiB，进行中的查询保留自己的版本引用。
                while self.cache and (len(self.cache) >= 2 or sum(value["size"] for value in self.cache.values()) + size > 128 * 1024 * 1024):
                    self.cache.popitem(last=False)
                self.cache[key] = cached
            pending.set_result(cached)
            return cached
        except Exception as error:
            pending.set_exception(error)
            raise
        finally:
            with self.cacheLock:
                del self.buildingIndexes[key]

    def bm25Candidates(self, key: tuple, chunks: list[dict], tokens: list[str], scope: set[UUID],
                       requireTime: Callable[[], None]) -> list[tuple[UUID, float]]:
        cached = self.bm25Index(key, chunks, requireTime)
        requireTime()
        chunks = cached["chunks"]
        index = cached["index"]
        known = [token for token in tokens if index and token in index.vocab_dict]
        if not known:
            return []
        scores = index.get_scores(known)
        positions = heapq.nlargest(40, (position for position, chunk in enumerate(chunks)
                                       if chunk["documentId"] in scope and scores[position] > 0),
                                   key=lambda position: (float(scores[position]), -position))
        return [(chunks[position]["id"], float(scores[position])) for position in positions]

    def denseCandidates(self, projectId: UUID, versionIds: list[UUID], vector: list[float]) -> list[tuple[UUID, float]]:
        # ACT: 当前规模先精确扫描过滤后的向量；取得真实容量数据后再评估 HNSW。
        distance = knowledgeChunks.c.embedding.cosine_distance(vector)
        with self.service.engine.connect() as connection:
            rows = connection.execute(select(knowledgeChunks.c.id, distance.label("distance")).where(
                knowledgeChunks.c.projectId == projectId, knowledgeChunks.c.versionId.in_(versionIds),
                knowledgeChunks.c.kind == "chunk", knowledgeChunks.c.embedding.is_not(None),
            ).order_by(distance, knowledgeChunks.c.id).limit(40))
            return [(row.id, float(1 - row.distance)) for row in rows]

    def exactCandidates(self, projectId: UUID, versionIds: list[UUID], query: str) -> list[tuple[UUID, float]]:
        # 只匹配真实正文范围或资料标题。strpos 的参数是字面短语，% 和 _ 不会变成通配符。
        body = func.substr(knowledgeVersions.c.content, knowledgeChunks.c.start + 1,
                           knowledgeChunks.c.end - knowledgeChunks.c.start)

        def normalized(column):
            return func.lower(func.regexp_replace(func.normalize(column, literal_column("NFKC")), r"\s+", " ", "g"))

        with self.service.engine.connect() as connection:
            rows = connection.execute(select(knowledgeChunks.c.id).join(
                knowledgeVersions, knowledgeChunks.c.versionId == knowledgeVersions.c.id,
            ).where(
                knowledgeChunks.c.projectId == projectId, knowledgeChunks.c.versionId.in_(versionIds),
                knowledgeChunks.c.kind == "chunk",
                or_(func.strpos(normalized(body), query) > 0, func.strpos(normalized(knowledgeVersions.c.name), query) > 0),
            ).order_by(knowledgeChunks.c.versionId, knowledgeChunks.c.ordinal).limit(20))
            return [(row.id, 1.0) for row in rows]

    def getSearch(self, projectId: UUID, retrievalId: UUID) -> dict:
        with self.service.engine.connect() as connection:
            row = required(connection.execute(select(knowledgeSearches.c.response, knowledgeSearches.c.details).where(
                knowledgeSearches.c.id == retrievalId, knowledgeSearches.c.projectId == projectId,
            )).mappings().first())
            return {**row["response"], "details": row["details"]}

    def getEvidence(self, projectId: UUID, retrievalId: UUID, evidenceId: UUID) -> dict:
        with self.service.engine.connect() as connection:
            search = required(connection.execute(select(knowledgeSearches).where(
                knowledgeSearches.c.id == retrievalId, knowledgeSearches.c.projectId == projectId,
            )).mappings().first())
            evidence = findEvidence(search, evidenceId)
            document = readDocument(connection, projectId, UUID(evidence["documentId"]))
            return {**evidence, "retrievalId": str(retrievalId),
                    "isCurrent": str(document["activeVersionId"]) == evidence["versionId"] and not document["disabledAt"],
                    "availability": "disabled" if document["disabledAt"] else "available"}

    def read(self, projectId: UUID, request: ReadInput, maxBytes: int, runId: UUID, callId: str) -> dict:
        with self.service.engine.begin() as connection:
            conversationId = conversationForRun(connection, projectId, runId)
            search = required(connection.execute(select(knowledgeSearches).where(
                knowledgeSearches.c.id == request.retrievalId, knowledgeSearches.c.projectId == projectId,
                knowledgeSearches.c.conversationId == conversationId,
            ).with_for_update()).mappings().first())
            identity = f"{runId}:{callId}"
            receipts = dict(search["readReceipts"])
            if identity in receipts:
                if receipts[identity]["requestHash"] != requestHash(request):
                    raise ApiError(409, "knowledgeCallConflict", "同一回读调用不能更换参数")
                return receipts[identity]["response"]
            evidence = findEvidence(search, request.evidenceId)
            version = readVersion(connection, projectId, UUID(evidence["versionId"]))
            document = readDocument(connection, projectId, version["documentId"])
            chunk = required(connection.execute(select(knowledgeChunks).where(
                knowledgeChunks.c.id == UUID(evidence["chunkId"]), knowledgeChunks.c.versionId == version["id"],
            )).mappings().first())
            if chunk["parentId"]:
                chunk = required(connection.execute(select(knowledgeChunks).where(
                    knowledgeChunks.c.id == chunk["parentId"], knowledgeChunks.c.versionId == version["id"],
                )).mappings().first())
            content = version["content"][chunk["start"]:chunk["end"]]
            if request.offset > len(content):
                raise ApiError(422, "invalidOffset", "读取位置超出父段或小节范围")
            pageId = uuid5(request.retrievalId, identity)
            page = textPage({"retrievalId": str(request.retrievalId), "evidenceId": str(pageId),
                             "documentId": str(document["id"]), "versionId": str(version["id"]),
                             "chunkId": evidence["chunkId"], "title": version["name"], "versionNumber": version["versionNumber"],
                             "locator": chunk["locator"], "rangeStart": chunk["start"],
                             "isCurrent": document["activeVersionId"] == version["id"] and not document["disabledAt"],
                             "availability": "disabled" if document["disabledAt"] else "available"},
                            content, request.offset, request.limit, maxBytes - 512)
            page["locator"] = locator(lineStarts(version["content"]), chunk["start"] + request.offset,
                                      chunk["start"] + page["end"], chunk["locator"]["headingPath"], version["blocks"])
            pages = dict(search["pages"])
            if len(receipts) >= 256:
                raise ApiError(409, "knowledgeReadLimit", "本次搜索已回读 256 页，请重新检索所需资料")
            pages[str(pageId)] = page
            receipts[identity] = {"requestHash": requestHash(request), "response": page}
            connection.execute(update(knowledgeSearches).where(knowledgeSearches.c.id == request.retrievalId).values(
                pages=pages, readReceipts=receipts,
            ))
            return page
