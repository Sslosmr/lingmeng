"""业务表结构声明，使用 SQLAlchemy Core 的 Table/Column，未使用 ORM 实体类。

Column 描述一列；nullable=False 表示必填；ForeignKey 约束引用关系；
UniqueConstraint 防止重复身份；CheckConstraint 是数据库层的业务规则。
这里的声明不会修改数据库，实际建表和升级由 migrations 中的显式迁移完成。
"""

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Double,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from pgvector.sqlalchemy import VECTOR


# metadata 收集本模块的全部表定义，供业务查询和迁移工具引用。
metadata = MetaData()
# 前端 JavaScript 能精确表示的最大整数，版本号和事件序号不能越过它。
safeInteger = 9007199254740991


def timestamps() -> list[Column]:
    # 每次调用创建新的列；*timestamps() 将这两列展开为 Table 的位置参数。
    # server_default 由数据库填入，func.now() 表示数据库时间函数。
    return [
        Column("createdAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
        Column("updatedAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
    ]


# 项目持有统一事件序号；项目内写操作先锁定这一行，保证事件有确定顺序。
projects = Table(
    "projects",
    metadata,
    Column("id", UUID, primary_key=True),
    Column("name", String(200), nullable=False),
    Column("eventSequence", BigInteger, nullable=False, server_default="0"),
    Column("knowledgeRevision", BigInteger, nullable=False, server_default="0"),
    Column("agentMemoryEnabled", Boolean, nullable=False, server_default="true"),
    *timestamps(),
    CheckConstraint('"eventSequence" BETWEEN 0 AND 9007199254740991', name="projectSequenceRange"),
    CheckConstraint("length(btrim(name)) BETWEEN 1 AND 200", name="projectNameLength"),
)

# revision 表示画布结构/配置/输出的版本，正文另有独立版本。
canvases = Table(
    "canvases",
    metadata,
    Column("id", UUID, primary_key=True),
    Column("projectId", UUID, ForeignKey("projects.id"), nullable=False),
    Column("name", String(200), nullable=False),
    Column("revision", BigInteger, nullable=False, server_default="1"),
    *timestamps(),
    UniqueConstraint("projectId", "id", name="canvasProjectIdentity"),
    CheckConstraint("revision BETWEEN 1 AND 9007199254740991", name="canvasRevisionRange"),
    CheckConstraint("length(btrim(name)) BETWEEN 1 AND 200", name="canvasNameLength"),
)

# config 只保存节点配置。deletedAt 用于软删除，任务历史和资源仍可保留。
canvasNodes = Table(
    "canvasNodes",
    metadata,
    Column("id", UUID, primary_key=True),
    Column("canvasId", UUID, ForeignKey("canvases.id"), nullable=False),
    Column("type", String(64), nullable=False),
    Column("label", String(200), nullable=False),
    Column("x", Double, nullable=False),
    Column("y", Double, nullable=False),
    Column("config", JSONB, nullable=False),
    Column("configRevision", BigInteger, nullable=False, server_default="1"),
    Column("activeJobId", UUID),
    Column("deletedAt", DateTime(timezone=True)),
    *timestamps(),
    UniqueConstraint("canvasId", "id", name="nodeCanvasIdentity"),
    CheckConstraint('"configRevision" BETWEEN 1 AND 9007199254740991', name="nodeConfigRevisionRange"),
    CheckConstraint("jsonb_typeof(config) = 'object'", name="nodeConfigObject"),
    CheckConstraint(
        "x BETWEEN -1000000 AND 1000000 AND y BETWEEN -1000000 AND 1000000",
        name="nodePositionRange",
    ),
    CheckConstraint("length(btrim(label)) BETWEEN 1 AND 200", name="nodeLabelLength"),
)

# 组合外键保证两端节点属于同一画布；端点唯一约束防止重复连线。
canvasEdges = Table(
    "canvasEdges",
    metadata,
    Column("id", UUID, primary_key=True),
    Column("canvasId", UUID, ForeignKey("canvases.id"), nullable=False),
    Column("sourceNodeId", UUID, nullable=False),
    Column("sourceHandle", String(32), nullable=False),
    Column("targetNodeId", UUID, nullable=False),
    Column("targetHandle", String(32), nullable=False),
    Column("createdAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
    ForeignKeyConstraint(["canvasId", "sourceNodeId"], ["canvasNodes.canvasId", "canvasNodes.id"]),
    ForeignKeyConstraint(["canvasId", "targetNodeId"], ["canvasNodes.canvasId", "canvasNodes.id"]),
    UniqueConstraint(
        "canvasId", "sourceNodeId", "sourceHandle", "targetNodeId", "targetHandle",
        name="edgeEndpoints",
    ),
    CheckConstraint('"sourceNodeId" <> "targetNodeId"', name="edgeNotSelf"),
)
Index("canvasProject", canvases.c.projectId)
Index("nodeCanvas", canvasNodes.c.canvasId)
Index("edgeCanvasTarget", canvasEdges.c.canvasId, canvasEdges.c.targetNodeId)
# 文本正文独立保存，避免改动长正文时覆盖整份画布；按 UTF-8 字节限制大小。
nodeDocuments = Table(
    "nodeDocuments",
    metadata,
    Column("id", UUID, primary_key=True),
    Column("nodeId", UUID, ForeignKey("canvasNodes.id"), nullable=False, unique=True),
    Column("format", String(32), nullable=False, server_default="markdown"),
    Column("content", Text, nullable=False, server_default=""),
    Column("revision", BigInteger, nullable=False, server_default="1"),
    *timestamps(),
    CheckConstraint("revision BETWEEN 1 AND 9007199254740991", name="documentRevisionRange"),
    CheckConstraint("format = 'markdown'", name="documentFormat"),
    CheckConstraint("octet_length(content) <= 1048576", name="documentContentSize"),
    UniqueConstraint("nodeId", "id", name="documentNodeIdentity"),
)

# 命令回执记录请求摘要与响应。相同 commandId 重试时可返回原结果。
commandReceipts = Table(
    "commandReceipts",
    metadata,
    Column("scopeKey", String(64), primary_key=True),
    Column("commandId", UUID, primary_key=True),
    Column("operation", String(64), nullable=False),
    Column("requestHash", String(64), nullable=False),
    Column("httpStatus", Integer),
    Column("response", JSONB),
    Column("projectId", UUID, ForeignKey("projects.id")),
    Column("createdAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

# 每条事件与相应业务修改在同一事务中写入，供前端按 sequence 增量补读。
projectEvents = Table(
    "projectEvents",
    metadata,
    Column("projectId", UUID, ForeignKey("projects.id"), primary_key=True),
    Column("sequence", BigInteger, primary_key=True),
    Column("type", String(64), nullable=False),
    Column("payload", JSONB, nullable=False),
    Column("createdAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("sequence BETWEEN 1 AND 9007199254740991", name="eventSequenceRange"),
)

agentConversations = Table(
    "agentConversations",
    metadata,
    Column("id", UUID, primary_key=True),
    Column("projectId", UUID, ForeignKey("projects.id"), nullable=False),
    Column("name", String(200), nullable=False),
    *timestamps(),
    UniqueConstraint("projectId", "id", name="agentConversationProjectIdentity"),
    CheckConstraint("length(btrim(name)) BETWEEN 1 AND 200", name="agentConversationNameLength"),
)

agentRuns = Table(
    "agentRuns",
    metadata,
    Column("id", UUID, primary_key=True),
    Column("conversationId", UUID, ForeignKey("agentConversations.id"), nullable=False),
    Column("parentRunId", UUID, ForeignKey("agentRuns.id", name="agentRunParentIdentity")),
    Column("requestId", UUID, nullable=False),
    Column("requestHash", String(64), nullable=False),
    Column("canvasId", UUID, ForeignKey("canvases.id"), nullable=False),
    Column("prompt", Text, nullable=False),
    Column("status", String(24), nullable=False),
    Column("modelCalls", Integer, nullable=False, server_default="0"),
    Column("toolCalls", Integer, nullable=False, server_default="0"),
    Column("modelLimit", Integer, server_default="50"),
    Column("toolLimit", Integer, server_default="50"),
    Column("requestedMode", String(12), nullable=False, server_default="auto"),
    Column("waitId", String(200)),
    Column("waitQuestion", Text),
    Column("waitPayload", JSONB),
    Column("planning", JSONB),
    Column("context", JSONB),
    Column("pendingResume", JSONB),
    Column("resumeHistory", JSONB, nullable=False, server_default="[]"),
    Column("error", Text),
    *timestamps(),
    UniqueConstraint("conversationId", "requestId", name="agentRunRequestIdentity"),
    CheckConstraint("status IN ('accepted', 'running', 'waiting', 'paused', 'completed', 'cancelled')", name="agentRunStatus"),
    CheckConstraint("octet_length(prompt) <= 32768", name="agentRunPromptLength"),
    CheckConstraint('"modelCalls" >= 0 AND "toolCalls" >= 0', name="agentRunCallCounts"),
    CheckConstraint("\"requestedMode\" IN ('auto', 'direct', 'planned')", name="agentRunRequestedMode"),
)

agentMessages = Table(
    "agentMessages",
    metadata,
    Column("id", UUID, primary_key=True),
    Column("conversationId", UUID, ForeignKey("agentConversations.id"), nullable=False),
    Column("runId", UUID, ForeignKey("agentRuns.id"), nullable=False),
    Column("graphMessageId", String(200), nullable=False),
    Column("position", Integer, nullable=False),
    Column("role", String(16), nullable=False),
    Column("content", Text, nullable=False),
    Column("inputSnapshot", JSONB),
    Column("citations", JSONB, nullable=False, server_default="[]"),
    Column("toolName", String(80)),
    Column("toolArgs", JSONB),
    Column("toolCallId", String(200)),
    Column("createdAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
    UniqueConstraint("conversationId", "graphMessageId", name="agentMessageGraphIdentity"),
    UniqueConstraint("conversationId", "position", name="agentMessagePosition"),
    CheckConstraint("role IN ('user', 'assistant', 'tool')", name="agentMessageRole"),
)
Index("agentConversationProject", agentConversations.c.projectId, agentConversations.c.updatedAt)
Index("agentRunConversation", agentRuns.c.conversationId, agentRuns.c.createdAt)
Index("agentRunParent", agentRuns.c.parentRunId)
Index("agentMessageConversation", agentMessages.c.conversationId, agentMessages.c.createdAt)

agentAttachments = Table(
    "agentAttachments",
    metadata,
    Column("id", UUID, primary_key=True),
    Column("projectId", UUID, ForeignKey("projects.id"), nullable=False),
    Column("requestId", UUID, nullable=False),
    Column("name", String(200), nullable=False),
    Column("format", String(8), nullable=False),
    Column("content", Text, nullable=False),
    Column("sha256", String(64), nullable=False),
    Column("byteSize", Integer, nullable=False),
    Column("createdAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
    UniqueConstraint("projectId", "requestId", name="agentAttachmentRequestIdentity"),
    CheckConstraint("format IN ('txt', 'md')", name="agentAttachmentFormat"),
    CheckConstraint('octet_length(content) <= 1048576 AND "byteSize" <= 1048576', name="agentAttachmentSize"),
)

# 文档与版本分开：新目标构建失败不会改变上一份可检索版本。
knowledgeDocuments = Table(
    "knowledgeDocuments", metadata,
    Column("id", UUID, primary_key=True),
    Column("projectId", UUID, ForeignKey("projects.id"), nullable=False),
    Column("title", String(200), nullable=False),
    Column("sourceType", String(24), nullable=False),
    Column("latestVersionId", UUID, nullable=False),
    Column("activeVersionId", UUID),
    Column("disabledAt", DateTime(timezone=True)),
    *timestamps(),
    UniqueConstraint("projectId", "id", name="knowledgeDocumentProjectIdentity"),
)
knowledgeVersions = Table(
    "knowledgeVersions", metadata,
    Column("id", UUID, primary_key=True),
    Column("projectId", UUID, nullable=False),
    Column("documentId", UUID, nullable=False),
    Column("versionNumber", Integer, nullable=False),
    Column("name", String(200), nullable=False),
    Column("format", String(8), nullable=False),
    Column("sourceIdentity", JSONB, nullable=False),
    Column("storageKey", String(300), nullable=False),
    Column("sha256", String(64), nullable=False),
    Column("byteSize", Integer, nullable=False),
    Column("content", Text),
    Column("blocks", JSONB),
    Column("parseReport", JSONB, nullable=False, server_default="{}"),
    Column("processingConfig", JSONB, nullable=False),
    Column("embeddingConfig", JSONB),
    Column("embeddedChunkCount", Integer, nullable=False, server_default="0"),
    Column("embeddingUsage", JSONB, nullable=False, server_default="{}"),
    Column("status", String(24), nullable=False),
    Column("phase", String(24), nullable=False),
    Column("progress", Integer, nullable=False, server_default="0"),
    Column("chunkCount", Integer, nullable=False, server_default="0"),
    Column("error", Text),
    *timestamps(),
    ForeignKeyConstraint(["projectId", "documentId"], ["knowledgeDocuments.projectId", "knowledgeDocuments.id"]),
    UniqueConstraint("documentId", "versionNumber", name="knowledgeVersionNumber"),
    UniqueConstraint("projectId", "documentId", "id", name="knowledgeVersionIdentity"),
    CheckConstraint("status IN ('pending', 'running', 'needsReview', 'ready', 'failed', 'interrupted', 'cancelled')", name="knowledgeVersionStatus"),
    CheckConstraint("progress BETWEEN 0 AND 100 AND \"chunkCount\" >= 0", name="knowledgeVersionProgress"),
    CheckConstraint('"embeddedChunkCount" >= 0', name="knowledgeEmbeddingProgress"),
)
knowledgeChunks = Table(
    "knowledgeChunks", metadata,
    Column("id", UUID, primary_key=True),
    Column("projectId", UUID, nullable=False),
    Column("documentId", UUID, nullable=False),
    Column("versionId", UUID, nullable=False),
    Column("parentId", UUID),
    Column("kind", String(16), nullable=False),
    Column("ordinal", Integer, nullable=False),
    Column("start", Integer, nullable=False),
    Column("end", Integer, nullable=False),
    Column("searchText", Text, nullable=False),
    Column("lexicalTokens", JSONB, nullable=False),
    Column("locator", JSONB, nullable=False),
    Column("contentHash", String(64), nullable=False),
    Column("embedding", VECTOR(1024)),
    ForeignKeyConstraint(["projectId", "documentId", "versionId"], ["knowledgeVersions.projectId", "knowledgeVersions.documentId", "knowledgeVersions.id"]),
    UniqueConstraint("versionId", "kind", "ordinal", name="knowledgeChunkOrdinal"),
    CheckConstraint("kind IN ('parent', 'chunk') AND start >= 0 AND \"end\" > start", name="knowledgeChunkRange"),
    CheckConstraint("embedding IS NULL OR kind = 'chunk'", name="knowledgeChunkEmbedding"),
)
Index("knowledgeChunkVersion", knowledgeChunks.c.versionId)
knowledgeSearches = Table(
    "knowledgeSearches", metadata,
    Column("id", UUID, primary_key=True),
    Column("projectId", UUID, ForeignKey("projects.id"), nullable=False),
    Column("conversationId", UUID),
    Column("runId", UUID, ForeignKey("agentRuns.id")),
    Column("callId", String(200)),
    Column("requestHash", String(64), nullable=False),
    Column("query", Text, nullable=False),
    Column("versionIds", JSONB, nullable=False),
    Column("response", JSONB, nullable=False),
    # 搜索原响应不可变；补读页面和已完成读取回执单独追加。
    Column("details", JSONB, nullable=False, server_default="{}"),
    Column("pages", JSONB, nullable=False, server_default="{}"),
    Column("readReceipts", JSONB, nullable=False, server_default="{}"),
    Column("createdAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
    ForeignKeyConstraint(["projectId", "conversationId"], ["agentConversations.projectId", "agentConversations.id"]),
    UniqueConstraint("runId", "callId", name="knowledgeSearchCall"),
)

# 生成任务保存冻结输入和可恢复状态；各字段含义见 generation.py 顶部说明。
generationJobs = Table(
    "generationJobs",
    metadata,
    Column("id", UUID, primary_key=True),
    Column("projectId", UUID, nullable=False),
    Column("canvasId", UUID, nullable=False),
    Column("nodeId", UUID, nullable=False),
    Column("providerConnectionId", String(64), nullable=False),
    Column("inputSnapshot", JSONB, nullable=False),
    Column("status", String(32), nullable=False),
    Column("phase", String(32), nullable=False),
    Column("waitReason", String(64)),
    Column("verificationReason", String(64)),
    Column("recoveryAction", String(32)),
    Column("stateVersion", BigInteger, nullable=False, server_default="1"),
    Column("stepVersion", BigInteger, nullable=False, server_default="1"),
    Column("nextAction", String(32)),
    Column("nextRunAt", DateTime(timezone=True)),
    Column("executionToken", UUID),
    Column("leaseUntil", DateTime(timezone=True)),
    Column("submitIntentAt", DateTime(timezone=True)),
    Column("providerTaskId", String(200)),
    Column("providerAcceptedAt", DateTime(timezone=True)),
    Column("cancelRequestedAt", DateTime(timezone=True)),
    Column("attempts", JSONB, nullable=False, server_default="{}"),
    Column("providerResult", JSONB),
    Column("preparedReferences", JSONB, nullable=False, server_default="[]"),
    Column("plannedAssetId", UUID),
    Column("resultAssetId", UUID),
    Column("progress", Integer, nullable=False, server_default="0"),
    Column("errorCode", String(64)),
    Column("errorMessage", String(300)),
    Column("completedAt", DateTime(timezone=True)),
    *timestamps(),
    ForeignKeyConstraint(["projectId", "canvasId"], ["canvases.projectId", "canvases.id"]),
    ForeignKeyConstraint(["canvasId", "nodeId"], ["canvasNodes.canvasId", "canvasNodes.id"]),
    UniqueConstraint("projectId", "id", name="jobProjectIdentity"),
    UniqueConstraint("nodeId", "id", name="jobNodeIdentity"),
    UniqueConstraint("providerConnectionId", "providerTaskId", name="providerTaskIdentity"),
    CheckConstraint(
        "status IN ('queued','running','waiting','cancelling','succeeded','failed','cancelled')",
        name="jobStatus",
    ),
    CheckConstraint(
        '"stateVersion" BETWEEN 1 AND 9007199254740991 AND "stepVersion" BETWEEN 1 AND 9007199254740991',
        name="jobVersionRange",
    ),
    CheckConstraint(
        '"nextAction" IS NULL OR "nextAction" IN (\'prepare\',\'submit\',\'query\',\'persist\',\'cancel\',\'verify\')',
        name="jobAction",
    ),
    CheckConstraint('("nextAction" IS NULL) = ("nextRunAt" IS NULL)', name="jobDueAction"),
    CheckConstraint('("executionToken" IS NULL) = ("leaseUntil" IS NULL)', name="jobLeasePair"),
    CheckConstraint('jsonb_typeof("preparedReferences") = \'array\'', name="jobPreparedReferences"),
    CheckConstraint("progress BETWEEN 0 AND 100", name="jobProgressRange"),
)

# waiting 仍占活动名额，避免把恢复原任务误操作成再次付费生成。
Index(
    "oneActiveJobPerNode",
    generationJobs.c.nodeId,
    unique=True,
    postgresql_where=generationJobs.c.status.in_(["queued", "running", "waiting", "cancelling"]),
)
Index("jobDue", generationJobs.c.nextRunAt)

# outbox 是待投递记录。它与任务在同一事务中写入，发布器再发送队列消息。
taskOutbox = Table(
    "taskOutbox",
    metadata,
    Column("id", UUID, primary_key=True),
    Column("jobId", UUID, ForeignKey("generationJobs.id"), nullable=False),
    Column("stepVersion", BigInteger, nullable=False),
    Column("action", String(32), nullable=False),
    Column("availableAt", DateTime(timezone=True), nullable=False),
    Column("retryAt", DateTime(timezone=True), nullable=False),
    Column("publishStatus", String(32), nullable=False, server_default="pending"),
    Column("publishToken", UUID),
    Column("publishLeaseUntil", DateTime(timezone=True)),
    Column("publishedAt", DateTime(timezone=True)),
    Column("attempts", Integer, nullable=False, server_default="0"),
    Column("errorCode", String(64)),
    Column("errorMessage", String(300)),
    *timestamps(),
    UniqueConstraint("jobId", "stepVersion", name="outboxJobStep"),
    CheckConstraint('"stepVersion" BETWEEN 1 AND 9007199254740991', name="outboxVersionRange"),
    CheckConstraint(
        '"publishStatus" IN (\'pending\',\'publishing\',\'published\',\'blocked\')',
        name="outboxStatus",
    ),
)
Index("outboxDue", taskOutbox.c.retryAt, taskOutbox.c.publishStatus)

# 这里只存资源元数据；二进制放在 media 目录，storageKey 是内部相对路径。
assets = Table(
    "assets",
    metadata,
    Column("id", UUID, primary_key=True),
    Column("projectId", UUID, ForeignKey("projects.id"), nullable=False),
    Column("sourceJobId", UUID),
    Column("mediaType", String(8), nullable=False, server_default="image"),
    Column("storageKey", String(300), nullable=False, unique=True),
    Column("mimeType", String(32), nullable=False),
    Column("byteSize", BigInteger, nullable=False),
    Column("sha256", String(64), nullable=False),
    Column("width", Integer),
    Column("height", Integer),
    Column("duration", Double),
    Column("videoCodec", String(32)),
    Column("audioCodec", String(32)),
    Column("sampleRate", Integer),
    Column("channels", Integer),
    Column("createdAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
    ForeignKeyConstraint(["projectId", "sourceJobId"], ["generationJobs.projectId", "generationJobs.id"]),
    UniqueConstraint("projectId", "id", name="assetProjectIdentity"),
    CheckConstraint('"mediaType" IN (\'image\',\'video\',\'audio\')', name="assetMediaType"),
    CheckConstraint(
        '''("mediaType" = 'image' AND "byteSize" BETWEEN 1 AND 52428800
            AND width IS NOT NULL AND height IS NOT NULL AND width > 0 AND height > 0
            AND width::bigint * height <= 40000000 AND duration IS NULL AND "videoCodec" IS NULL)
        OR ("mediaType" = 'video' AND "byteSize" BETWEEN 1 AND 104857600
            AND width IS NOT NULL AND height IS NOT NULL AND width > 0 AND height > 0
            AND width::bigint * height <= 40000000 AND duration IS NOT NULL AND duration > 0 AND duration <= 3600
            AND "videoCodec" IS NOT NULL)
        OR ("mediaType" = 'audio' AND "byteSize" BETWEEN 1 AND 104857600
            AND width IS NULL AND height IS NULL AND "videoCodec" IS NULL
            AND duration IS NOT NULL AND duration > 0 AND duration <= 3600)''',
        name="assetLimits",
    ),
    CheckConstraint('''("mediaType" = 'image' AND "mimeType" IN ('image/png','image/jpeg','image/webp'))
        OR ("mediaType" = 'video' AND (
            ("mimeType" = 'video/mp4' AND "videoCodec" = 'h264' AND ("audioCodec" IS NULL OR "audioCodec" = 'aac'))
            OR ("mimeType" = 'video/webm' AND "videoCodec" IN ('vp8','vp9') AND ("audioCodec" IS NULL OR "audioCodec" IN ('opus','vorbis')))))
        OR ("mediaType" = 'audio' AND (
            ("mimeType" = 'audio/mpeg' AND "audioCodec" = 'mp3')
            OR ("mimeType" = 'audio/mp4' AND "audioCodec" = 'aac')
            OR ("mimeType" = 'audio/wav' AND "audioCodec" IN ('pcm_u8','pcm_s16le','pcm_s24le','pcm_s32le','pcm_f32le'))))''', name="assetMime"),
    CheckConstraint('''("audioCodec" IS NULL AND "sampleRate" IS NULL AND channels IS NULL AND "mediaType" IN ('image','video'))
        OR ("audioCodec" IS NOT NULL AND "sampleRate" IS NOT NULL AND channels IS NOT NULL
            AND "sampleRate" BETWEEN 8000 AND 192000 AND channels BETWEEN 1 AND 8 AND "mediaType" IN ('audio','video'))''', name="assetAudioShape"),
)

# 音乐生成保存远端 clip 身份，后续能力可从本地资源追溯，不依赖临时下载地址。
audioClips = Table(
    "audioClips",
    metadata,
    Column("assetId", UUID, primary_key=True),
    Column("projectId", UUID, nullable=False),
    Column("providerConnectionId", String(64), nullable=False),
    Column("modelId", String(32), nullable=False),
    Column("clipId", String(200), nullable=False),
    ForeignKeyConstraint(["projectId", "assetId"], ["assets.projectId", "assets.id"]),
    CheckConstraint('"modelId" = \'flowmusic\'', name="audioClipModel"),
    CheckConstraint('"clipId" ~ \'^[a-zA-Z0-9_-]{1,200}$\'', name="audioClipIdentity"),
)


# 输出绑定指向正文或资源，使下游不必读取上游的临时页面状态。
nodeOutputs = Table(
    "nodeOutputs",
    metadata,
    Column("nodeId", UUID, primary_key=True),
    Column("outputKey", String(32), primary_key=True),
    Column("projectId", UUID, nullable=False),
    Column("canvasId", UUID, nullable=False),
    Column("dataType", String(32), nullable=False),
    Column("documentId", UUID),
    Column("assetId", UUID),
    Column("sourceJobId", UUID),
    *timestamps(),
    ForeignKeyConstraint(["projectId", "canvasId"], ["canvases.projectId", "canvases.id"]),
    ForeignKeyConstraint(["canvasId", "nodeId"], ["canvasNodes.canvasId", "canvasNodes.id"]),
    ForeignKeyConstraint(["nodeId", "documentId"], ["nodeDocuments.nodeId", "nodeDocuments.id"]),
    ForeignKeyConstraint(["projectId", "assetId"], ["assets.projectId", "assets.id"]),
    ForeignKeyConstraint(["projectId", "sourceJobId"], ["generationJobs.projectId", "generationJobs.id"], name="outputSourceJob"),
    CheckConstraint("(\"dataType\" = 'text' AND \"outputKey\" = 'text' AND \"documentId\" IS NOT NULL AND \"assetId\" IS NULL AND \"sourceJobId\" IS NULL) OR "
        "(\"dataType\" IN ('image','video','audio') AND \"outputKey\" = \"dataType\" AND \"assetId\" IS NOT NULL AND \"documentId\" IS NULL)", name="outputShape"),
)

# 节点、任务、资源存在循环引用，use_alter 让 SQLAlchemy 将约束与建表分开。
ForeignKeyConstraint(
    [canvasNodes.c.id, canvasNodes.c.activeJobId],
    [generationJobs.c.nodeId, generationJobs.c.id],
    name="nodeActiveJob",
    use_alter=True,
)
ForeignKeyConstraint(
    [generationJobs.c.projectId, generationJobs.c.resultAssetId],
    [assets.c.projectId, assets.c.id],
    name="jobResultAsset",
    use_alter=True,
)
