"""建立 B1 项目、画布、正文、回执与项目事件；冻结此版本的表定义。"""

from alembic import op
from sqlalchemy import BigInteger, CheckConstraint, Column, DateTime, Double, ForeignKey, ForeignKeyConstraint, Index, Integer, MetaData, String, Table, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB, UUID


metadata = MetaData()
safeInteger = 9007199254740991


def timestamps() -> list[Column]:
    return [
        Column("createdAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
        Column("updatedAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
    ]


projects = Table("projects", metadata,
    Column("id", UUID, primary_key=True),
    Column("name", String(200), nullable=False),
    Column("eventSequence", BigInteger, nullable=False, server_default="0"),
    *timestamps(),
    CheckConstraint('"eventSequence" BETWEEN 0 AND 9007199254740991', name="projectSequenceRange"),
    CheckConstraint("length(btrim(name)) BETWEEN 1 AND 200", name="projectNameLength"),
)
canvases = Table("canvases", metadata,
    Column("id", UUID, primary_key=True),
    Column("projectId", UUID, ForeignKey("projects.id"), nullable=False, index=True),
    Column("name", String(200), nullable=False),
    Column("revision", BigInteger, nullable=False, server_default="1"),
    *timestamps(),
    UniqueConstraint("projectId", "id", name="canvasProjectIdentity"),
    CheckConstraint("revision BETWEEN 1 AND 9007199254740991", name="canvasRevisionRange"),
    CheckConstraint("length(btrim(name)) BETWEEN 1 AND 200", name="canvasNameLength"),
)
canvasNodes = Table("canvasNodes", metadata,
    Column("id", UUID, primary_key=True),
    Column("canvasId", UUID, ForeignKey("canvases.id"), nullable=False, index=True),
    Column("type", String(64), nullable=False),
    Column("label", String(200), nullable=False),
    Column("x", Double, nullable=False), Column("y", Double, nullable=False),
    Column("config", JSONB, nullable=False),
    Column("configRevision", BigInteger, nullable=False, server_default="1"),
    Column("deletedAt", DateTime(timezone=True)),
    *timestamps(),
    UniqueConstraint("canvasId", "id", name="nodeCanvasIdentity"),
    CheckConstraint('"configRevision" BETWEEN 1 AND 9007199254740991', name="nodeConfigRevisionRange"),
    CheckConstraint("jsonb_typeof(config) = 'object'", name="nodeConfigObject"),
    CheckConstraint("x BETWEEN -1000000 AND 1000000 AND y BETWEEN -1000000 AND 1000000", name="nodePositionRange"),
    CheckConstraint("length(btrim(label)) BETWEEN 1 AND 200", name="nodeLabelLength"),
)
canvasEdges = Table("canvasEdges", metadata,
    Column("id", UUID, primary_key=True),
    Column("canvasId", UUID, ForeignKey("canvases.id"), nullable=False),
    Column("sourceNodeId", UUID, nullable=False), Column("sourceHandle", String(32), nullable=False),
    Column("targetNodeId", UUID, nullable=False), Column("targetHandle", String(32), nullable=False),
    Column("createdAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
    ForeignKeyConstraint(["canvasId", "sourceNodeId"], ["canvasNodes.canvasId", "canvasNodes.id"]),
    ForeignKeyConstraint(["canvasId", "targetNodeId"], ["canvasNodes.canvasId", "canvasNodes.id"]),
    UniqueConstraint("canvasId", "sourceNodeId", "sourceHandle", "targetNodeId", "targetHandle", name="edgeEndpoints"),
    CheckConstraint('"sourceNodeId" <> "targetNodeId"', name="edgeNotSelf"),
)
Index("edgeCanvasTarget", canvasEdges.c.canvasId, canvasEdges.c.targetNodeId)
nodeDocuments = Table("nodeDocuments", metadata,
    Column("id", UUID, primary_key=True),
    Column("nodeId", UUID, ForeignKey("canvasNodes.id"), nullable=False, unique=True),
    Column("format", String(32), nullable=False, server_default="markdown"),
    Column("content", Text, nullable=False, server_default=""),
    Column("revision", BigInteger, nullable=False, server_default="1"),
    *timestamps(),
    CheckConstraint("revision BETWEEN 1 AND 9007199254740991", name="documentRevisionRange"),
    CheckConstraint("format = 'markdown'", name="documentFormat"),
    CheckConstraint("octet_length(content) <= 1048576", name="documentContentSize"),
)
commandReceipts = Table("commandReceipts", metadata,
    Column("scopeKey", String(64), primary_key=True), Column("commandId", UUID, primary_key=True),
    Column("operation", String(64), nullable=False), Column("requestHash", String(64), nullable=False),
    Column("httpStatus", Integer), Column("response", JSONB),
    Column("projectId", UUID, ForeignKey("projects.id")),
    Column("createdAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
)
projectEvents = Table("projectEvents", metadata,
    Column("projectId", UUID, ForeignKey("projects.id"), primary_key=True),
    Column("sequence", BigInteger, primary_key=True), Column("type", String(64), nullable=False),
    Column("payload", JSONB, nullable=False),
    Column("createdAt", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("sequence BETWEEN 1 AND 9007199254740991", name="eventSequenceRange"),
)


revision = "b1Canvas"
down_revision = "b0Baseline"
branch_labels = None
depends_on = None


def upgrade() -> None:
    metadata.create_all(op.get_bind(), checkfirst=False)


def downgrade() -> None:
    metadata.drop_all(op.get_bind(), checkfirst=False)
