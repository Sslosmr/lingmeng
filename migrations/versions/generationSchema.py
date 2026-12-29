from alembic import op


revision = "b2Generation"
down_revision = "b1CanvasIndexes"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE "canvasNodes" ADD COLUMN "activeJobId" UUID
    """)
    op.execute("""
        ALTER TABLE "nodeDocuments" ADD CONSTRAINT "documentNodeIdentity" UNIQUE ("nodeId", id)
    """)
    op.execute("""
        CREATE TABLE "generationJobs" (
            id UUID NOT NULL,
            "projectId" UUID NOT NULL,
            "canvasId" UUID NOT NULL,
            "nodeId" UUID NOT NULL,
            "providerConnectionId" VARCHAR(64) NOT NULL,
            "inputSnapshot" JSONB NOT NULL,
            status VARCHAR(32) NOT NULL,
            phase VARCHAR(32) NOT NULL,
            "waitReason" VARCHAR(64),
            "verificationReason" VARCHAR(64),
            "recoveryAction" VARCHAR(32),
            "stateVersion" BIGINT DEFAULT '1' NOT NULL,
            "stepVersion" BIGINT DEFAULT '1' NOT NULL,
            "nextAction" VARCHAR(32),
            "nextRunAt" TIMESTAMP WITH TIME ZONE,
            "executionToken" UUID,
            "leaseUntil" TIMESTAMP WITH TIME ZONE,
            "submitIntentAt" TIMESTAMP WITH TIME ZONE,
            "providerTaskId" VARCHAR(200),
            "providerAcceptedAt" TIMESTAMP WITH TIME ZONE,
            "cancelRequestedAt" TIMESTAMP WITH TIME ZONE,
            attempts JSONB DEFAULT '{}' NOT NULL,
            "providerResult" JSONB,
            "plannedAssetId" UUID,
            "resultAssetId" UUID,
            progress INTEGER DEFAULT '0' NOT NULL,
            "errorCode" VARCHAR(64),
            "errorMessage" VARCHAR(300),
            "completedAt" TIMESTAMP WITH TIME ZONE,
            "createdAt" TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
            "updatedAt" TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
            PRIMARY KEY (id),
            FOREIGN KEY("projectId", "canvasId") REFERENCES canvases ("projectId", id),
            FOREIGN KEY("canvasId", "nodeId") REFERENCES "canvasNodes" ("canvasId", id),
            CONSTRAINT "jobProjectIdentity" UNIQUE ("projectId", id),
            CONSTRAINT "jobNodeIdentity" UNIQUE ("nodeId", id),
            CONSTRAINT "providerTaskIdentity" UNIQUE ("providerConnectionId", "providerTaskId"),
            CONSTRAINT "jobStatus" CHECK (status IN ('queued','running','waiting','cancelling','succeeded','failed','cancelled')),
            CONSTRAINT "jobVersionRange" CHECK ("stateVersion" BETWEEN 1 AND 9007199254740991 AND "stepVersion" BETWEEN 1 AND 9007199254740991),
            CONSTRAINT "jobAction" CHECK ("nextAction" IS NULL OR "nextAction" IN ('submit','query','persist','cancel','verify')),
            CONSTRAINT "jobDueAction" CHECK (("nextAction" IS NULL) = ("nextRunAt" IS NULL)),
            CONSTRAINT "jobLeasePair" CHECK (("executionToken" IS NULL) = ("leaseUntil" IS NULL)),
            CONSTRAINT "jobProgressRange" CHECK (progress BETWEEN 0 AND 100)
        )
    """)
    op.execute("""
        CREATE INDEX "jobDue" ON "generationJobs" ("nextRunAt")
    """)
    op.execute("""
        CREATE UNIQUE INDEX "oneActiveJobPerNode" ON "generationJobs" ("nodeId") WHERE status IN ('queued', 'running', 'waiting', 'cancelling')
    """)
    op.execute("""
        CREATE TABLE "taskOutbox" (
            id UUID NOT NULL,
            "jobId" UUID NOT NULL,
            "stepVersion" BIGINT NOT NULL,
            action VARCHAR(32) NOT NULL,
            "availableAt" TIMESTAMP WITH TIME ZONE NOT NULL,
            "retryAt" TIMESTAMP WITH TIME ZONE NOT NULL,
            "publishStatus" VARCHAR(32) DEFAULT 'pending' NOT NULL,
            "publishToken" UUID,
            "publishLeaseUntil" TIMESTAMP WITH TIME ZONE,
            "publishedAt" TIMESTAMP WITH TIME ZONE,
            attempts INTEGER DEFAULT '0' NOT NULL,
            "errorCode" VARCHAR(64),
            "errorMessage" VARCHAR(300),
            "createdAt" TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
            "updatedAt" TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
            PRIMARY KEY (id),
            CONSTRAINT "outboxJobStep" UNIQUE ("jobId", "stepVersion"),
            CONSTRAINT "outboxVersionRange" CHECK ("stepVersion" BETWEEN 1 AND 9007199254740991),
            CONSTRAINT "outboxStatus" CHECK ("publishStatus" IN ('pending','publishing','published','blocked')),
            FOREIGN KEY("jobId") REFERENCES "generationJobs" (id)
        )
    """)
    op.execute("""
        CREATE INDEX "outboxDue" ON "taskOutbox" ("retryAt", "publishStatus")
    """)
    op.execute("""
        CREATE TABLE assets (
            id UUID NOT NULL,
            "projectId" UUID NOT NULL,
            "sourceJobId" UUID NOT NULL,
            "storageKey" VARCHAR(300) NOT NULL,
            "mimeType" VARCHAR(32) NOT NULL,
            "byteSize" BIGINT NOT NULL,
            sha256 VARCHAR(64) NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            "createdAt" TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
            PRIMARY KEY (id),
            FOREIGN KEY("projectId", "sourceJobId") REFERENCES "generationJobs" ("projectId", id),
            CONSTRAINT "assetProjectIdentity" UNIQUE ("projectId", id),
            CONSTRAINT "assetLimits" CHECK ("byteSize" BETWEEN 1 AND 52428800 AND width > 0 AND height > 0 AND width::bigint * height <= 40000000),
            CONSTRAINT "assetMime" CHECK ("mimeType" IN ('image/png','image/jpeg','image/webp')),
            FOREIGN KEY("projectId") REFERENCES projects (id),
            UNIQUE ("storageKey")
        )
    """)
    op.execute("""
        CREATE TABLE "nodeOutputs" (
            "nodeId" UUID NOT NULL,
            "outputKey" VARCHAR(32) NOT NULL,
            "projectId" UUID NOT NULL,
            "canvasId" UUID NOT NULL,
            "dataType" VARCHAR(32) NOT NULL,
            "documentId" UUID,
            "assetId" UUID,
            "sourceJobId" UUID,
            "createdAt" TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
            "updatedAt" TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
            PRIMARY KEY ("nodeId", "outputKey"),
            FOREIGN KEY("projectId", "canvasId") REFERENCES canvases ("projectId", id),
            FOREIGN KEY("canvasId", "nodeId") REFERENCES "canvasNodes" ("canvasId", id),
            FOREIGN KEY("nodeId", "documentId") REFERENCES "nodeDocuments" ("nodeId", id),
            FOREIGN KEY("projectId", "assetId") REFERENCES assets ("projectId", id),
            FOREIGN KEY("nodeId", "sourceJobId") REFERENCES "generationJobs" ("nodeId", id),
            CONSTRAINT "outputShape" CHECK (("dataType" = 'text' AND "outputKey" = 'text' AND "documentId" IS NOT NULL AND "assetId" IS NULL AND "sourceJobId" IS NULL) OR ("dataType" = 'image' AND "outputKey" = 'image' AND "assetId" IS NOT NULL AND "sourceJobId" IS NOT NULL AND "documentId" IS NULL))
        )
    """)
    op.execute("""
        ALTER TABLE "canvasNodes" ADD CONSTRAINT "nodeActiveJob" FOREIGN KEY(id, "activeJobId") REFERENCES "generationJobs" ("nodeId", id)
    """)
    op.execute("""
        ALTER TABLE "generationJobs" ADD CONSTRAINT "jobResultAsset" FOREIGN KEY("projectId", "resultAssetId") REFERENCES assets ("projectId", id)
    """)
    op.execute("""
        INSERT INTO "nodeOutputs" ("nodeId", "outputKey", "projectId", "canvasId", "dataType", "documentId") SELECT d."nodeId", 'text', c."projectId", n."canvasId", 'text', d.id FROM "nodeDocuments" d JOIN "canvasNodes" n ON n.id = d."nodeId" JOIN canvases c ON c.id = n."canvasId"
    """)


def downgrade() -> None:
    raise RuntimeError("B2 包含任务和资源历史，请备份后使用显式数据迁移")
