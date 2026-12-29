"""C5a：保留基础音乐生成的远端 clip 身份，不改动已有任务和资源。"""

from alembic import op
from sqlalchemy import CheckConstraint, Column, ForeignKeyConstraint, String, text
from sqlalchemy.dialects.postgresql import UUID


revision = "c5MusicClips"
down_revision = "c3MediaAssets"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "audioClips",
        Column("assetId", UUID, primary_key=True),
        Column("projectId", UUID, nullable=False),
        Column("providerConnectionId", String(64), nullable=False),
        Column("modelId", String(32), nullable=False),
        Column("clipId", String(200), nullable=False),
        ForeignKeyConstraint(["projectId", "assetId"], ["assets.projectId", "assets.id"]),
        CheckConstraint('"modelId" = \'flowmusic\'', name="audioClipModel"),
        CheckConstraint('"clipId" ~ \'^[a-zA-Z0-9_-]{1,200}$\'', name="audioClipIdentity"),
    )


def downgrade() -> None:
    incompatible = op.get_bind().scalar(text('''
        SELECT EXISTS (SELECT 1 FROM "audioClips")
        OR EXISTS (SELECT 1 FROM "canvasNodes" WHERE type = 'remote-audioGenerationNode')
    '''))
    if incompatible:
        raise RuntimeError("已有 C5 音乐节点或产物，不能无损降级；请使用迁移前备份恢复")
    op.drop_table("audioClips")
