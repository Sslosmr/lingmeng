"""将基础查询索引规范为小驼峰名称，保留开发数据。"""
from alembic import op


revision = "b1CanvasIndexes"
down_revision = "b1Canvas"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute('ALTER INDEX "ix_canvases_projectId" RENAME TO "canvasProject"')
    op.execute('ALTER INDEX "ix_canvasNodes_canvasId" RENAME TO "nodeCanvas"')


def downgrade() -> None:
    op.execute('ALTER INDEX "canvasProject" RENAME TO "ix_canvases_projectId"')
    op.execute('ALTER INDEX "nodeCanvas" RENAME TO "ix_canvasNodes_canvasId"')
