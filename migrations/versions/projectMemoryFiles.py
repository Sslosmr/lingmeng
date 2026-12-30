"""导出当前项目记忆为 Markdown，封存旧表。"""

from alembic import op
from sqlalchemy import text

from lingmeng.agent.agentMemory import memoryPath, writeMemoryFile
from lingmeng.config import readConfig


revision = "projectMemoryFiles"
down_revision = "agentChildSessions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if op.get_context().as_sql:
        raise RuntimeError("项目记忆迁移需要在线读取旧表，并写入配置的数据目录")
    root = readConfig().dataDirectory
    rows = op.get_bind().execute(text('SELECT "projectId", entries FROM "projectMemories"')).mappings()
    for row in rows:
        entries = [entry["content"] for entry in row["entries"] if entry["active"]]
        if not entries:
            continue
        content = "# 项目记忆\n\n" + "\n\n".join(entries) + "\n"
        try:
            writeMemoryFile(memoryPath(root, row["projectId"]), content.encode("utf-8"))
        except FileExistsError:
            continue
    op.rename_table("projectMemories", "legacyProjectMemories")


def downgrade() -> None:
    raise RuntimeError("旧记忆表是迁移时的历史快照。请从升级前的备份恢复数据库及数据目录")
