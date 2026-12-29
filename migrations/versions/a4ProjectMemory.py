"""A4：版本化项目记忆及最少来源失效记录。"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID


revision = "a4ProjectMemory"
down_revision = "a3bAgentInputs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("agentRuns", sa.Column("context", JSONB))
    op.create_table(
        "projectMemories",
        sa.Column("projectId", UUID, sa.ForeignKey("projects.id"), primary_key=True),
        sa.Column("revision", sa.BigInteger, nullable=False),
        sa.Column("entries", JSONB, nullable=False),
        sa.Column("processedSources", JSONB, nullable=False),
        sa.CheckConstraint("revision BETWEEN 1 AND 9007199254740991", name="projectMemoryRevisionRange"),
        sa.CheckConstraint("jsonb_typeof(entries) = 'array' AND jsonb_typeof(\"processedSources\") = 'array'", name="projectMemoryArrays"),
    )


def downgrade() -> None:
    op.drop_table("projectMemories")
    op.drop_column("agentRuns", "context")
