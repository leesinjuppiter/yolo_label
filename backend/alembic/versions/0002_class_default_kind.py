"""Preserve the drawing group when a class is renamed."""
from alembic import op
import sqlalchemy as sa

revision = "0002_class_default_kind"
down_revision = "0001_annotation_platform"
branch_labels = None
depends_on = None


def upgrade():
    # The baseline creates tables from current metadata on a fresh database.
    columns = sa.inspect(op.get_bind()).get_columns("class_labels")
    if not any(column["name"] == "default_kind" for column in columns):
        op.add_column("class_labels", sa.Column("default_kind", sa.String(16), nullable=True))


def downgrade():
    op.drop_column("class_labels", "default_kind")
