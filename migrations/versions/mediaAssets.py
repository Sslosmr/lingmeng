"""C3：按媒体类型约束元数据，保留已有图片资源与输出。"""

from alembic import op
from sqlalchemy import Column, Double, Integer, String, text


revision = "c3MediaAssets"
down_revision = "c2ReferenceImages"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.alter_column("assets", "width", nullable=True)
    op.alter_column("assets", "height", nullable=True)
    op.add_column("assets", Column("duration", Double))
    op.add_column("assets", Column("videoCodec", String(32)))
    op.add_column("assets", Column("audioCodec", String(32)))
    op.add_column("assets", Column("sampleRate", Integer))
    op.add_column("assets", Column("channels", Integer))
    for name in ("assetMediaType", "assetLimits", "assetMime"):
        op.drop_constraint(name, "assets", type_="check")
    op.create_check_constraint("assetMediaType", "assets", '"mediaType" IN (\'image\',\'video\',\'audio\')')
    op.create_check_constraint("assetLimits", "assets", '''
        ("mediaType" = 'image' AND "byteSize" BETWEEN 1 AND 52428800
            AND width IS NOT NULL AND height IS NOT NULL AND width > 0 AND height > 0
            AND width::bigint * height <= 40000000 AND duration IS NULL AND "videoCodec" IS NULL)
        OR ("mediaType" = 'video' AND "byteSize" BETWEEN 1 AND 104857600
            AND width IS NOT NULL AND height IS NOT NULL AND width > 0 AND height > 0
            AND width::bigint * height <= 40000000 AND duration IS NOT NULL AND duration > 0 AND duration <= 3600
            AND "videoCodec" IS NOT NULL)
        OR ("mediaType" = 'audio' AND "byteSize" BETWEEN 1 AND 104857600
            AND width IS NULL AND height IS NULL AND "videoCodec" IS NULL
            AND duration IS NOT NULL AND duration > 0 AND duration <= 3600)
    ''')
    op.create_check_constraint("assetMime", "assets", '''
        ("mediaType" = 'image' AND "mimeType" IN ('image/png','image/jpeg','image/webp'))
        OR ("mediaType" = 'video' AND (
            ("mimeType" = 'video/mp4' AND "videoCodec" = 'h264' AND ("audioCodec" IS NULL OR "audioCodec" = 'aac'))
            OR ("mimeType" = 'video/webm' AND "videoCodec" IN ('vp8','vp9') AND ("audioCodec" IS NULL OR "audioCodec" IN ('opus','vorbis')))))
        OR ("mediaType" = 'audio' AND (
            ("mimeType" = 'audio/mpeg' AND "audioCodec" = 'mp3')
            OR ("mimeType" = 'audio/mp4' AND "audioCodec" = 'aac')
            OR ("mimeType" = 'audio/wav' AND "audioCodec" IN ('pcm_u8','pcm_s16le','pcm_s24le','pcm_s32le','pcm_f32le'))))
    ''')
    op.create_check_constraint("assetAudioShape", "assets", '''
        ("audioCodec" IS NULL AND "sampleRate" IS NULL AND channels IS NULL AND "mediaType" IN ('image','video'))
        OR ("audioCodec" IS NOT NULL AND "sampleRate" IS NOT NULL AND channels IS NOT NULL
            AND "sampleRate" BETWEEN 8000 AND 192000 AND channels BETWEEN 1 AND 8 AND "mediaType" IN ('audio','video'))
    ''')
    op.drop_constraint("outputShape", "nodeOutputs", type_="check")
    op.create_check_constraint("outputShape", "nodeOutputs", '''
        ("dataType" = 'text' AND "outputKey" = 'text' AND "documentId" IS NOT NULL AND "assetId" IS NULL AND "sourceJobId" IS NULL)
        OR ("dataType" IN ('image','video','audio') AND "outputKey" = "dataType" AND "assetId" IS NOT NULL AND "documentId" IS NULL)
    ''')


def downgrade() -> None:
    incompatible = op.get_bind().scalar(text('''
        SELECT EXISTS (SELECT 1 FROM assets WHERE "mediaType" <> 'image')
        OR EXISTS (SELECT 1 FROM "canvasNodes" WHERE type IN ('remote-videoNode','remote-audioNode'))
    '''))
    if incompatible:
        raise RuntimeError("已有 C3 音视频资源或节点，不能无损降级；请使用迁移前备份恢复")
    for name in ("assetMediaType", "assetLimits", "assetMime", "assetAudioShape"):
        op.drop_constraint(name, "assets", type_="check")
    op.create_check_constraint("assetMediaType", "assets", '"mediaType" = \'image\'')
    op.create_check_constraint("assetLimits", "assets", '"byteSize" BETWEEN 1 AND 52428800 AND width > 0 AND height > 0 AND width::bigint * height <= 40000000')
    op.create_check_constraint("assetMime", "assets", '"mimeType" IN (\'image/png\',\'image/jpeg\',\'image/webp\')')
    op.drop_constraint("outputShape", "nodeOutputs", type_="check")
    op.create_check_constraint("outputShape", "nodeOutputs", '''
        ("dataType" = 'text' AND "outputKey" = 'text' AND "documentId" IS NOT NULL AND "assetId" IS NULL AND "sourceJobId" IS NULL)
        OR ("dataType" = 'image' AND "outputKey" = 'image' AND "assetId" IS NOT NULL AND "documentId" IS NULL)
    ''')
    for name in ("duration", "videoCodec", "audioCodec", "sampleRate", "channels"):
        op.drop_column("assets", name)
    op.alter_column("assets", "width", nullable=False)
    op.alter_column("assets", "height", nullable=False)
