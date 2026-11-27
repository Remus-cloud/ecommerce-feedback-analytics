"""Annotation business rules; the caller owns commit/rollback."""
from psycopg import sql


def save_annotation(conn, review_id, data_version, label, reason, annotator, *, schema="public"):
    reason, annotator = reason.strip(), annotator.strip()
    if label not in (0, 1) or not reason or not annotator:
        raise ValueError("请填写复核标签、原因和复核人。")
    if len(reason) > 2000 or len(annotator) > 80:
        raise ValueError("复核原因或复核人名称过长。")
    reviews = sql.Identifier(schema, "reviews")
    annotations = sql.Identifier(schema, "annotations")
    target = conn.execute(sql.SQL("""
        SELECT review_id FROM {} WHERE review_id=%s AND data_version=%s
        AND dataset_split IN ('train','validation') FOR UPDATE
    """).format(reviews), (review_id, data_version)).fetchone()
    if target is None:
        raise ValueError("该评论不属于当前版本的训练集或验证集。")
    latest = conn.execute(sql.SQL("""
        SELECT annotation_id, reviewed_label, reason, annotator FROM {}
        WHERE review_id=%s ORDER BY annotation_id DESC LIMIT 1
    """).format(annotations), (review_id,)).fetchone()
    if latest and latest[1:] == (label, reason, annotator):
        return latest[0], False
    record = conn.execute(sql.SQL("""
        INSERT INTO {} (review_id,reviewed_label,reason,annotator)
        VALUES (%s,%s,%s,%s) RETURNING annotation_id
    """).format(annotations), (review_id, label, reason, annotator)).fetchone()
    return record[0], True
