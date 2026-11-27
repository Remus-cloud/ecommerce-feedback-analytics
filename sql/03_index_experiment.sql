SELECT
    tablename,
    indexname,
    indexdef
FROM pg_indexes
WHERE schemaname = 'public'
  AND tablename IN ('reviews', 'predictions')
ORDER BY tablename, indexname;

ANALYZE public.reviews;
ANALYZE public.categories;

EXPLAIN (ANALYZE, BUFFERS)
SELECT
    review_id,
    original_label,
    LEFT(cleaned_text, 100) AS text_preview
FROM efa_scope
WHERE category_name = '手机'
ORDER BY review_id
LIMIT 50;