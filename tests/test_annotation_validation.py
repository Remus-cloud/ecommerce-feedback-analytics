import pytest

from annotation_service import save_annotation


@pytest.mark.parametrize("label,reason,annotator", [(None,"reason","a"),(2,"reason","a"),(0," ","a"),(0,"reason"," "),(0,"x"*2001,"a"),(0,"reason","x"*81)])
def test_invalid_annotation_never_opens_a_query(label, reason, annotator):
    class NoQuery:
        def execute(self, *args):
            raise AssertionError("Validation must run before database access")
    with pytest.raises(ValueError):
        save_annotation(NoQuery(), 1, "v1", label, reason, annotator)
