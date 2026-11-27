from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

pytestmark = pytest.mark.integration
APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def open_page(name):
    app = AppTest.from_file(str(APP), default_timeout=45).run()
    app.get("segmented_control")[0].set_value(name).run()
    assert not app.exception
    assert not app.error
    return app


@pytest.mark.parametrize("page", ["数据概览", "评论检索", "单条预测", "模型评估", "人工复核"])
def test_pages_render(page):
    open_page(page)


def test_search_treats_sql_and_wildcards_as_literal_text():
    app = open_page("评论检索")
    app.text_input[0].set_value("' OR 1=1 -- acceptance_%_no_match").run()
    assert not app.exception
    assert any("没有符合条件" in x.value for x in app.info)


def test_blank_prediction_is_rejected_and_valid_input_returns_probability():
    app = open_page("单条预测")
    next(b for b in app.button if b.label == "预测情感").click().run()
    assert any("非空评论" in e.value for e in app.error)
    app.text_area[0].set_value("质量很好，物流也很快。")
    next(b for b in app.button if b.label == "预测情感").click().run()
    assert not app.exception and not app.error
    values = {m.label: m.value for m in app.metric}
    assert values["预测情感"] in ("正向", "负向")
    assert 0 <= float(values["正向概率"].rstrip("%")) <= 100

