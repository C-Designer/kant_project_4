import pytest

from research.evaluation.rag_dev import blind_questions, evaluate


class Budget:
    cap = 1792

    def pack(self, question, hits):
        return [{"content": question}], [h[0] for h in hits[:1]]

    def length(self, messages):
        return 42


def test_compare_table_text_and_failure():
    dev = [{"id": i, "question": "질문", "context_id": "gold", "answer_text": "비공개 정답"} for i in "abc"]
    assert all(set(row) == {"id", "question"} for row in blind_questions(dev))
    cell = {"context_id": "gold", "title": "표", "text": "값 3", "locator": {"row": 1}}
    chunk = dict(cell, context_id="other", text="발췌문")
    rows = [{"id": i, "status": s, "latency_ms": ms, "hits": hits}
            for i, s, ms, hits in [("b", "ok", 4, [chunk, cell]), ("a", "ok", 2, [cell]), ("c", "failed", 10, [])]]
    details, summary = evaluate(dev, rows, {"gold", "other"}, Budget())
    assert [r["id"] for r in details] == list("abc")
    assert summary == {"questions": 3, "ok": 2, "failed": 1, "hit_at_5_count": 2,
                       "input_hit_count": 1, "input_cap": 1792, "successful_latency_ms_median": 3}
    for invalid in (rows[:-1], rows + rows[:1], [dict(rows[0], hits=[dict(cell, context_id="unknown")]), *rows[1:]]):
        with pytest.raises(ValueError):
            evaluate(dev, invalid, {"gold", "other"}, Budget())
