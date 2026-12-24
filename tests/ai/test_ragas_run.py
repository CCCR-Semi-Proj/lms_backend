import asyncio
import json
from types import SimpleNamespace

import pytest

from app.ai.eval import ragas_run


def case(cid, status="answered", kind="answerable", delivered=("근거",), answer="답"):
    return {"id": cid, "kind": kind, "status": status, "question": "질문", "answer": answer, "delivered": list(delivered)}


def write(path, cases, model="m"):
    path.write_text(json.dumps({"meta": {"models": {"tutor": model}}, "cases": cases}), encoding="utf-8")
    return str(path)


def test_merge_prefers_successful_rerun(tmp_path):
    first = write(tmp_path / "a.json", [case("h1", status="error"), case("h2")])
    rest = write(tmp_path / "b.json", [case("h1"), case("h2", status="error")])
    _, cases = ragas_run.merge_results([first, rest])
    assert {c["status"] for c in cases.values()} == {"answered"}


def test_merge_rejects_different_answer_models(tmp_path):
    first = write(tmp_path / "a.json", [case("h1")])
    other = write(tmp_path / "b.json", [case("h2")], model="other")
    with pytest.raises(ValueError):
        ragas_run.merge_results([first, other])


def test_select_counts_what_is_left_out():
    cases = {c["id"]: c for c in [
        case("h1"), case("h2", status="not_found"), case("h3", status="error"),
        case("h4"), case("n1", kind="not_found"),
    ]}
    selected, counts = ragas_run.select(cases, {"h1": "모범"})
    assert [c["id"] for c in selected] == ["h1"]
    assert counts == {"answerable": 4, "answered": 2, "scored": 1, "errors": 1, "missingReference": 1}


def test_score_reuses_only_unchanged_and_keeps_going_after_failure():
    calls = []

    def scorer(metric):
        async def run(c, ref):
            calls.append((c["id"], metric))
            if metric == "faithfulness":
                raise RuntimeError("boom")
            return SimpleNamespace(value=0.5)
        return run

    scorers = {m: scorer(m) for m in ragas_run.METRICS}
    refs = {"h1": "모범"}
    rows = asyncio.run(ragas_run.score([case("h1")], refs, scorers, {}, 2))
    summary = ragas_run.summarize(rows)
    assert summary["faithfulness"] == {"mean": None, "n": 0, "failed": 1}
    assert summary["context_recall"] == {"mean": 0.5, "n": 1, "failed": 0}

    calls.clear()
    asyncio.run(ragas_run.score([case("h1")], refs, scorers, {"h1": rows[0]}, 2))
    assert calls == [("h1", "faithfulness")]  # 성공한 점수는 다시 채점하지 않는다

    calls.clear()
    asyncio.run(ragas_run.score([case("h1", answer="바뀐 답")], refs, scorers, {"h1": rows[0]}, 2))
    assert len(calls) == len(ragas_run.METRICS)
