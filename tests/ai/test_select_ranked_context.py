from app.ai.tutor.nodes import select_context, select_ranked_context


def chunk(n, score, text="청크 본문"):
    return {"chunk_id": f"d:1:{n}", "unit_id": "u1", "doc_id": "d", "doc_version": 1, "chunk_no": n,
            "title": "t", "text": text, "score": score}


def test_ranked_context_keeps_the_retrievers_order_and_low_scores():
    found = [chunk(0, 0.2), chunk(1, 0.9), chunk(2, 0.1)]
    assert [c["chunk_no"] for c in select_ranked_context(found, top_k=5, token_budget=1000)] == [0, 1, 2]
    # 기존 방식은 점수로 다시 정렬하고 기준 미만을 뺀다
    assert [c["chunk_no"] for c in select_context(found, top_k=5, min_score=0.15, token_budget=1000)] == [1, 0]


def test_ranked_context_respects_top_k_and_token_budget():
    found = [chunk(n, 0.5, "가 " * 40) for n in range(6)]
    assert len(select_ranked_context(found, top_k=3, token_budget=1000)) == 3
    picked = select_ranked_context(found, top_k=6, token_budget=60)
    assert 1 <= len(picked) < 6
