"""청킹 테스트. 순수 함수라 DB·네트워크가 필요 없다."""

import re

import pytest

from app.ai.rag.chunking import FIRST_CHUNK_NO, ChunkingConfig, DocMeta, chunk_markdown

META = DocMeta(doc_id="doc-vpc", doc_version=1, unit_id="saa-u3", course_id="saa", title="VPC 설계 가이드")

DOC = """\
# VPC 네트워킹

VPC는 논리적으로 분리된 가상 네트워크다.

## 서브넷

퍼블릭 서브넷은 인터넷 게이트웨이로 가는 경로가 있다.
프라이빗 서브넷은 NAT를 거쳐 나간다.

| 구분 | 설명 |
| --- | --- |
| 퍼블릭 | IGW 경로 있음 |
| 프라이빗 | IGW 경로 없음 |

## 보안 그룹

보안 그룹은 인스턴스 단위의 상태 저장 방화벽이다.

```bash
# 주석이 아님: 코드 블록 안의 # 는 소제목이 아니다

aws ec2 create-security-group --group-name web
```

### 모범 사례

- 인바운드는 필요한 포트만 연다.
- 출처는 ALB 보안 그룹으로 지정한다.
"""


def words(text: str) -> set[str]:
    return set(re.findall(r"[0-9A-Za-z가-힣]+", text))


# ---------- 완료 기준: 재처리해도 같은 결과 ----------


def test_same_input_and_config_gives_identical_chunks():
    first = chunk_markdown(DOC, META)
    second = chunk_markdown(DOC, META)
    assert first == second and len(first) > 1


def test_line_endings_do_not_change_the_result():
    assert chunk_markdown(DOC.replace("\n", "\r\n"), META) == chunk_markdown(DOC, META)


def test_chunk_numbers_are_sequential_from_the_first_number():
    chunks = chunk_markdown(DOC, META)
    assert [c.chunk_no for c in chunks] == list(range(FIRST_CHUNK_NO, FIRST_CHUNK_NO + len(chunks)))


def test_chunks_carry_document_identity():
    chunks = chunk_markdown(DOC, META)
    assert {(c.doc_id, c.doc_version, c.unit_id, c.course_id) for c in chunks} == {("doc-vpc", 1, "saa-u3", "saa")}


def test_empty_document_has_no_chunks():
    assert chunk_markdown("  \n\n ", META) == []


# ---------- heading 전략 ----------


def test_heading_strategy_splits_by_sections_and_records_the_path():
    chunks = chunk_markdown(DOC, META, ChunkingConfig(max_chars=400, min_chars=0))
    paths = [tuple(c.source["heading_path"]) for c in chunks]
    assert ("VPC 네트워킹",) in paths and ("VPC 네트워킹", "서브넷") in paths
    assert ("VPC 네트워킹", "보안 그룹", "모범 사례") in paths


def test_heading_path_is_prefixed_to_the_text_when_enabled():
    chunks = chunk_markdown(DOC, META, ChunkingConfig(max_chars=400, min_chars=0))
    subnet = next(c for c in chunks if c.source["heading_path"] == ["VPC 네트워킹", "서브넷"])
    assert subnet.text.startswith("VPC 네트워킹 > 서브넷\n")


def test_heading_prefix_can_be_turned_off():
    chunks = chunk_markdown(DOC, META, ChunkingConfig(max_chars=400, min_chars=0, include_heading=False))
    assert not any(c.text.startswith("VPC 네트워킹") for c in chunks)
    assert all(c.source["heading_path"] for c in chunks)  # 경로는 source에 계속 남는다


def test_hash_inside_code_block_is_not_a_heading():
    chunks = chunk_markdown(DOC, META, ChunkingConfig(max_chars=2000, min_chars=0))
    assert not any("주석이 아님" in " ".join(c.source["heading_path"]) for c in chunks)
    assert any("코드 블록 안의" in c.text for c in chunks)


def test_table_and_code_block_stay_in_one_piece():
    chunks = chunk_markdown(DOC, META, ChunkingConfig(max_chars=300, min_chars=0))
    table = next(c for c in chunks if "| 퍼블릭 |" in c.text)
    assert "| 프라이빗 |" in table.text and "| --- | --- |" in table.text
    code = next(c for c in chunks if "```bash" in c.text)
    assert code.text.count("```") == 2  # 여는 줄과 닫는 줄이 같은 조각에 있다


def test_every_chunk_respects_the_size_limit():
    for limit in (120, 250, 600):
        config = ChunkingConfig(max_chars=limit, min_chars=0)
        chunks = chunk_markdown(DOC, META, config)
        assert all(len(c.text) <= limit for c in chunks), limit


def test_long_paragraph_is_split_without_losing_words():
    long_paragraph = " ".join(f"단어{i}" for i in range(300))
    chunks = chunk_markdown(f"## 긴 문단\n\n{long_paragraph}", META, ChunkingConfig(max_chars=200, min_chars=0))
    assert len(chunks) > 3 and all(len(c.text) <= 200 for c in chunks)
    assert words(long_paragraph) <= set().union(*(words(c.text) for c in chunks))


def test_no_body_content_is_lost():
    for config in (ChunkingConfig(max_chars=150, min_chars=0), ChunkingConfig(strategy="fixed", max_chars=150)):
        chunks = chunk_markdown(DOC, META, config)
        assert words(DOC) <= set().union(*(words(c.text) for c in chunks)), config.strategy


def test_short_pieces_are_merged_with_the_next_one_when_they_fit():
    doc = "## A\n\n짧다.\n\n## B\n\n" + "나" * 120
    separate = chunk_markdown(doc, META, ChunkingConfig(max_chars=300, min_chars=0))
    merged = chunk_markdown(doc, META, ChunkingConfig(max_chars=300, min_chars=50))
    assert len(separate) == 2 and len(merged) == 1
    assert merged[0].source["heading_path"] == ["A"] and merged[0].source["heading_paths"] == [["A"], ["B"]]
    assert "A\n짧다." in merged[0].text and "B\n" in merged[0].text  # 각 구간의 소제목이 본문에 남는다


def test_pieces_are_not_merged_when_the_result_would_exceed_the_limit():
    doc = "## A\n\n짧다.\n\n## B\n\n" + "나" * 95  # B만으로는 한도(100자) 안이지만 합치면 넘는다
    assert len(chunk_markdown(doc, META, ChunkingConfig(max_chars=100, min_chars=50))) == 2


def test_default_min_chars_follows_max_chars_and_is_part_of_the_fingerprint():
    config = ChunkingConfig(max_chars=400)
    assert config.min_chars == 100 and config.fingerprint == ChunkingConfig(max_chars=400, min_chars=100).fingerprint
    assert config.fingerprint != ChunkingConfig(max_chars=400, min_chars=0).fingerprint


def test_very_long_heading_does_not_take_over_the_chunk():
    doc = "## " + "제목" * 200 + "\n\n본문 내용입니다."
    chunks = chunk_markdown(doc, META, ChunkingConfig(max_chars=300, min_chars=0))
    assert all(len(c.text) <= 300 for c in chunks) and "본문 내용입니다." in chunks[0].text


# ---------- fixed 전략 ----------


def test_fixed_strategy_respects_size_and_records_offsets():
    config = ChunkingConfig(strategy="fixed", max_chars=100)
    chunks = chunk_markdown(DOC, META, config)
    assert all(len(c.text) <= 100 for c in chunks)
    assert all(c.source["strategy"] == "fixed" and c.source["start"] < c.source["end"] for c in chunks)


def test_fixed_overlap_repeats_the_end_of_the_previous_piece():
    text = " ".join(f"w{i:03d}" for i in range(120))
    plain = chunk_markdown(text, META, ChunkingConfig(strategy="fixed", max_chars=100, overlap_chars=0))
    overlap = chunk_markdown(text, META, ChunkingConfig(strategy="fixed", max_chars=100, overlap_chars=30))
    assert len(overlap) > len(plain)
    assert words(overlap[0].text) & words(overlap[1].text)
    assert not words(plain[0].text) & words(plain[1].text)


# ---------- 설정과 지문 ----------


def test_fingerprint_is_stable_and_changes_with_the_config():
    a, b = ChunkingConfig(), ChunkingConfig(max_chars=400)
    assert a.fingerprint == ChunkingConfig().fingerprint and a.fingerprint != b.fingerprint
    assert len(a.fingerprint) == 8


def test_source_records_how_the_chunk_was_made():
    config = ChunkingConfig(max_chars=400)
    chunk = chunk_markdown(DOC, META, config)[0]
    assert chunk.source["chunking"] == config.fingerprint and chunk.source["strategy"] == "heading"
    assert chunk.source["title"] == "VPC 설계 가이드"


def test_different_configs_can_produce_different_chunkings():
    small = chunk_markdown(DOC, META, ChunkingConfig(max_chars=80, min_chars=0))
    large = chunk_markdown(DOC, META, ChunkingConfig(max_chars=1500, min_chars=0))
    assert len(small) > len(large)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"strategy": "semantic"},
        {"max_chars": 5},
        {"max_chars": 100, "min_chars": 200},
        {"max_chars": 100, "overlap_chars": 60},
        {"max_chars": "600"},
    ],
)
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        ChunkingConfig(**kwargs)
