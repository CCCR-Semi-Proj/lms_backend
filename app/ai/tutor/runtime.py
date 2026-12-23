import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from secrets import token_hex
from time import monotonic

import numpy as np
from psycopg import Connection, sql

from app.ai.rag.embedding import Embedder, HashingEmbedder
from app.ai.rag.factory import EmbeddingConfigError, create_embedder
from app.ai.settings import SettingsError, load_tutor_config
from app.ai.tutor.aws_documentation import AwsDocumentation, load_aws_documentation
from app.ai.tutor.guards import llm_exam_checker, llm_input_policy, llm_semantic_checker
from app.ai.tutor.litellm_aux import LiteLLMAuxModel
from app.ai.tutor.litellm_llm import LiteLLMTutorModel
from app.ai.tutor.models import TutorConfig, TutorModelError
from app.ai.tutor.ports import LLM, AuxLLM, AuxReply, Chunk, LLMReply, make_chunk_id
from app.backend.errors import ApiError
from app.safety.harness.context import HarnessContext
from app.safety.harness.hooks import InputPolicy
from app.safety.harness.input_checks import mask_pii
from app.safety.harness.output_checks import ExamSemanticChecker, SemanticChecker, mask_secrets


@dataclass(frozen=True)
class TutorRuntime:
    embedder: Embedder = field(default_factory=HashingEmbedder)
    config: TutorConfig = field(default_factory=TutorConfig)
    llm_for_model: Callable[[str], LLM] | None = None
    # (모델 이름, 추론 강도, JSON 응답 여부) → 보조 모델. 질문 재작성과 근거 재정렬에 쓴다
    aux_for_model: Callable[[str, str | None, bool], AuxLLM] | None = None
    input_policy: InputPolicy | None = None
    semantic_checker: SemanticChecker | None = None
    exam_semantic_checker: ExamSemanticChecker | None = None
    aws_documentation: AwsDocumentation | None = None
    llm_guards: bool = False  # 켜면 비어 있는 검사기를 튜터 모델을 쓰는 LLM 검사기로 채운다(with_llm_guards)


def get_tutor_runtime() -> TutorRuntime:
    try:
        embedder = create_embedder()
        config = load_tutor_config()
    except (EmbeddingConfigError, SettingsError) as exc:
        logging.getLogger(__name__).error("tutor unavailable: %s", exc)
        raise ApiError(503, "TUTOR_UNAVAILABLE", "현재 AI 튜터를 사용할 수 없습니다.") from None
    # 모델 이름은 DB의 모델 설정(feature_models)에서 온다. 입력 정책과 안전성 검사기가 없으면 모델을 부르지 않는다
    # 검사기는 요청마다 만든다(사용량을 그 요청에 남긴다)
    return TutorRuntime(
        embedder=embedder, config=config, llm_for_model=LiteLLMTutorModel,
        aux_for_model=lambda model, effort, json_output: LiteLLMAuxModel(
            model, reasoning_effort=effort, json_output=json_output,
        ),
        aws_documentation=_configured_aws_documentation(),
        llm_guards=True,
    )


def _configured_aws_documentation() -> AwsDocumentation | None:
    try:
        return load_aws_documentation()
    except ValueError as exc:
        logging.getLogger(__name__).error("%s", exc)
        return None


# 벡터와 키워드 검색이 각각 후보 몇 개까지 순위를 매기는지, 순위 결합(RRF)의 상수
VECTOR_CANDIDATES = 50
KEYWORD_CANDIDATES = 50
RRF_K = 60


class DocumentRetriever:
    def __init__(
        self, db: Connection, embedder: Embedder, registered_names: tuple[str, ...], limit: int = TutorConfig.top_k,
        *, keyword: bool = False, min_score: float = 0.0,
    ) -> None:
        """keyword를 켜면 벡터 순위와 키워드 순위를 RRF로 합쳐 limit개를 돌려준다.

        이때 min_score는 질문 단위로 적용한다. 가장 높은 벡터 점수가 min_score보다 낮으면 근거가 없는 질문으로 보고
        아무것도 돌려주지 않는다(청크별로 거르면 키워드로 찾은 청크가 빠진다). 끄면 예전처럼 벡터 순위 limit개다.
        """
        self.limit = limit
        self.db = db
        self.embedder = embedder
        self.registered_names = registered_names
        self.keyword = keyword
        self.min_score = min_score

    def search(
        self, *, query: str, course_id: str, unit_ids: Sequence[str], extra_queries: Sequence[str] = (),
    ) -> list[Chunk]:
        """extra_queries(질문 재작성)는 키워드 검색을 켠 경우에만 쓴다. 각 문장의 벡터·키워드 순위를 모두 합친다."""
        if not unit_ids:
            return []
        queries = [query, *(q for q in extra_queries if q and q != query)] if self.keyword else [query]
        try:
            vector = np.asarray(self.embedder.embed(queries), dtype=np.float32)
        except Exception as exc:  # 공급자 오류(인증, 네트워크, 한도). 튜터는 사용 불가로 응답한다
            logging.getLogger(__name__).error("query embedding failed: %s", type(exc).__name__)
            raise TutorModelError("Query embedding failed") from exc
        if vector.shape != (len(queries), self.embedder.dimension) or not np.isfinite(vector).all():
            raise TutorModelError("Invalid query embedding")
        if not np.any(vector[0]):
            return []
        extension = self.db.execute(
            """
            SELECT n.nspname FROM pg_extension e JOIN pg_namespace n ON n.oid = e.extnamespace
            WHERE e.extname = 'vector'
            """
        ).fetchone()
        if not extension:
            raise TutorModelError("Vector extension unavailable")
        if self.keyword:
            return self._hybrid(queries, vector, course_id, unit_ids, extension["nspname"])
        rows = self.db.execute(
            sql.SQL(
                """
                WITH latest AS (
                    SELECT DISTINCT ON (v.doc_id) v.doc_id, v.version, v.title, v.embedding_model_id
                    FROM document_versions v
                    JOIN documents d USING (doc_id)
                    JOIN units u USING (unit_id)
                    WHERE u.course_id = %s AND u.unit_id = ANY(%s::text[]) AND v.status = 'completed'
                    ORDER BY v.doc_id, v.version DESC
                ), scored AS (
                    SELECT c.doc_id, c.doc_version, c.chunk_no, c.unit_id, c.body, l.title,
                        CASE WHEN {vector_schema}.vector_dims(c.embedding) = %s THEN
                            c.embedding OPERATOR({vector_schema}.<=>) %s::{vector_schema}.vector
                        END AS distance
                    FROM latest l JOIN document_chunks c ON c.doc_id = l.doc_id AND c.doc_version = l.version
                    WHERE l.embedding_model_id = %s
                )
                SELECT *, 1 - distance AS score FROM scored
                WHERE distance < 1
                ORDER BY distance, doc_id, doc_version, chunk_no LIMIT %s
                """
            ).format(vector_schema=sql.Identifier(extension["nspname"])),
            (
                course_id, list(unit_ids), self.embedder.dimension, str(vector[0].tolist()), self.embedder.model_id,
                self.limit,
            ),
        ).fetchall()
        return [
            Chunk(
                chunk_id=make_chunk_id(row["doc_id"], row["doc_version"], row["chunk_no"]),
                unit_id=row["unit_id"], doc_id=row["doc_id"], doc_version=row["doc_version"],
                chunk_no=row["chunk_no"], title=self._mask(row["title"]), text=self._mask(row["body"]),
                score=row["score"],
            )
            for row in rows
        ]

    def _hybrid(
        self, queries: Sequence[str], vectors: np.ndarray, course_id: str, unit_ids: Sequence[str], schema: str,
    ) -> list[Chunk]:
        """질문마다 벡터 순위와 키워드 순위를 매기고, 모든 순위를 RRF로 합쳐 상위 limit개를 돌려준다."""
        n = len(queries)
        distances, vec_ctes, kw_ctes, params_scope = [], [], [], []
        for i in range(n):
            distances.append(
                f"CASE WHEN {{vector_schema}}.vector_dims(c.embedding) = %s THEN "
                f"c.embedding OPERATOR({{vector_schema}}.<=>) %s::{{vector_schema}}.vector END AS d{i}"
            )
            params_scope += [self.embedder.dimension, str(vectors[i].tolist())]
        params_ctes: list[object] = []
        for i, text in enumerate(queries):
            vec_ctes.append(
                f"vec{i} AS (SELECT doc_id, doc_version, chunk_no, 1 - d{i} AS score, "
                f"row_number() OVER (ORDER BY d{i}, doc_id, doc_version, chunk_no) AS rn "
                f"FROM scope WHERE d{i} < 1 ORDER BY d{i}, doc_id, doc_version, chunk_no LIMIT %s)"
            )
            kw_ctes.append(
                f"q{i} AS (SELECT to_tsquery('simple', array_to_string("
                f"ARRAY(SELECT DISTINCT unnest(search_tokens(%s))), ' | ')) AS query), "
                f"kw{i} AS (SELECT s.doc_id, s.doc_version, s.chunk_no, row_number() OVER ("
                f"ORDER BY ts_rank(s.search_vec, q{i}.query) DESC, s.doc_id, s.doc_version, s.chunk_no) AS rn "
                f"FROM scope s, q{i} WHERE s.search_vec @@ q{i}.query "
                f"ORDER BY ts_rank(s.search_vec, q{i}.query) DESC, s.doc_id, s.doc_version, s.chunk_no LIMIT %s)"
            )
            params_ctes += [VECTOR_CANDIDATES, text, KEYWORD_CANDIDATES]
        ctes = ", ".join(f"{v}, {k}" for v, k in zip(vec_ctes, kw_ctes, strict=True))
        ranked = " UNION ALL ".join(
            f"SELECT doc_id, doc_version, chunk_no, rn FROM vec{i} UNION ALL SELECT doc_id, doc_version, chunk_no, rn FROM kw{i}"
            for i in range(n)
        )
        best = " UNION ALL ".join(f"SELECT score FROM vec{i}" for i in range(n))
        score = ", ".join(f"1 - s.d{i}" for i in range(n))
        text = f"""
            WITH latest AS (
                SELECT DISTINCT ON (v.doc_id) v.doc_id, v.version, v.title, v.embedding_model_id
                FROM document_versions v
                JOIN documents d USING (doc_id)
                JOIN units u USING (unit_id)
                WHERE u.course_id = %s AND u.unit_id = ANY(%s::text[]) AND v.status = 'completed'
                ORDER BY v.doc_id, v.version DESC
            ), scope AS (
                SELECT c.doc_id, c.doc_version, c.chunk_no, c.unit_id, c.body, l.title, c.search_vec,
                    {", ".join(distances)}
                FROM latest l JOIN document_chunks c ON c.doc_id = l.doc_id AND c.doc_version = l.version
                WHERE l.embedding_model_id = %s
            ), {ctes}, fused AS (
                SELECT doc_id, doc_version, chunk_no, sum(1.0 / (%s + rn)) AS rrf
                FROM ({ranked}) ranked
                GROUP BY doc_id, doc_version, chunk_no
            )
            SELECT s.doc_id, s.doc_version, s.chunk_no, s.unit_id, s.body, s.title,
                coalesce(greatest({score}), 0) AS score, (SELECT max(score) FROM ({best}) b) AS best
            FROM fused f JOIN scope s USING (doc_id, doc_version, chunk_no)
            ORDER BY f.rrf DESC, s.doc_id, s.doc_version, s.chunk_no LIMIT %s
        """
        rows = self.db.execute(
            sql.SQL(text).format(vector_schema=sql.Identifier(schema)),
            (course_id, list(unit_ids), *params_scope, self.embedder.model_id, *params_ctes, RRF_K, self.limit),
        ).fetchall()
        if not rows:
            return []
        best_score = rows[0]["best"]
        if self.min_score > 0 and (best_score is None or best_score < self.min_score):
            return []
        return [self._chunk(row) for row in rows]

    def _chunk(self, row: dict) -> Chunk:
        return Chunk(
            chunk_id=make_chunk_id(row["doc_id"], row["doc_version"], row["chunk_no"]),
            unit_id=row["unit_id"], doc_id=row["doc_id"], doc_version=row["doc_version"],
            chunk_no=row["chunk_no"], title=self._mask(row["title"]), text=self._mask(row["body"]),
            score=max(float(row["score"]), 0.0),
        )

    def _mask(self, text: str) -> str:
        return mask_secrets(mask_pii(text, self.registered_names).text)[0]


def _feature_model(db: Connection, feature: str) -> dict | None:
    """관리자가 이 기능에 고른 모델(최신 설정 버전)과 단가. 고르지 않았으면 None."""
    return db.execute(
        """
        SELECT f.config_version, m.model_id, m.input_per_1k_usd, m.output_per_1k_usd
        FROM feature_models f JOIN llm_models m USING (model_id)
        WHERE f.feature = %s AND f.config_version = (SELECT max(config_version) FROM model_configs)
        """,
        (feature,),
    ).fetchone()


def configured_features(db: Connection) -> set[str]:
    """최신 설정 버전에서 모델이 정해진 기능 목록."""
    rows = db.execute(
        "SELECT feature FROM feature_models WHERE config_version = (SELECT max(config_version) FROM model_configs)"
    ).fetchall()
    return {row["feature"] for row in rows}


def _record_usage(
    db: Connection, ctx: HarnessContext, feature: str, config: dict, input_tokens: int | None, output_tokens: int | None,
    latency_ms: int,
):
    """모델 호출 한 건을 llm_usage에 남기고 비용을 돌려준다. 사용량을 모르면 비용은 None이다."""
    cost = None
    if input_tokens is not None and output_tokens is not None:
        cost = (input_tokens * config["input_per_1k_usd"] + output_tokens * config["output_per_1k_usd"]) / 1000
    db.execute(
        """
        INSERT INTO llm_usage (
            usage_id, user_id, model_id, feature, config_version, request_id, trace_id,
            input_tokens, output_tokens, latency_ms, cost_usd, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, clock_timestamp())
        """,
        (
            f"usage-{token_hex(16)}", ctx.user_id, config["model_id"], feature, config["config_version"],
            ctx.request_id, ctx.trace_id, input_tokens, output_tokens, latency_ms, cost,
        ),
    )
    return cost


def has_model_and_checkers(ctx: HarnessContext, runtime: TutorRuntime) -> bool:
    """답을 만들고 내보내는 데 필요한 모델과 검사기가 있는가."""
    return not (
        runtime.llm_for_model is None
        or runtime.input_policy is None
        or runtime.semantic_checker is None
        or (ctx.is_exam and (runtime.exam_semantic_checker is None or ctx.exam_question_id is None))
    )


def tutor_ready(db: Connection, ctx: HarnessContext, runtime: TutorRuntime) -> bool:
    """그래프를 돌리기 전의 확인. with_llm_guards로 검사기를 채운 runtime을 넘긴다.

    생성 직전에만 확인하면 근거를 찾지 못한 질문은 생성을 건너뛰고 출력 검사로 가서, 설정 누락이
    '차단'으로 기록된다.
    """
    return has_model_and_checkers(ctx, runtime) and "tutor" in configured_features(db)


class MeteredTutorModel:
    def __init__(self, db: Connection, ctx: HarnessContext, runtime: TutorRuntime) -> None:
        self.db = db
        self.ctx = ctx
        self.runtime = runtime
        self.usage: dict | None = None

    def generate(self, *, prompt: str, question: str, chunks: Sequence[Chunk], max_output_tokens: int) -> LLMReply:
        runtime = self.runtime
        if not has_model_and_checkers(self.ctx, runtime):
            raise TutorModelError("Tutor model or policy unavailable")
        config = _feature_model(self.db, "tutor")
        if config is None:
            raise TutorModelError("Tutor model is not configured")
        model_id = config["model_id"]
        model = runtime.llm_for_model(model_id)
        started = monotonic()
        reply = model.generate(prompt=prompt, question=question, chunks=chunks, max_output_tokens=max_output_tokens)
        latency_ms = round((monotonic() - started) * 1000)
        input_tokens, output_tokens = reply.input_tokens, reply.output_tokens
        if any(value is not None and (type(value) is not int or value < 0) for value in (input_tokens, output_tokens)):
            raise TutorModelError("Invalid tutor usage")
        cost = _record_usage(self.db, self.ctx, "tutor", config, input_tokens, output_tokens, latency_ms)
        self.usage = {
            "model": model_id, "inputTokens": input_tokens, "outputTokens": output_tokens,
            "latencyMs": latency_ms, "costUsd": float(cost) if cost is not None else None,
        }
        if reply.truncated:
            # 사용량을 남긴 뒤 올린다. 잘린 답은 '근거 없음'이 아니라 장애다
            logging.getLogger(__name__).error(
                "tutor answer truncated at %d output tokens (LMS_ANSWER_MAX_OUTPUT_TOKENS)", max_output_tokens,
            )
            raise TutorModelError("Tutor answer was truncated")
        return reply


class MeteredAuxModel:
    """질문 재작성과 근거 재정렬 모델. 관리자가 feature(tutor_rewrite, tutor_rerank)에 고른 모델로 부르고 사용량을 남긴다."""

    def __init__(
        self, db: Connection, ctx: HarnessContext, runtime: TutorRuntime, feature: str, *,
        effort: str | None = None, json_output: bool = False,
    ) -> None:
        self.db, self.ctx, self.runtime, self.feature = db, ctx, runtime, feature
        self.effort, self.json_output = effort, json_output

    def complete(self, *, prompt: str, max_output_tokens: int) -> AuxReply:
        if self.runtime.aux_for_model is None:
            raise TutorModelError("Auxiliary model unavailable")
        config = _feature_model(self.db, self.feature)
        if config is None:
            raise TutorModelError("Auxiliary model is not configured")
        model = self.runtime.aux_for_model(config["model_id"], self.effort, self.json_output)
        started = monotonic()
        reply = model.complete(prompt=prompt, max_output_tokens=max_output_tokens)
        latency_ms = round((monotonic() - started) * 1000)
        if any(v is not None and (type(v) is not int or v < 0) for v in (reply.input_tokens, reply.output_tokens)):
            raise TutorModelError("Invalid auxiliary usage")
        _record_usage(self.db, self.ctx, self.feature, config, reply.input_tokens, reply.output_tokens, latency_ms)
        return reply


def with_llm_guards(db: Connection, ctx: HarnessContext, runtime: TutorRuntime) -> tuple[TutorRuntime, list[str]]:
    """입력 정책과 안전성 검사기를 채운 runtime. 이미 끼운 검사기는 그대로 둔다.

    튜터 모델이 설정돼 있지 않으면 채우지 않는다. 그러면 지금처럼 503이 된다(설정 누락이 '차단'으로 보이지 않게).
    검사 호출은 llm_usage에 feature='tutor'로 남아 일일 사용량에 합산된다. 입력 검사와 출력 검사 시점에는 하네스의
    요청 토큰 예약을 쓸 수 없어 LIM-TOKEN-01에는 들어가지 않는다.

    두 번째 값은 판정을 받지 못한 검사 목록이다. 비어 있지 않으면 하네스는 답을 막은 상태이고, 호출한 쪽은 이것을
    정책 차단이 아니라 장애(503)로 응답해야 한다(학습자에게 신고할 '차단'으로 보이면 안 된다).
    """
    if not runtime.llm_guards or runtime.aux_for_model is None or "tutor" not in configured_features(db):
        return runtime, []
    model = MeteredAuxModel(db, ctx, runtime, "tutor", json_output=True)
    failures: list[str] = []
    limit = runtime.config.guard_max_output_tokens
    guarded = replace(
        runtime,
        input_policy=runtime.input_policy or llm_input_policy(model, lambda: failures.append("input_policy"), limit),
        semantic_checker=runtime.semantic_checker or llm_semantic_checker(model, lambda: failures.append("safety"), limit),
        exam_semantic_checker=runtime.exam_semantic_checker or llm_exam_checker(model, lambda: failures.append("exam"), limit),
    )
    return guarded, failures
