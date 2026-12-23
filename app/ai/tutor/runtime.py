import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from psycopg import Connection, sql

from app.ai import llm_calls
from app.ai.llm_calls import CallOwner, CallResult, FeatureModel
from app.ai.rag.embedding import Embedder, HashingEmbedder
from app.ai.rag.factory import EmbeddingConfigError, create_embedder
from app.ai.settings import SettingsError, load_tutor_config
from app.ai.tutor.aws_documentation import AwsDocumentation, load_aws_documentation
from app.ai.tutor.guards import llm_exam_checker, llm_exam_request_policy, llm_input_policy, llm_semantic_checker
from app.ai.tutor.litellm_aux import LiteLLMAuxModel
from app.ai.tutor.litellm_llm import LiteLLMTutorModel
from app.ai.tutor.models import PlanTurn, TutorConfig, TutorDeps, TutorModelError
from app.ai.tutor.ports import LLM, AuxLLM, AuxReply, Chunk, LLMReply, make_chunk_id
from app.ai.tutor.prompting import MAX_HISTORY_TURNS
from app.backend.errors import ApiError
from app.safety.harness.context import HarnessContext
from app.safety.harness.hooks import InputPolicy
from app.safety.harness.input_checks import mask_pii
from app.safety.harness.metering import GuardMeter
from app.safety.harness.output_checks import ExamSemanticChecker, SemanticChecker, mask_secrets


@dataclass(frozen=True)
class TutorRuntime:
    embedder: Embedder = field(default_factory=HashingEmbedder)
    config: TutorConfig = field(default_factory=TutorConfig)
    llm_for_model: Callable[[str], LLM] | None = None
    # (모델 이름, 추론 강도, JSON 응답 여부) → 보조 모델. 질문 재작성과 근거 재정렬에 쓴다
    aux_for_model: Callable[[str, str | None, bool], AuxLLM] | None = None
    input_policy: InputPolicy | None = None
    exam_request_policy: InputPolicy | None = None  # 시험 중 정답 요청 판정(POST-EXAM-01 입력)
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
                    WHERE u.course_id = %s AND u.is_active AND u.unit_id = ANY(%s::text[]) AND v.status = 'completed'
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
                WHERE u.course_id = %s AND u.is_active AND u.unit_id = ANY(%s::text[]) AND v.status = 'completed'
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


def configured_features(db: Connection) -> set[str]:
    """최신 설정 버전에서 모델이 정해진 기능 목록."""
    rows = db.execute(
        "SELECT feature FROM feature_models WHERE config_version = (SELECT max(config_version) FROM model_configs)"
    ).fetchall()
    return {row["feature"] for row in rows}


def has_model_and_checkers(ctx: HarnessContext, runtime: TutorRuntime) -> bool:
    """답을 만들고 내보내는 데 필요한 모델과 검사기가 있는가."""
    return not (
        runtime.llm_for_model is None
        or runtime.input_policy is None
        or runtime.semantic_checker is None
        or (ctx.is_exam and (
            runtime.exam_request_policy is None or runtime.exam_semantic_checker is None or ctx.exam_question_id is None
        ))
    )


def tutor_ready(db: Connection, ctx: HarnessContext, runtime: TutorRuntime) -> bool:
    """그래프를 돌리기 전의 확인. with_llm_guards로 검사기를 채운 runtime을 넘긴다.

    생성 직전에만 확인하면 근거를 찾지 못한 질문은 생성을 건너뛰고 출력 검사로 가서, 설정 누락이
    '차단'으로 기록된다.
    """
    return has_model_and_checkers(ctx, runtime) and "tutor" in configured_features(db)


def _learner(ctx: HarnessContext) -> CallOwner:
    return CallOwner.learner(ctx.user_id, ctx.request_id, ctx.trace_id)


class _AnswerCall:
    """답변 모델(generate)을 공통 호출 모듈이 부르는 complete 모양으로 감싼다."""

    def __init__(self, model: LLM, question: str, chunks: Sequence[Chunk]) -> None:
        self.model, self.question, self.chunks = model, question, chunks

    def complete(self, *, prompt: str, max_output_tokens: int) -> LLMReply:
        return self.model.generate(
            prompt=prompt, question=self.question, chunks=self.chunks, max_output_tokens=max_output_tokens,
        )


def _call(
    db: Connection, owner: CallOwner, model: FeatureModel, client, prompt: str, max_output_tokens: int,
) -> CallResult:
    """모델을 한 번 부르고 사용량을 남긴다. 요청 토큰 예약은 Hook이 하므로 budget을 넘기지 않는다."""
    try:
        result = llm_calls.call_model(model, owner, prompt, max_output_tokens, client=_Logged(client, model))
    except llm_calls.LLMCallError as error:
        raise TutorModelError("Model call failed") from error
    result.record(db)
    return result


class _Logged:
    """공통 모듈은 공급자 예외를 ProviderError로 바꾸며 버린다. 503의 원인을 알 수 있게 종류만 먼저 남긴다."""

    def __init__(self, client, model: FeatureModel) -> None:
        self.client, self.model = client, model

    def complete(self, *, prompt: str, max_output_tokens: int):
        try:
            return self.client.complete(prompt=prompt, max_output_tokens=max_output_tokens)
        except Exception as error:
            logging.getLogger(__name__).error(
                "tutor model call failed: feature=%s model=%s error=%s",
                self.model.feature, self.model.model_id, type(error).__name__,
            )
            raise


class MeteredTutorModel:
    def __init__(
        self, db: Connection, ctx: HarnessContext, runtime: TutorRuntime, *, owner: CallOwner | None = None,
    ) -> None:
        self.db = db
        self.ctx = ctx
        self.runtime = runtime
        self.owner = owner or _learner(ctx)
        self.usage: dict | None = None

    def generate(self, *, prompt: str, question: str, chunks: Sequence[Chunk], max_output_tokens: int) -> LLMReply:
        runtime = self.runtime
        if not has_model_and_checkers(self.ctx, runtime):
            raise TutorModelError("Tutor model or policy unavailable")
        config = llm_calls.load_feature_model(self.db, "tutor")
        if config is None:
            raise TutorModelError("Tutor model is not configured")
        client = _AnswerCall(runtime.llm_for_model(config.model_id), question, chunks)
        result = _call(self.db, self.owner, config, client, prompt, max_output_tokens)
        usage, reply = result.usage, result.reply
        self.usage = {
            "model": usage.model_id, "inputTokens": usage.input_tokens, "outputTokens": usage.output_tokens,
            "latencyMs": usage.latency_ms,
            "costUsd": float(usage.cost_usd) if usage.cost_usd is not None else None,
        }
        if reply.truncated:
            # 사용량은 남겼다. 답을 못 읽었으므로 '자료에 없음'이 아니라 장애로 알린다
            logging.getLogger(__name__).error("tutor answer truncated at %d output tokens (LMS_ANSWER_MAX_OUTPUT_TOKENS)", max_output_tokens)
            raise TutorModelError("Tutor answer was cut off")
        return reply


class MeteredAuxModel:
    """질문 재작성과 근거 재정렬 모델. 관리자가 feature(tutor_rewrite, tutor_rerank)에 고른 모델로 부르고 사용량을 남긴다."""

    def __init__(
        self, db: Connection, ctx: HarnessContext, runtime: TutorRuntime, feature: str, *,
        effort: str | None = None, json_output: bool = False, owner: CallOwner | None = None,
    ) -> None:
        self.db, self.ctx, self.runtime, self.feature = db, ctx, runtime, feature
        self.effort, self.json_output = effort, json_output
        self.owner = owner or _learner(ctx)

    def complete(self, *, prompt: str, max_output_tokens: int) -> AuxReply:
        if self.runtime.aux_for_model is None:
            raise TutorModelError("Auxiliary model unavailable")
        config = llm_calls.load_feature_model(self.db, self.feature)
        if config is None:
            raise TutorModelError("Auxiliary model is not configured")
        client = self.runtime.aux_for_model(config.model_id, self.effort, self.json_output)
        return _call(self.db, self.owner, config, client, prompt, max_output_tokens).reply


def with_llm_guards(
    db: Connection, ctx: HarnessContext, runtime: TutorRuntime, *,
    owner: CallOwner | None = None, meter: GuardMeter | None = None,
) -> tuple[TutorRuntime, list[str]]:
    """입력 정책과 안전성 검사기를 채운 runtime. 이미 끼운 검사기는 그대로 둔다.

    튜터 모델이 설정돼 있지 않으면 채우지 않는다. 그러면 지금처럼 503이 된다(설정 누락이 '차단'으로 보이지 않게).
    검사 호출은 llm_usage에 feature='tutor'로 남아 일일 사용량에 합산된다. meter를 주면 요청 Hook의
    LIM-TOKEN-01에도 들어가며, 그 검사기는 meter에 묶인 Hook의 검사 단계에서만 부를 수 있다.

    두 번째 값은 판정을 받지 못한 검사 목록이다. 비어 있지 않으면 하네스는 답을 막은 상태이고, 호출한 쪽은 요청 토큰
    상한 위반이 아닌 한 정책 차단이 아니라 장애(503)로 응답해야 한다(학습자에게 신고할 '차단'으로 보이면 안 된다).
    """
    if not runtime.llm_guards or runtime.aux_for_model is None or "tutor" not in configured_features(db):
        return runtime, []
    model = MeteredAuxModel(db, ctx, runtime, "tutor", json_output=True, owner=owner)
    wrap = meter.wrap if meter else lambda checked, purpose: checked
    max_out = runtime.config.guard_max_output_tokens
    failures: list[str] = []
    guarded = replace(
        runtime,
        input_policy=runtime.input_policy or llm_input_policy(
            wrap(model, "input_policy"), lambda: failures.append("input_policy"), max_out),
        exam_request_policy=runtime.exam_request_policy or llm_exam_request_policy(
            wrap(model, "exam_request"), lambda: failures.append("exam_request"), max_out),
        semantic_checker=runtime.semantic_checker or llm_semantic_checker(
            wrap(model, "safety"), lambda: failures.append("safety"), max_out),
        exam_semantic_checker=runtime.exam_semantic_checker or llm_exam_checker(
            wrap(model, "exam"), lambda: failures.append("exam"), max_out),
    )
    return guarded, failures


@dataclass(frozen=True)
class AssembledTutor:
    """요청 하나의 튜터 구성. 라우터와 오탐 승인 후 재실행이 같은 조립을 쓴다.

    deps.hooks_factory는 비어 있다. 호출한 쪽이 replace로 자기 Hook을 넣는다.
    """

    deps: TutorDeps
    model: MeteredTutorModel  # usage가 있으면 답변 호출의 사용량을 남긴 것이다
    runtime: TutorRuntime  # 검사기를 채운 runtime. 요청 토큰 예산과 무관해 Hook 밖(인용 재검사)에서도 부를 수 있다
    hook_runtime: TutorRuntime  # Hook에 줄 검사기. meter를 줬으면 요청 토큰에 합산된다
    guard_failures: list[str]


def _recent_turns(db: Connection, ctx: HarnessContext, masked) -> tuple[PlanTurn, ...]:
    """같은 대화의 최근 문답(오래된 것부터). 근거를 달아 답한 학습 모드 문답만 쓴다.

    시험 중에는 앞 대화를 넣지 않는다. 대화의 소유자는 라우터가 확인한다.
    """
    if ctx.is_exam or not ctx.thread_id:
        return ()
    rows = db.execute(
        """
        SELECT safe_message, answer FROM tutor_turns
        WHERE thread_id = %s AND mode = 'study' AND status = 'answered' AND jsonb_array_length(citations) > 0
        ORDER BY created_at DESC, turn_id DESC LIMIT %s
        """,
        (ctx.thread_id, MAX_HISTORY_TURNS),
    ).fetchall()
    return tuple(PlanTurn(masked(row["safe_message"]), masked(row["answer"] or "")) for row in reversed(rows))


def assemble_tutor(
    db: Connection, ctx: HarnessContext, runtime: TutorRuntime, names: tuple[str, ...], *,
    owner: CallOwner | None = None, meter: GuardMeter | None = None,
) -> AssembledTutor | None:
    """준비되지 않았으면(모델이나 검사기 없음) None. owner를 주지 않으면 학습자 사용량으로 남는다."""
    guarded, failures = with_llm_guards(db, ctx, runtime, owner=owner)
    if not tutor_ready(db, ctx, guarded):
        return None
    hook_runtime = guarded
    if meter is not None:
        hook_runtime, metered_failures = with_llm_guards(db, ctx, runtime, owner=owner, meter=meter)
        failures = metered_failures
    model = MeteredTutorModel(db, ctx, guarded, owner=owner)
    cfg = guarded.config
    # 관리자가 기능별 모델을 고른 경우에만 질문 재작성과 근거 재정렬을 쓴다(고르지 않으면 건너뛴다)
    features = configured_features(db) if guarded.aux_for_model is not None and (cfg.rewrite or cfg.rerank) else set()
    rewriter = (
        MeteredAuxModel(db, ctx, guarded, "tutor_rewrite", json_output=True, owner=owner)
        if cfg.rewrite and cfg.keyword_search and "tutor_rewrite" in features else None
    )
    reranker = (
        MeteredAuxModel(db, ctx, guarded, "tutor_rerank", effort=cfg.rerank_effort, json_output=True, owner=owner)
        if cfg.rerank and "tutor_rerank" in features else None
    )
    unit = None
    if ctx.unit_id:
        unit = db.execute("SELECT title FROM units WHERE unit_id = %s", (ctx.unit_id,)).fetchone()
    course = db.execute("SELECT title FROM courses WHERE course_id = %s", (ctx.course_id,)).fetchone()

    def masked(text: str) -> str:
        return mask_secrets(mask_pii(text, names).text)[0]

    deps = TutorDeps(
        unit_title=masked(unit["title"]) if unit else None,
        course_title=masked(course["title"]) if course else None,
        history=_recent_turns(db, ctx, masked) if rewriter is not None and (cfg.plan_history_token_budget or cfg.answer_history_token_budget) else (),
        retriever=DocumentRetriever(
            db, guarded.embedder, names, limit=cfg.rerank_candidates if reranker else cfg.top_k,
            keyword=cfg.keyword_search, min_score=cfg.min_score,
        ),
        llm=model,
        rewriter=rewriter,
        reranker=reranker,
        aws_documentation=guarded.aws_documentation,
        registered_names=names,
        config=cfg,
        hooks_factory=lambda context: None,
    )
    return AssembledTutor(deps, model, guarded, hook_runtime, failures)
