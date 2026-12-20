import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from secrets import token_hex
from time import monotonic

import numpy as np
from psycopg import Connection, sql

from app.ai.rag.embedding import Embedder, HashingEmbedder
from app.ai.rag.factory import EmbeddingConfigError, create_embedder
from app.ai.settings import SettingsError, load_tutor_config
from app.ai.tutor.litellm_llm import LiteLLMTutorModel
from app.ai.tutor.models import TutorConfig, TutorModelError
from app.ai.tutor.ports import LLM, Chunk, LLMReply, make_chunk_id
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
    input_policy: InputPolicy | None = None
    semantic_checker: SemanticChecker | None = None
    exam_semantic_checker: ExamSemanticChecker | None = None


def get_tutor_runtime() -> TutorRuntime:
    try:
        embedder = create_embedder()
        config = load_tutor_config()
    except (EmbeddingConfigError, SettingsError) as exc:
        logging.getLogger(__name__).error("tutor unavailable: %s", exc)
        raise ApiError(503, "TUTOR_UNAVAILABLE", "현재 AI 튜터를 사용할 수 없습니다.") from None
    # 모델 이름은 DB의 모델 설정(feature_models)에서 온다. 입력 정책과 안전성 검사기가 없으면 모델을 부르지 않는다
    return TutorRuntime(embedder=embedder, config=config, llm_for_model=LiteLLMTutorModel)


class DocumentRetriever:
    def __init__(
        self, db: Connection, embedder: Embedder, registered_names: tuple[str, ...], limit: int = TutorConfig.top_k,
    ) -> None:
        self.limit = limit
        self.db = db
        self.embedder = embedder
        self.registered_names = registered_names

    def search(self, *, query: str, course_id: str, unit_ids: Sequence[str]) -> list[Chunk]:
        if not unit_ids:
            return []
        try:
            vector = np.asarray(self.embedder.embed([query]), dtype=np.float32)
        except Exception as exc:  # 공급자 오류(인증, 네트워크, 한도). 튜터는 사용 불가로 응답한다
            logging.getLogger(__name__).error("query embedding failed: %s", type(exc).__name__)
            raise TutorModelError("Query embedding failed") from exc
        if vector.shape != (1, self.embedder.dimension) or not np.isfinite(vector).all():
            raise TutorModelError("Invalid query embedding")
        if not np.any(vector):
            return []
        extension = self.db.execute(
            """
            SELECT n.nspname FROM pg_extension e JOIN pg_namespace n ON n.oid = e.extnamespace
            WHERE e.extname = 'vector'
            """
        ).fetchone()
        if not extension:
            raise TutorModelError("Vector extension unavailable")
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

    def _mask(self, text: str) -> str:
        return mask_secrets(mask_pii(text, self.registered_names).text)[0]


class MeteredTutorModel:
    def __init__(self, db: Connection, ctx: HarnessContext, runtime: TutorRuntime) -> None:
        self.db = db
        self.ctx = ctx
        self.runtime = runtime
        self.usage: dict | None = None

    def generate(self, *, prompt: str, question: str, chunks: Sequence[Chunk], max_output_tokens: int) -> LLMReply:
        runtime = self.runtime
        if (
            runtime.llm_for_model is None
            or runtime.input_policy is None
            or runtime.semantic_checker is None
            or (self.ctx.is_exam and (runtime.exam_semantic_checker is None or self.ctx.exam_question_id is None))
        ):
            raise TutorModelError("Tutor model or policy unavailable")
        config = self.db.execute(
            """
            SELECT f.config_version, m.model_id, m.input_per_1k_usd, m.output_per_1k_usd
            FROM feature_models f JOIN llm_models m USING (model_id)
            WHERE f.feature = 'tutor' AND f.config_version = (SELECT max(config_version) FROM model_configs)
            """
        ).fetchone()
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
        cost = None
        if input_tokens is not None and output_tokens is not None:
            cost = (input_tokens * config["input_per_1k_usd"] + output_tokens * config["output_per_1k_usd"]) / 1000
        self.db.execute(
            """
            INSERT INTO llm_usage (
                usage_id, user_id, model_id, feature, config_version, request_id, trace_id,
                input_tokens, output_tokens, latency_ms, cost_usd, created_at
            ) VALUES (%s, %s, %s, 'tutor', %s, %s, %s, %s, %s, %s, %s, clock_timestamp())
            """,
            (
                f"usage-{token_hex(16)}", self.ctx.user_id, model_id, config["config_version"],
                self.ctx.request_id, self.ctx.trace_id, input_tokens, output_tokens, latency_ms, cost,
            ),
        )
        self.usage = {
            "model": model_id, "inputTokens": input_tokens, "outputTokens": output_tokens,
            "latencyMs": latency_ms, "costUsd": float(cost) if cost is not None else None,
        }
        return reply
