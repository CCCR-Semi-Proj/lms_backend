from decimal import Decimal

from pydantic import BaseModel, Field

from app.backend.admin.schemas import ModelFeature, ModelSettings, UpdateModelSettings
from app.backend.auth.accounts import AuthDatabase
from app.backend.errors import ApiError

FEATURE_LABELS: dict[ModelFeature, str] = {
    "tutor": "AI 튜터",
    "tutor_rewrite": "튜터 질문 재작성",
    "tutor_rerank": "튜터 근거 재정렬",
    "grader": "서술형 채점·재평가",
    "fp_judge": "오탐 판정",
    "quiz_gen": "문항 출제",
}


class StoredModelSettings(BaseModel):
    configVersion: int = 0
    perLearnerDailyTokenLimit: int = 0
    dailyBudgetUsd: Decimal = Decimal(0)
    featureModels: dict[ModelFeature, str] = Field(default_factory=dict)


def read_latest_config(db: AuthDatabase) -> StoredModelSettings:
    config = db.execute(
        """
        SELECT config_version AS "configVersion", per_learner_daily_token_limit AS "perLearnerDailyTokenLimit",
            daily_budget_usd AS "dailyBudgetUsd"
        FROM model_configs ORDER BY config_version DESC LIMIT 1
        """
    ).fetchone()
    if config is None:
        return StoredModelSettings()

    features = db.execute(
        "SELECT feature, model_id FROM feature_models WHERE config_version = %s",
        (config["configVersion"],),
    ).fetchall()
    return StoredModelSettings.model_validate({
        **config, "featureModels": {row["feature"]: row["model_id"] for row in features},
    })


def read_model_settings(db: AuthDatabase, config: StoredModelSettings) -> ModelSettings:
    models = db.execute(
        """
        SELECT model_id AS id, provider, input_per_1k_usd AS "inputPer1k", output_per_1k_usd AS "outputPer1k"
        FROM llm_models ORDER BY model_id
        """
    ).fetchall()
    usage = db.execute(
        """
        WITH local_day AS (SELECT date_trunc('day', now() AT TIME ZONE 'Asia/Seoul') AS start_local)
        SELECT coalesce(sum(cost_usd), 0) AS spend
        FROM llm_usage CROSS JOIN local_day
        WHERE created_at >= (start_local AT TIME ZONE 'Asia/Seoul')
            AND created_at < ((start_local + interval '1 day') AT TIME ZONE 'Asia/Seoul')
        """
    ).fetchone()
    return ModelSettings.model_validate({
        **config.model_dump(exclude={"featureModels"}),
        "features": [
            {"feature": feature, "label": label, "model": config.featureModels[feature]}
            for feature, label in FEATURE_LABELS.items()
            if feature in config.featureModels
        ],
        "availableModels": models,
        "todaySpendUsd": usage["spend"],
    })


def save_model_settings(
    db: AuthDatabase, body: UpdateModelSettings,
) -> tuple[StoredModelSettings, StoredModelSettings]:
    # Serialize writers even when no version has been created yet.
    db.execute("LOCK TABLE model_configs IN SHARE ROW EXCLUSIVE MODE")
    before = read_latest_config(db)
    if before.configVersion == 0 and "perLearnerDailyTokenLimit" not in body:
        raise ApiError(400, "INVALID_MODEL_SETTINGS", "초기 설정에는 학습자별 일일 토큰 상한이 필요합니다.")

    requested = body.get("features", [])
    replacements = {entry.feature: entry.model for entry in requested}
    if len(replacements) != len(requested):
        raise ApiError(400, "INVALID_MODEL_SETTINGS", "같은 기능의 모델을 두 번 지정할 수 없습니다.")
    if replacements:
        model_ids = sorted(set(replacements.values()))
        registered = db.execute(
            "SELECT model_id FROM llm_models WHERE model_id = ANY(%s::text[]) ORDER BY model_id FOR KEY SHARE",
            (model_ids,),
        ).fetchall()
        if len(registered) != len(model_ids):
            raise ApiError(400, "UNKNOWN_MODEL", "등록된 모델만 선택할 수 있습니다.")

    after = StoredModelSettings(
        configVersion=before.configVersion + 1,
        perLearnerDailyTokenLimit=body.get("perLearnerDailyTokenLimit", before.perLearnerDailyTokenLimit),
        dailyBudgetUsd=before.dailyBudgetUsd,
        featureModels={**before.featureModels, **replacements},
    )
    db.execute(
        """
        INSERT INTO model_configs (config_version, per_learner_daily_token_limit, daily_budget_usd)
        VALUES (%s, %s, %s)
        """,
        (after.configVersion, after.perLearnerDailyTokenLimit, after.dailyBudgetUsd),
    )
    if after.featureModels:
        with db.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO feature_models (config_version, feature, model_id) VALUES (%s, %s, %s)",
                [(after.configVersion, feature, model) for feature, model in after.featureModels.items()],
            )
    return before, after
