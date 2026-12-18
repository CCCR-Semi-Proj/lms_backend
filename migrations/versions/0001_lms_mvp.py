"""Create the LMS MVP schema as the initial Alembic revision."""

from textwrap import dedent

from alembic import op

revision = "0001_lms_mvp"
down_revision = None
branch_labels = None
depends_on = None

# Keep this baseline DDL stable. Add schema changes in later revisions.
BASELINE_STATEMENTS = (
    "CREATE EXTENSION IF NOT EXISTS vector",
    """
    CREATE TABLE users (
        user_id text NOT NULL,
        email text NOT NULL UNIQUE,
        name text NOT NULL,
        role text NOT NULL,
        active boolean NOT NULL DEFAULT true,
        last_login_at timestamptz,
        password_hash text NOT NULL,
        PRIMARY KEY (user_id),
        CHECK (role IN ('learner', 'instructor', 'admin'))
    )
    """,
    """
    CREATE TABLE courses (
        course_id text NOT NULL,
        title text NOT NULL,
        PRIMARY KEY (course_id)
    )
    """,
    """
    CREATE TABLE course_memberships (
        user_id text NOT NULL,
        course_id text NOT NULL,
        PRIMARY KEY (user_id, course_id),
        FOREIGN KEY (user_id) REFERENCES users (user_id),
        FOREIGN KEY (course_id) REFERENCES courses (course_id)
    )
    """,
    """
    CREATE TABLE units (
        unit_id text NOT NULL,
        course_id text NOT NULL,
        sort_order integer NOT NULL,
        title text NOT NULL,
        summary text,
        PRIMARY KEY (unit_id),
        FOREIGN KEY (course_id) REFERENCES courses (course_id)
    )
    """,
    """
    CREATE TABLE documents (
        doc_id text NOT NULL,
        unit_id text NOT NULL,
        file_name text NOT NULL,
        PRIMARY KEY (doc_id),
        UNIQUE (doc_id, unit_id),
        FOREIGN KEY (unit_id) REFERENCES units (unit_id)
    )
    """,
    """
    CREATE TABLE document_versions (
        doc_id text NOT NULL,
        version integer NOT NULL,
        title text NOT NULL,
        s3_key text NOT NULL,
        status text NOT NULL,
        attempts integer NOT NULL DEFAULT 0,
        error text,
        updated_at timestamptz NOT NULL,
        PRIMARY KEY (doc_id, version),
        FOREIGN KEY (doc_id) REFERENCES documents (doc_id),
        CHECK (version >= 1),
        CHECK (attempts >= 0),
        CHECK (status IN ('uploaded', 'processing', 'completed', 'failed'))
    )
    """,
    """
    CREATE TABLE document_chunks (
        doc_id text NOT NULL,
        doc_version integer NOT NULL,
        chunk_no integer NOT NULL,
        body text NOT NULL,
        embedding vector NOT NULL,
        unit_id text NOT NULL,
        source jsonb NOT NULL,
        PRIMARY KEY (doc_id, doc_version, chunk_no),
        FOREIGN KEY (doc_id, doc_version) REFERENCES document_versions (doc_id, version),
        FOREIGN KEY (doc_id, unit_id) REFERENCES documents (doc_id, unit_id),
        CHECK (chunk_no >= 0),
        CHECK (jsonb_typeof(source) = 'object')
    )
    """,
    """
    CREATE TABLE questions (
        question_id text NOT NULL,
        unit_id text NOT NULL,
        question_type text NOT NULL,
        prompt text NOT NULL,
        difficulty text,
        is_active boolean NOT NULL DEFAULT true,
        max_score numeric NOT NULL,
        explanation text,
        private_grading_material jsonb,
        choices jsonb,
        correct_choice integer,
        rubric jsonb,
        source_refs jsonb NOT NULL,
        PRIMARY KEY (question_id),
        FOREIGN KEY (unit_id) REFERENCES units (unit_id),
        CHECK (max_score > 0),
        CHECK (jsonb_typeof(source_refs) = 'array'),
        CHECK (CASE question_type
            WHEN 'mcq' THEN CASE WHEN jsonb_typeof(choices) = 'array' THEN
                jsonb_array_length(choices) >= 2
                AND correct_choice IS NOT NULL
                AND correct_choice >= 0 AND correct_choice < jsonb_array_length(choices)
                AND explanation IS NOT NULL AND rubric IS NULL AND max_score = 1
                ELSE false END
            WHEN 'essay' THEN CASE WHEN jsonb_typeof(rubric) = 'array' THEN
                jsonb_array_length(rubric) >= 1 AND choices IS NULL AND correct_choice IS NULL
                ELSE false END
            ELSE false
        END)
    )
    """,
    """
    CREATE TABLE unit_quiz_sessions (
        session_id text NOT NULL,
        user_id text NOT NULL,
        unit_id text NOT NULL,
        round_no integer NOT NULL,
        started_at timestamptz NOT NULL,
        submitted_at timestamptz,
        PRIMARY KEY (session_id),
        UNIQUE (user_id, unit_id, round_no),
        UNIQUE (session_id, user_id),
        FOREIGN KEY (user_id) REFERENCES users (user_id),
        FOREIGN KEY (unit_id) REFERENCES units (unit_id),
        CHECK (round_no >= 1),
        CHECK (submitted_at >= started_at)
    )
    """,
    """
    CREATE TABLE unit_quiz_session_items (
        session_id text NOT NULL,
        position integer NOT NULL,
        question_id text NOT NULL,
        PRIMARY KEY (session_id, position),
        UNIQUE (session_id, question_id),
        FOREIGN KEY (session_id) REFERENCES unit_quiz_sessions (session_id),
        FOREIGN KEY (question_id) REFERENCES questions (question_id),
        CHECK (position >= 1)
    )
    """,
    """
    CREATE TABLE quiz_attempts (
        attempt_id text NOT NULL,
        session_id text NOT NULL,
        question_id text NOT NULL,
        user_id text NOT NULL,
        answer text,
        total_score numeric NOT NULL,
        max_score numeric NOT NULL,
        final_score numeric NOT NULL,
        status text NOT NULL,
        submitted_at timestamptz NOT NULL,
        chosen_choice integer,
        graded_items jsonb,
        PRIMARY KEY (attempt_id),
        UNIQUE (session_id, question_id),
        FOREIGN KEY (session_id, question_id) REFERENCES unit_quiz_session_items (session_id, question_id),
        FOREIGN KEY (session_id, user_id) REFERENCES unit_quiz_sessions (session_id, user_id),
        CHECK (num_nonnulls(answer, chosen_choice) = 1),
        CHECK (chosen_choice >= 0),
        CHECK (answer IS NULL OR btrim(answer) <> ''),
        CHECK ((answer IS NOT NULL) = (graded_items IS NOT NULL)),
        CHECK (jsonb_typeof(graded_items) = 'array'),
        CHECK (max_score > 0),
        CHECK (total_score BETWEEN 0 AND max_score),
        CHECK (final_score BETWEEN 0 AND max_score),
        CHECK (status IN ('graded', 'appealed', 'corrected', 'maintained')),
        CHECK (chosen_choice IS NULL OR (status = 'graded' AND max_score = 1 AND total_score IN (0, 1) AND final_score = total_score))
    )
    """,
    """
    CREATE TABLE appeals (
        appeal_id text NOT NULL,
        attempt_id text NOT NULL UNIQUE,
        thread_id text NOT NULL UNIQUE,
        reason text NOT NULL,
        status text NOT NULL,
        ai_suggested_score numeric,
        decided_by text,
        decision_reason text,
        created_at timestamptz NOT NULL,
        decided_at timestamptz,
        ai_review_items jsonb,
        decision_score numeric,
        PRIMARY KEY (appeal_id),
        FOREIGN KEY (attempt_id) REFERENCES quiz_attempts (attempt_id),
        FOREIGN KEY (decided_by) REFERENCES users (user_id),
        CHECK (status IN ('ai_reviewing', 'pending_instructor', 'corrected', 'maintained')),
        CHECK (ai_suggested_score >= 0),
        CHECK (decision_score >= 0),
        CHECK (jsonb_typeof(ai_review_items) = 'array')
    )
    """,
    """
    CREATE TABLE tutor_threads (
        thread_id text NOT NULL,
        user_id text NOT NULL,
        course_id text NOT NULL,
        created_at timestamptz NOT NULL,
        PRIMARY KEY (thread_id),
        FOREIGN KEY (user_id) REFERENCES users (user_id),
        FOREIGN KEY (course_id) REFERENCES courses (course_id)
    )
    """,
    """
    CREATE TABLE harness_rules (
        rule_id text NOT NULL,
        PRIMARY KEY (rule_id)
    )
    """,
    """
    CREATE TABLE harness_rule_versions (
        rule_id text NOT NULL,
        version integer NOT NULL,
        stage text NOT NULL,
        name text NOT NULL,
        description text NOT NULL,
        enabled boolean NOT NULL,
        threshold_value numeric,
        updated_at timestamptz NOT NULL,
        updated_by text,
        threshold_label text,
        PRIMARY KEY (rule_id, version),
        FOREIGN KEY (rule_id) REFERENCES harness_rules (rule_id),
        FOREIGN KEY (updated_by) REFERENCES users (user_id),
        CHECK (version >= 1),
        CHECK (stage IN ('pre', 'post', 'limit'))
    )
    """,
    """
    CREATE TABLE exam_sessions (
        exam_session_id text NOT NULL,
        user_id text NOT NULL,
        course_id text NOT NULL,
        title text NOT NULL,
        rules text NOT NULL,
        status text NOT NULL,
        started_at timestamptz NOT NULL,
        ends_at timestamptz NOT NULL,
        submitted_at timestamptz,
        PRIMARY KEY (exam_session_id),
        FOREIGN KEY (user_id) REFERENCES users (user_id),
        FOREIGN KEY (course_id) REFERENCES courses (course_id),
        CHECK (status IN ('in_progress', 'submitted', 'expired')),
        CHECK (ends_at > started_at),
        CHECK (submitted_at >= started_at)
    )
    """,
    """
    CREATE TABLE exam_session_questions (
        exam_session_id text NOT NULL,
        exam_question_id text NOT NULL,
        question_id text NOT NULL,
        sort_order integer NOT NULL,
        PRIMARY KEY (exam_session_id, exam_question_id),
        UNIQUE (exam_session_id, question_id),
        UNIQUE (exam_session_id, sort_order),
        FOREIGN KEY (exam_session_id) REFERENCES exam_sessions (exam_session_id),
        FOREIGN KEY (question_id) REFERENCES questions (question_id),
        CHECK (sort_order >= 0)
    )
    """,
    """
    CREATE TABLE exam_answers (
        exam_session_id text NOT NULL,
        exam_question_id text NOT NULL,
        chosen_choice integer NOT NULL,
        PRIMARY KEY (exam_session_id, exam_question_id),
        FOREIGN KEY (exam_session_id, exam_question_id) REFERENCES exam_session_questions (exam_session_id, exam_question_id),
        CHECK (chosen_choice >= 0)
    )
    """,
    """
    CREATE TABLE vision_sessions (
        exam_session_id text NOT NULL,
        opened_at timestamptz NOT NULL,
        closed_at timestamptz,
        board_state text,
        ui_heartbeat_at timestamptz,
        inference_heartbeat_at timestamptz,
        last_inference_at timestamptz,
        state_since timestamptz,
        client_state text,
        model_version text,
        fps numeric,
        confidence numeric,
        last_sent_at timestamptz,
        PRIMARY KEY (exam_session_id),
        FOREIGN KEY (exam_session_id) REFERENCES exam_sessions (exam_session_id),
        CHECK (client_state IN ('present', 'absent', 'camera_error')),
        CHECK (board_state IN ('active', 'away', 'camera_error', 'inference_error', 'disconnected')),
        CHECK (confidence BETWEEN 0 AND 1),
        CHECK (fps >= 0),
        CHECK (closed_at >= opened_at)
    )
    """,
    """
    CREATE TABLE vision_board_events (
        event_id text NOT NULL,
        exam_session_id text NOT NULL,
        from_state text,
        to_state text NOT NULL,
        created_at timestamptz NOT NULL,
        PRIMARY KEY (event_id),
        FOREIGN KEY (exam_session_id) REFERENCES vision_sessions (exam_session_id)
    )
    """,
    """
    CREATE TABLE audit_logs (
        audit_id text NOT NULL,
        actor_user_id text,
        actor_name text NOT NULL,
        actor_role text NOT NULL,
        action text NOT NULL,
        target_type text,
        target_id text,
        before_data jsonb,
        after_data jsonb,
        request_id text NOT NULL,
        approval_id text,
        approval_type text,
        created_at timestamptz NOT NULL,
        trace_id text,
        thread_id text,
        exam_session_id text,
        resume jsonb,
        PRIMARY KEY (audit_id),
        FOREIGN KEY (actor_user_id) REFERENCES users (user_id),
        CHECK (actor_role IN ('learner', 'instructor', 'admin', 'system', 'agent')),
        CHECK (approval_type IN ('appeal', 'block_report'))
    )
    """,
    """
    CREATE TABLE llm_models (
        model_id text NOT NULL,
        provider text NOT NULL,
        input_per_1k_usd numeric NOT NULL,
        output_per_1k_usd numeric NOT NULL,
        PRIMARY KEY (model_id),
        CHECK (input_per_1k_usd >= 0),
        CHECK (output_per_1k_usd >= 0)
    )
    """,
    """
    CREATE TABLE model_configs (
        config_version integer NOT NULL,
        per_learner_daily_token_limit integer NOT NULL,
        daily_budget_usd numeric NOT NULL,
        PRIMARY KEY (config_version),
        CHECK (config_version >= 1),
        CHECK (per_learner_daily_token_limit >= 0),
        CHECK (daily_budget_usd >= 0)
    )
    """,
    """
    CREATE TABLE feature_models (
        config_version integer NOT NULL,
        feature text NOT NULL,
        model_id text NOT NULL,
        PRIMARY KEY (config_version, feature),
        FOREIGN KEY (config_version) REFERENCES model_configs (config_version),
        FOREIGN KEY (model_id) REFERENCES llm_models (model_id),
        CHECK (feature IN ('tutor', 'grader', 'fp_judge', 'quiz_gen'))
    )
    """,
    """
    CREATE TABLE llm_usage (
        usage_id text NOT NULL,
        user_id text,
        model_id text NOT NULL,
        feature text NOT NULL,
        config_version integer NOT NULL,
        request_id text NOT NULL,
        trace_id text NOT NULL,
        input_tokens integer,
        output_tokens integer,
        latency_ms integer NOT NULL,
        cost_usd numeric,
        created_at timestamptz NOT NULL,
        PRIMARY KEY (usage_id),
        FOREIGN KEY (user_id) REFERENCES users (user_id),
        FOREIGN KEY (model_id) REFERENCES llm_models (model_id),
        FOREIGN KEY (config_version, feature) REFERENCES feature_models (config_version, feature),
        CHECK (input_tokens >= 0),
        CHECK (output_tokens >= 0),
        CHECK (latency_ms >= 0),
        CHECK (cost_usd >= 0)
    )
    """,
    """
    CREATE TABLE idempotency_records (
        actor_user_id text NOT NULL,
        operation text NOT NULL,
        idempotency_key text NOT NULL,
        request_hash text NOT NULL,
        status text NOT NULL,
        response_status integer,
        response_body jsonb,
        created_at timestamptz NOT NULL,
        completed_at timestamptz,
        PRIMARY KEY (actor_user_id, operation, idempotency_key),
        FOREIGN KEY (actor_user_id) REFERENCES users (user_id),
        CHECK (response_status BETWEEN 100 AND 599)
    )
    """,
    """
    CREATE TABLE workflow_jobs (
        job_type text NOT NULL,
        subject_id text NOT NULL,
        thread_id text NOT NULL,
        status text NOT NULL,
        attempts integer NOT NULL DEFAULT 0,
        next_retry_at timestamptz,
        last_error text,
        created_at timestamptz NOT NULL,
        updated_at timestamptz NOT NULL,
        payload jsonb NOT NULL,
        request_id text NOT NULL,
        lease_until timestamptz,
        PRIMARY KEY (job_type, subject_id),
        CHECK (attempts >= 0)
    )
    """,
    """
    CREATE TABLE sections (
        section_id text NOT NULL,
        unit_id text NOT NULL,
        doc_id text NOT NULL,
        doc_version integer NOT NULL,
        kind text NOT NULL,
        sort_order integer NOT NULL,
        title text NOT NULL,
        body text NOT NULL,
        PRIMARY KEY (section_id),
        FOREIGN KEY (unit_id) REFERENCES units (unit_id),
        FOREIGN KEY (doc_id, doc_version) REFERENCES document_versions (doc_id, version),
        FOREIGN KEY (doc_id, unit_id) REFERENCES documents (doc_id, unit_id),
        CHECK (kind IN ('lesson', 'lab', 'reference'))
    )
    """,
    """
    CREATE TABLE section_completions (
        user_id text NOT NULL,
        section_id text NOT NULL,
        completed_at timestamptz NOT NULL,
        PRIMARY KEY (user_id, section_id),
        FOREIGN KEY (user_id) REFERENCES users (user_id),
        FOREIGN KEY (section_id) REFERENCES sections (section_id)
    )
    """,
    """
    CREATE TABLE tutor_turns (
        turn_id text NOT NULL,
        thread_id text NOT NULL,
        unit_id text,
        exam_session_id text,
        exam_question_id text,
        mode text NOT NULL,
        safe_message text NOT NULL,
        answer text,
        status text NOT NULL,
        request_id text NOT NULL,
        trace_id text NOT NULL,
        created_at timestamptz NOT NULL,
        citations jsonb NOT NULL DEFAULT '[]'::jsonb,
        PRIMARY KEY (turn_id),
        FOREIGN KEY (thread_id) REFERENCES tutor_threads (thread_id),
        FOREIGN KEY (unit_id) REFERENCES units (unit_id),
        FOREIGN KEY (exam_session_id) REFERENCES exam_sessions (exam_session_id),
        FOREIGN KEY (exam_session_id, exam_question_id) REFERENCES exam_session_questions (exam_session_id, exam_question_id),
        CHECK ((mode = 'study' AND exam_session_id IS NULL AND exam_question_id IS NULL) OR (mode = 'exam' AND exam_session_id IS NOT NULL)),
        CHECK (status IN ('answered', 'not_found', 'blocked')),
        CHECK (jsonb_typeof(citations) = 'array')
    )
    """,
    """
    CREATE TABLE harness_events (
        event_id text NOT NULL,
        feature text NOT NULL,
        user_id text,
        thread_id text,
        turn_id text,
        rule_id text NOT NULL,
        rule_version integer NOT NULL,
        outcome text NOT NULL,
        reason text,
        created_at timestamptz NOT NULL,
        request_id text NOT NULL,
        trace_id text NOT NULL,
        PRIMARY KEY (event_id),
        FOREIGN KEY (user_id) REFERENCES users (user_id),
        FOREIGN KEY (turn_id) REFERENCES tutor_turns (turn_id),
        FOREIGN KEY (rule_id, rule_version) REFERENCES harness_rule_versions (rule_id, version),
        CHECK (feature IN ('tutor', 'quiz_gen', 'grader', 'appeal_review', 'fp_judge')),
        CHECK (turn_id IS NULL OR feature = 'tutor')
    )
    """,
    """
    CREATE TABLE block_reports (
        report_id text NOT NULL,
        event_id text NOT NULL UNIQUE,
        thread_id text NOT NULL UNIQUE,
        reporter_reason text NOT NULL,
        context_snapshot jsonb NOT NULL,
        ai_classification jsonb,
        status text NOT NULL,
        decided_by text,
        decision_reason text,
        regenerated_turn_id text UNIQUE,
        created_at timestamptz NOT NULL,
        decided_at timestamptz,
        exception_consumed_at timestamptz,
        released_at timestamptz,
        PRIMARY KEY (report_id),
        FOREIGN KEY (event_id) REFERENCES harness_events (event_id),
        FOREIGN KEY (decided_by) REFERENCES users (user_id),
        FOREIGN KEY (regenerated_turn_id) REFERENCES tutor_turns (turn_id),
        CHECK (status IN ('ai_reviewing', 'pending_instructor', 'false_positive', 'upheld'))
    )
    """,
    """
    CREATE TABLE security_incidents (
        incident_id text NOT NULL,
        event_id text,
        user_id text,
        request_id text NOT NULL,
        type text NOT NULL,
        severity text NOT NULL,
        status text NOT NULL,
        summary text NOT NULL,
        created_at timestamptz NOT NULL,
        PRIMARY KEY (incident_id),
        FOREIGN KEY (event_id) REFERENCES harness_events (event_id),
        FOREIGN KEY (user_id) REFERENCES users (user_id),
        CHECK (type IN ('prompt_injection', 'pii_leak', 'system_anomaly')),
        CHECK (status IN ('open', 'investigating', 'resolved'))
    )
    """,
    """
    CREATE UNIQUE INDEX exam_sessions_one_in_progress_per_user
        ON exam_sessions (user_id)
        WHERE status = 'in_progress'
    """,
    """
    CREATE INDEX units_lookup_idx
        ON units (course_id, sort_order)
    """,
    """
    CREATE INDEX sections_lookup_idx
        ON sections (unit_id, sort_order)
    """,
    """
    CREATE INDEX documents_lookup_idx
        ON documents (unit_id)
    """,
    """
    CREATE INDEX document_chunks_lookup_idx
        ON document_chunks (unit_id)
    """,
    """
    CREATE INDEX questions_lookup_idx
        ON questions (unit_id, question_type)
        WHERE is_active
    """,
    """
    CREATE INDEX quiz_attempts_lookup_idx
        ON quiz_attempts (user_id, submitted_at DESC)
    """,
    """
    CREATE INDEX appeals_lookup_idx
        ON appeals (status, created_at)
    """,
    """
    CREATE INDEX tutor_turns_lookup_idx
        ON tutor_turns (thread_id, created_at)
    """,
    """
    CREATE INDEX harness_events_lookup_idx
        ON harness_events (request_id)
    """,
    """
    CREATE INDEX block_reports_lookup_idx
        ON block_reports (status, created_at)
    """,
    """
    CREATE INDEX vision_board_events_lookup_idx
        ON vision_board_events (exam_session_id, created_at)
    """,
    """
    CREATE INDEX audit_logs_lookup_idx
        ON audit_logs (request_id)
    """,
    """
    CREATE INDEX llm_usage_lookup_idx
        ON llm_usage (user_id, created_at)
    """,
    """
    CREATE INDEX workflow_jobs_lookup_idx
        ON workflow_jobs (status, next_retry_at)
    """,
)


def upgrade() -> None:
    for statement in BASELINE_STATEMENTS:
        op.execute(dedent(statement).strip())


def downgrade() -> None:
    # Drop LMS tables in reverse dependency order and retain shared pgvector.
    table_names = (
        "security_incidents",
        "block_reports",
        "harness_events",
        "tutor_turns",
        "section_completions",
        "sections",
        "workflow_jobs",
        "idempotency_records",
        "llm_usage",
        "feature_models",
        "model_configs",
        "llm_models",
        "audit_logs",
        "vision_board_events",
        "vision_sessions",
        "exam_answers",
        "exam_session_questions",
        "exam_sessions",
        "harness_rule_versions",
        "harness_rules",
        "tutor_threads",
        "appeals",
        "quiz_attempts",
        "unit_quiz_session_items",
        "unit_quiz_sessions",
        "questions",
        "document_chunks",
        "document_versions",
        "documents",
        "units",
        "course_memberships",
        "courses",
        "users",
    )
    for table_name in table_names:
        op.execute(f"DROP TABLE {table_name}")
