"""initial schema (consolidated v1 — pre-release)

Creates the full set of tables defined in
docs/router/storage.md §1.1: users, sessions, agents, tasks,
task_events, files, acl_rules, audit_log, invitations,
auth_refresh_tokens, llm_presets.

This is a CONSOLIDATED v1 baseline. The codebase is pre-release;
no production deployment carries an intermediate schema. The
historical 0002–0006 migrations (llm_presets table, api_key /
fallback_preset / max_retries / base_url columns, expanded
provider whitelist, invitations.created_at +
invitations.idempotency_key) have been folded into this single
file so a fresh deployment runs ONE migration and lands on the
final schema. Post-release schema changes will get fresh sequence
numbers (0002+).

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-05-03
"""

from __future__ import annotations

from alembic import op

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")

    # ------------------------------------------------------------------
    # users
    # ------------------------------------------------------------------
    op.execute("""
        CREATE TABLE users (
            user_id            text PRIMARY KEY,
            level              text NOT NULL CHECK (level ~ '^(admin|service|tier[0-9]+)$'),
            auth_kind          text NOT NULL CHECK (auth_kind IN ('password','oidc','api_key')),
            auth_secret_hash   text,
            email              text UNIQUE,
            created_at         timestamptz NOT NULL DEFAULT now(),
            suspended_at       timestamptz
        )
    """)
    op.execute("CREATE INDEX users_level_idx ON users(level)")

    # ------------------------------------------------------------------
    # sessions
    # ------------------------------------------------------------------
    op.execute("""
        CREATE TABLE sessions (
            session_id   text PRIMARY KEY,
            user_id      text NOT NULL REFERENCES users(user_id),
            opened_at    timestamptz NOT NULL DEFAULT now(),
            closed_at    timestamptz,
            metadata     jsonb NOT NULL DEFAULT '{}'::jsonb
        )
    """)
    op.execute("CREATE INDEX sessions_user_idx ON sessions(user_id, opened_at DESC)")

    # ------------------------------------------------------------------
    # agents
    # ------------------------------------------------------------------
    op.execute("""
        CREATE TABLE agents (
            agent_id              text PRIMARY KEY
                                  CHECK (agent_id ~ '^[A-Za-z_][A-Za-z0-9_-]{0,63}$'),
            kind                  text NOT NULL CHECK (kind IN ('external','embedded')),
            status                text NOT NULL CHECK (status IN ('active','suspended','pending','removed')),
            capabilities          jsonb NOT NULL DEFAULT '[]'::jsonb,
            groups                jsonb NOT NULL DEFAULT '[]'::jsonb,
            agent_info            jsonb NOT NULL DEFAULT '{}'::jsonb,
            auth_token_hash       text,
            public_key            text,
            registered_at         timestamptz NOT NULL DEFAULT now(),
            last_seen_at          timestamptz
        )
    """)
    op.execute("CREATE INDEX agents_status_idx ON agents(status)")
    op.execute("CREATE INDEX agents_capabilities_idx ON agents USING gin (capabilities)")
    op.execute("CREATE INDEX agents_groups_idx ON agents USING gin (groups)")

    # ------------------------------------------------------------------
    # tasks
    # ------------------------------------------------------------------
    op.execute("""
        CREATE TABLE tasks (
            task_id          text PRIMARY KEY,
            parent_task_id   text REFERENCES tasks(task_id),
            root_task_id     text NOT NULL,
            user_id          text NOT NULL REFERENCES users(user_id),
            session_id       text NOT NULL REFERENCES sessions(session_id),
            agent_id         text NOT NULL REFERENCES agents(agent_id),
            state            text NOT NULL CHECK (state IN (
                'QUEUED','RUNNING','WAITING_CHILDREN',
                'SUCCEEDED','FAILED','CANCELLED','TIMED_OUT'
            )),
            status_code      int,
            idempotency_key  text,
            priority         text NOT NULL DEFAULT 'normal',
            deadline         timestamptz,
            created_at       timestamptz NOT NULL DEFAULT now(),
            updated_at       timestamptz NOT NULL DEFAULT now(),
            input            jsonb NOT NULL DEFAULT '{}'::jsonb,
            output           jsonb,
            error            jsonb,
            CONSTRAINT tasks_idempotency_unique UNIQUE (user_id, idempotency_key),
            CONSTRAINT tasks_deadline_after_create CHECK (deadline IS NULL OR deadline > created_at)
        )
    """)
    op.execute("CREATE INDEX tasks_user_state_idx ON tasks(user_id, state)")
    op.execute("CREATE INDEX tasks_session_idx ON tasks(session_id, created_at DESC)")
    op.execute("CREATE INDEX tasks_parent_idx ON tasks(parent_task_id)")
    op.execute("""
        CREATE INDEX tasks_active_idx ON tasks(state)
        WHERE state IN ('QUEUED','RUNNING','WAITING_CHILDREN')
    """)

    # ------------------------------------------------------------------
    # task_events
    # ------------------------------------------------------------------
    op.execute("""
        CREATE TABLE task_events (
            event_id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            task_id          text NOT NULL REFERENCES tasks(task_id),
            ts               timestamptz NOT NULL DEFAULT now(),
            kind             text NOT NULL,
            actor_agent_id   text,
            from_state       text,
            to_state         text,
            payload          jsonb NOT NULL DEFAULT '{}'::jsonb
        )
    """)
    op.execute("CREATE INDEX task_events_task_ts_idx ON task_events(task_id, ts)")

    # ------------------------------------------------------------------
    # files
    # ------------------------------------------------------------------
    op.execute("""
        CREATE TABLE files (
            file_id            text PRIMARY KEY,
            sha256             text NOT NULL,
            user_id            text NOT NULL REFERENCES users(user_id),
            session_id         text REFERENCES sessions(session_id),
            task_id            text REFERENCES tasks(task_id),
            byte_size          bigint NOT NULL,
            mime_type          text,
            storage_url        text NOT NULL,
            original_filename  text,
            created_at         timestamptz NOT NULL DEFAULT now(),
            expires_at         timestamptz
        )
    """)
    op.execute("CREATE UNIQUE INDEX files_user_sha_idx ON files(user_id, sha256)")
    op.execute("CREATE INDEX files_expires_idx ON files(expires_at) WHERE expires_at IS NOT NULL")

    # ------------------------------------------------------------------
    # acl_rules
    # ------------------------------------------------------------------
    op.execute("""
        CREATE TABLE acl_rules (
            rule_id         text PRIMARY KEY,
            ord             int  NOT NULL UNIQUE,
            name            text,
            description     text,
            effect          text NOT NULL CHECK (effect IN ('allow','deny')),
            user_level      text NOT NULL
                            CHECK (user_level ~ '^(\\*|admin|service|tier[0-9]+)$'),
            caller_pattern  text NOT NULL
                            CHECK (caller_pattern ~ '^(@[A-Za-z_][A-Za-z0-9_-]{0,63}|(\\*|[a-z][a-z0-9_:.-]{0,63})/(\\*|[a-z][a-z0-9_]*(\\.[a-z0-9_]+)+))$'),
            callee_pattern  text NOT NULL
                            CHECK (callee_pattern ~ '^(@[A-Za-z_][A-Za-z0-9_-]{0,63}|(\\*|[a-z][a-z0-9_:.-]{0,63})/(\\*|[a-z][a-z0-9_]*(\\.[a-z0-9_]+)+))$'),
            created_at      timestamptz NOT NULL DEFAULT now(),
            created_by      text REFERENCES users(user_id)
        )
    """)
    op.execute("CREATE INDEX acl_rules_ord_idx ON acl_rules(ord)")

    # Bootstrap rules — see docs/acl.md §13. Three rows in evaluation
    # order:
    #   ord 0  allow * admin/* -> admin/*    (admin agents may call admin agents)
    #   ord 1  deny  * */*     -> admin/*    (only admin agents may call admin agents)
    #   ord 2  allow * */*     -> */*        (default permissive — replace with real policy)
    # The first two protect the synthetic `admin_console` caller used by
    # POST /v1/admin/tasks/test and any future admin-only embedded
    # agents. Admin should remove or tighten the permissive rule at
    # ord 2 before going to production.
    op.execute("""
        INSERT INTO acl_rules
            (rule_id, ord, name, description,
             effect, user_level, caller_pattern, callee_pattern)
        VALUES
            ('rule_bootstrap_admin_loop', 0, 'admin-loop',
             'Admin-group agents may call other admin-group agents.',
             'allow', '*', 'admin/*', 'admin/*'),
            ('rule_bootstrap_admin_protect', 1, 'admin-protect',
             'Non-admin callers may not reach admin-group agents.',
             'deny',  '*', '*/*',     'admin/*'),
            ('rule_bootstrap_default', 2, 'bootstrap',
             'Default install rule — admin should replace with real policy.',
             'allow', '*', '*/*',     '*/*')
    """)

    # ------------------------------------------------------------------
    # audit_log (hash-chained, append-only)
    # ------------------------------------------------------------------
    op.execute("""
        CREATE TABLE audit_log (
            event_id     uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            ts           timestamptz NOT NULL DEFAULT now(),
            actor_kind   text NOT NULL,
            actor_id     text,
            event        text NOT NULL,
            target_kind  text,
            target_id    text,
            payload      jsonb NOT NULL DEFAULT '{}'::jsonb,
            prev_hash    text,
            self_hash    text NOT NULL
        )
    """)
    op.execute("CREATE INDEX audit_log_ts_idx ON audit_log(ts DESC)")
    op.execute("CREATE INDEX audit_log_event_idx ON audit_log(event, ts DESC)")

    # ------------------------------------------------------------------
    # invitations
    # ------------------------------------------------------------------
    # `created_at` and `idempotency_key` were added in the historical
    # 0006 migration (now folded in here). `created_at` backs
    # `list_invitations`'s `ORDER BY created_at DESC, token_hash DESC`
    # pagination (review item Adm-M3/M4). `idempotency_key` supports
    # the `Idempotency-Key` request header on POST /invitations
    # (Adm-M2): per-admin scope so two admins can use the same
    # client-side key without colliding. Partial unique index
    # (NULL keys don't conflict).
    #
    # `used_by` is plain text — NOT a FK to users(user_id) — because
    # invitations are consumed by AGENTS during `/v1/onboard`, and
    # agents live in `agents(agent_id)`, not `users(user_id)`. A FK
    # to users would (and historically did) reject every legitimate
    # agent onboard with `ForeignKeyViolationError on
    # invitations_used_by_fkey` (upstream-bug #11, surfaced by the
    # examples test drive). The column is audit-only — operators
    # see "which identifier consumed this invitation" without the
    # row needing to be referentially valid as a user.
    op.execute("""
        CREATE TABLE invitations (
            token_hash       text PRIMARY KEY,
            level            text NOT NULL CHECK (level ~ '^(admin|service|tier[0-9]+)$'),
            expires_at       timestamptz NOT NULL,
            used_at          timestamptz,
            used_by          text,
            created_by       text NOT NULL REFERENCES users(user_id),
            created_at       timestamptz NOT NULL DEFAULT now(),
            idempotency_key  text
        )
    """)
    op.execute("""
        CREATE UNIQUE INDEX invitations_created_by_idempotency_key_uniq
            ON invitations (created_by, idempotency_key)
            WHERE idempotency_key IS NOT NULL
    """)

    # ------------------------------------------------------------------
    # auth_refresh_tokens
    # ------------------------------------------------------------------
    op.execute("""
        CREATE TABLE auth_refresh_tokens (
            token_hash    text PRIMARY KEY,
            user_id       text NOT NULL REFERENCES users(user_id),
            issued_at     timestamptz NOT NULL DEFAULT now(),
            expires_at    timestamptz NOT NULL,
            used_at       timestamptz,
            replaced_by   text
        )
    """)
    op.execute("CREATE INDEX auth_refresh_user_idx ON auth_refresh_tokens(user_id)")

    # ------------------------------------------------------------------
    # llm_presets
    # ------------------------------------------------------------------
    # Bundled (provider, model, sampling defaults, tier gate)
    # configurations agents reference by name instead of repeating
    # provider config on every call. Folded in from the historical
    # 0002–0005 migrations:
    #   0002: base table.
    #   0003: api_key (inline override of api_key_ref),
    #         fallback_preset (chain head — cycles rejected at load),
    #         max_retries (per-preset retries before walking chain).
    #   0004: base_url + openai-compatible / -embeddings providers
    #         for vLLM / LM Studio / etc.
    #   0005: relaxed base_url CHECK so hosted providers (gemini /
    #         anthropic / openai) can also carry a custom URL
    #         (Azure OpenAI, AWS Bedrock proxy, Vertex AI regional
    #         endpoints, LiteLLM / Portkey gateways).
    op.execute("""
        CREATE TABLE llm_presets (
            name                       text PRIMARY KEY
                CHECK (name ~ '^[a-z][a-z0-9_-]{0,63}$'),
            description                text,
            provider                   text NOT NULL
                CHECK (provider IN (
                    'gemini', 'anthropic', 'openai', 'openai-embeddings',
                    'openai-compatible', 'openai-compatible-embeddings'
                )),
            concrete_model             text NOT NULL,
            api_key_ref                text NOT NULL,
            api_key                    text,
            base_url                   text,
            -- min_user_level mirrors the ACL `user_level` grammar:
            -- '*' (any), 'admin', 'service', or 'tierN'. Caller must
            -- satisfy this gate (see acl._user_level_satisfies).
            min_user_level             text NOT NULL DEFAULT '*'
                CHECK (min_user_level ~ '^(\\*|admin|service|tier[0-9]+)$'),
            default_temperature        double precision
                CHECK (default_temperature IS NULL
                       OR (default_temperature >= 0
                           AND default_temperature <= 2)),
            default_max_tokens         integer
                CHECK (default_max_tokens IS NULL OR default_max_tokens > 0),
            default_provider_options   jsonb,
            fallback_preset            text
                REFERENCES llm_presets(name) ON DELETE SET NULL,
            max_retries                integer NOT NULL DEFAULT 0
                CHECK (max_retries >= 0 AND max_retries <= 10),
            created_at                 timestamptz NOT NULL DEFAULT now(),
            updated_at                 timestamptz NOT NULL DEFAULT now(),
            -- created_by may be NULL for default-seeded rows.
            created_by                 text REFERENCES users(user_id),
            CONSTRAINT llm_presets_base_url_check CHECK (
                provider NOT IN ('openai-compatible',
                                 'openai-compatible-embeddings')
                OR (base_url IS NOT NULL AND base_url <> '')
            )
        )
    """)
    op.execute("CREATE INDEX llm_presets_provider_idx ON llm_presets(provider)")
    op.execute("CREATE INDEX llm_presets_min_user_level_idx ON llm_presets(min_user_level)")
    op.execute(
        "CREATE INDEX llm_presets_fallback_preset_idx "
        "ON llm_presets(fallback_preset)"
    )


def downgrade() -> None:
    for table in (
        "llm_presets",
        "auth_refresh_tokens",
        "invitations",
        "audit_log",
        "acl_rules",
        "files",
        "task_events",
        "tasks",
        "agents",
        "sessions",
        "users",
    ):
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
