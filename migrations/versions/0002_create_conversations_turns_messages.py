"""create conversations, agent_turns and messages

Revision ID: 0002
Revises: 0001
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE conversations (
            id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            user_id        UUID NOT NULL REFERENCES users (id),
            created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
            last_active_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    op.execute("CREATE INDEX ix_conversations_user_id ON conversations (user_id)")

    op.execute(
        """
        CREATE TABLE agent_turns (
            seq               BIGINT GENERATED ALWAYS AS IDENTITY UNIQUE,
            id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            conversation_id   UUID NOT NULL REFERENCES conversations (id),
            status            TEXT NOT NULL DEFAULT 'running'
                CHECK (status IN
                    ('running', 'completed', 'halted', 'failed', 'awaiting_approval')),
            halt_reason       TEXT,
            model             TEXT NOT NULL,
            prompt_version    TEXT NOT NULL,
            started_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
            ended_at          TIMESTAMPTZ,
            steps             INTEGER NOT NULL DEFAULT 0,
            tool_calls        INTEGER NOT NULL DEFAULT 0,
            prompt_tokens     INTEGER NOT NULL DEFAULT 0,
            completion_tokens INTEGER NOT NULL DEFAULT 0,
            total_cost        NUMERIC(14, 8) NOT NULL DEFAULT 0
        )
        """
    )
    op.execute(
        "CREATE INDEX ix_agent_turns_conversation_seq ON agent_turns (conversation_id, seq DESC)"
    )
    # At most one active turn per conversation: the database enforces "no concurrent turns".
    op.execute(
        """
        CREATE UNIQUE INDEX uq_agent_turns_one_active
        ON agent_turns (conversation_id)
        WHERE status IN ('running', 'awaiting_approval')
        """
    )

    op.execute(
        """
        CREATE TABLE messages (
            id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            conversation_id UUID NOT NULL REFERENCES conversations (id),
            turn_id         UUID NOT NULL REFERENCES agent_turns (id),
            role            TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
            content         TEXT,
            tool_calls      JSONB,
            tool_call_id    TEXT,
            tool_name       TEXT,
            created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    op.execute("CREATE INDEX ix_messages_conversation_id ON messages (conversation_id, id)")
    op.execute("CREATE INDEX ix_messages_turn_id ON messages (turn_id, id)")


def downgrade() -> None:
    op.execute("DROP TABLE messages")
    op.execute("DROP TABLE agent_turns")
    op.execute("DROP TABLE conversations")
