from __future__ import annotations

from support_agent.agent.memory.conversations import create_conversation


async def test_list_empty(conv_client, user_id, as_user) -> None:
    as_user(user_id)
    r = await conv_client.get("/conversations")
    assert r.status_code == 200
    assert r.json() == {"items": [], "next_cursor": None, "has_more": False}


async def test_list_returns_conversation(conv_client, user_id, as_user, conversation_id) -> None:
    as_user(user_id)
    r = await conv_client.get("/conversations")
    assert r.status_code == 200
    items = r.json()["items"]
    assert len(items) == 1
    assert items[0]["id"] == conversation_id
    assert items[0]["title"] is None
    assert items[0]["active_turn"] is None


async def test_list_includes_active_turn(
    conv_client, user_id, as_user, conversation_id, start
) -> None:
    await start()
    as_user(user_id)
    r = await conv_client.get("/conversations")
    items = r.json()["items"]
    assert items[0]["active_turn"]["status"] == "running"


async def test_list_returns_title(conv_client, user_id, as_user, conversation_id, start) -> None:
    await start("Where is my order?")
    as_user(user_id)
    r = await conv_client.get("/conversations")
    assert r.json()["items"][0]["title"] == "Where is my order?"


async def test_list_invalid_cursor_returns_400(conv_client, user_id, as_user) -> None:
    as_user(user_id)
    r = await conv_client.get("/conversations", params={"cursor": "garbage"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "INVALID_CURSOR"


async def test_pagination_roundtrip(conv_client, user_id, as_user, conversation_id) -> None:
    await create_conversation(user_id)
    await create_conversation(user_id)
    as_user(user_id)
    r1 = await conv_client.get("/conversations", params={"limit": 2})
    body1 = r1.json()
    assert body1["has_more"] is True and body1["next_cursor"]
    r2 = await conv_client.get(
        "/conversations", params={"limit": 2, "cursor": body1["next_cursor"]}
    )
    body2 = r2.json()
    assert len(body2["items"]) == 1
    assert body2["has_more"] is False


# ---- get -----------------------------------------------------------------


async def test_get_own(conv_client, user_id, as_user, conversation_id) -> None:
    as_user(user_id)
    r = await conv_client.get(f"/conversations/{conversation_id}")
    assert r.status_code == 200
    body = r.json()
    assert body["id"] == conversation_id
    assert body["title"] is None
    assert body["latest_turn"] is None


async def test_get_returns_title(conv_client, user_id, as_user, conversation_id, start) -> None:
    await start("Where is my order?")
    as_user(user_id)
    r = await conv_client.get(f"/conversations/{conversation_id}")
    assert r.json()["title"] == "Where is my order?"


async def test_get_foreign_returns_404(conv_client, conversation_id, make_user, as_user) -> None:
    other = await make_user("conv-other-1@example.com")
    as_user(other)
    r = await conv_client.get(f"/conversations/{conversation_id}")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "CONVERSATION_NOT_FOUND"


async def test_get_invalid_uuid_returns_422(conv_client, user_id, as_user) -> None:
    as_user(user_id)
    r = await conv_client.get("/conversations/not-a-uuid")
    assert r.status_code == 422


# ---- messages ------------------------------------------------------------


async def test_messages_empty(conv_client, user_id, as_user, conversation_id) -> None:
    as_user(user_id)
    r = await conv_client.get(f"/conversations/{conversation_id}/messages")
    assert r.status_code == 200
    assert r.json()["items"] == []


async def test_messages_ascending(
    conv_client, user_id, as_user, conversation_id, start, execute
) -> None:
    turn_id = await start("hi")
    for i in range(3):
        await execute(
            "INSERT INTO messages (conversation_id, turn_id, role, content) "
            "VALUES (%s::uuid, %s::uuid, 'assistant', %s)",
            conversation_id,
            turn_id,
            f"msg {i}",
        )
    as_user(user_id)
    r = await conv_client.get(f"/conversations/{conversation_id}/messages")
    items = r.json()["items"]
    assert [m["role"] for m in items] == ["user", "assistant", "assistant", "assistant"]
    assert [m["content"] for m in items[1:]] == ["msg 0", "msg 1", "msg 2"]


async def test_messages_foreign_returns_404(
    conv_client, conversation_id, make_user, as_user
) -> None:
    other = await make_user("conv-other-2@example.com")
    as_user(other)
    r = await conv_client.get(f"/conversations/{conversation_id}/messages")
    assert r.status_code == 404


# ---- delete --------------------------------------------------------------


async def test_delete_returns_204(conv_client, user_id, as_user, conversation_id) -> None:
    as_user(user_id)
    r = await conv_client.delete(f"/conversations/{conversation_id}")
    assert r.status_code == 204
    r2 = await conv_client.get(f"/conversations/{conversation_id}")
    assert r2.status_code == 404


async def test_delete_foreign_returns_404(conv_client, conversation_id, make_user, as_user) -> None:
    other = await make_user("conv-other-3@example.com")
    as_user(other)
    r = await conv_client.delete(f"/conversations/{conversation_id}")
    assert r.status_code == 404


async def test_delete_active_returns_409(
    conv_client, user_id, as_user, conversation_id, start
) -> None:
    await start()
    as_user(user_id)
    r = await conv_client.delete(f"/conversations/{conversation_id}")
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "CONVERSATION_BUSY"
