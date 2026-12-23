"""Tests for persistent Assistant chat history storage and REST API."""
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.app import app
from backend.db.chat_store import ChatStore


def test_chat_store_crud_and_cascade():
    with tempfile.TemporaryDirectory() as tmp:
        store = ChatStore(db_path=Path(tmp) / "chats.db")

        assert store.list_sessions() == []

        res = store.append_messages(
            "new",
            [
                {"role": "user", "content": "Я жму 100 кг на 7 повторений, какой 1ПМ?", "payload": {}},
                {
                    "role": "assistant",
                    "content": "123.3 кг по формуле Эпли.",
                    "payload": {
                        "sources": [{"title": "06_diary_metrics_and_1rm", "score": 0.91}],
                        "meta": "4200 мс",
                    },
                },
            ],
        )
        sid = res["id"]
        assert res["added"] == 2
        assert "100 кг" in res["title"]

        sessions = store.list_sessions()
        assert len(sessions) == 1
        assert sessions[0]["id"] == sid
        assert sessions[0]["message_count"] == 2

        loaded = store.get_session(sid)
        assert loaded is not None
        assert len(loaded["messages"]) == 2
        assert loaded["messages"][1]["payload"]["sources"][0]["title"] == "06_diary_metrics_and_1rm"

        store.append_messages(
            sid,
            [
                {"role": "user", "content": "А на фото 3 котёнка?", "payload": {"imageUrl": "/assets/test_samples/three_kittens.jpg"}},
                {
                    "role": "assistant",
                    "content": "Да, найдено 3 котёнка.",
                    "payload": {"visionImage": "/outputs/vision/out.jpg", "visionCounts": {"кошка": 3}},
                },
            ],
        )
        assert store.get_session(sid)["messages"][3]["payload"]["visionCounts"] == {"кошка": 3}

        assert store.rename_session(sid, "Жим лёжа и YOLO") is True
        assert store.get_session(sid)["title"] == "Жим лёжа и YOLO"

        assert store.delete_session(sid) is True
        assert store.get_session(sid) is None
        assert store.list_sessions() == []


def test_rag_chats_api_endpoints():
    with tempfile.TemporaryDirectory() as tmp:
        orig_store = app.state.chat_store
        app.state.chat_store = ChatStore(db_path=Path(tmp) / "api_chats.db")
        try:
            client = TestClient(app)

            r_empty = client.get("/api/rag/chats")
            assert r_empty.status_code == 200
            assert r_empty.json()["chats"] == []

            r_add = client.post(
                "/api/rag/chats/new/messages",
                json={
                    "messages": [
                        {"role": "user", "content": "Объясни бинарный поиск"},
                        {"role": "assistant", "content": "Делит массив пополам за O(log n).", "payload": {"meta": "3100 мс"}},
                    ]
                },
            )
            assert r_add.status_code == 200
            cid = r_add.json()["id"]

            r_list = client.get("/api/rag/chats")
            assert r_list.status_code == 200
            assert len(r_list.json()["chats"]) == 1

            r_get = client.get(f"/api/rag/chats/{cid}")
            assert r_get.status_code == 200
            assert len(r_get.json()["messages"]) == 2
            assert r_get.json()["messages"][1]["payload"]["meta"] == "3100 мс"

            r_ren = client.patch(f"/api/rag/chats/{cid}", json={"title": "Алгоритмы"})
            assert r_ren.status_code == 200
            assert client.get(f"/api/rag/chats/{cid}").json()["title"] == "Алгоритмы"

            r_del = client.delete(f"/api/rag/chats/{cid}")
            assert r_del.status_code == 200
            assert client.get(f"/api/rag/chats/{cid}").status_code == 404
        finally:
            app.state.chat_store = orig_store
