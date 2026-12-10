"""Tab 1 API: Text RAG chat & knowledge base management."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel

router = APIRouter(prefix="/api/rag", tags=["rag"])


class ChatRequest(BaseModel):
    question: str
    history: list[dict] = []
    concise: bool = False
    strict_rag: bool = False


class AddTextRequest(BaseModel):
    title: str
    content: str


class ChatMessageIn(BaseModel):
    role: str
    content: str
    payload: dict = {}


class AppendMessagesRequest(BaseModel):
    messages: list[ChatMessageIn]
    title: Optional[str] = None


class CreateChatRequest(BaseModel):
    title: str = "Новый чат"


class RenameChatRequest(BaseModel):
    title: str


@router.post("/ask")
def ask_rag(payload: ChatRequest, request: Request) -> dict:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Вопрос не может быть пустым")
    rag = request.app.state.rag
    extra_context = None
    if not payload.strict_rag and rag.is_personal_diary_query(question):
        diary = getattr(request.app.state, "diary", None)
        if diary is not None:
            extra_context = diary.build_snapshot()
    return rag.ask(
        question=question,
        history=payload.history,
        concise=payload.concise,
        extra_context=extra_context,
        strict_rag=payload.strict_rag,
    )


@router.get("/documents")
def list_documents(request: Request) -> dict:
    rag = request.app.state.rag
    docs = rag.store.list_documents()
    return {"documents": docs, "total_chunks": rag.store.count_chunks()}


@router.post("/documents/text")
def add_text_document(payload: AddTextRequest, request: Request) -> dict:
    if not payload.title.strip() or not payload.content.strip():
        raise HTTPException(status_code=400, detail="Укажите название и содержимое")
    rag = request.app.state.rag
    chunks = rag.index_text(title=payload.title.strip(), content=payload.content, source="kb")
    return {"status": "ok", "title": payload.title.strip(), "chunks": chunks}


@router.post("/documents/upload")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    title: Optional[str] = None,
) -> dict:
    raw = await file.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1251", errors="ignore")
    if not text.strip():
        raise HTTPException(status_code=400, detail="Файл пустой или не является текстовым (.txt/.md)")
    doc_title = (title or file.filename or "Загруженный документ").rsplit(".", 1)[0]
    rag = request.app.state.rag
    chunks = rag.index_text(title=doc_title, content=text, source="kb")
    return {"status": "ok", "title": doc_title, "chunks": chunks}


@router.delete("/documents/{title}")
def delete_document(title: str, request: Request) -> dict:
    rag = request.app.state.rag
    rag.store.delete_document(title)
    return {"status": "deleted", "title": title}


# ==================== Saved Assistant Chats ====================
@router.get("/chats")
def list_chats(request: Request) -> dict:
    chat_store = request.app.state.chat_store
    return {"chats": chat_store.list_sessions(limit=50)}


@router.get("/chats/{chat_id}")
def get_chat(chat_id: str, request: Request) -> dict:
    chat_store = request.app.state.chat_store
    session = chat_store.get_session(chat_id)
    if not session:
        raise HTTPException(status_code=404, detail="Чат не найден")
    return session


@router.post("/chats")
def create_chat(payload: CreateChatRequest, request: Request) -> dict:
    chat_store = request.app.state.chat_store
    return chat_store.create_session(title=payload.title)


@router.post("/chats/{chat_id}/messages")
def append_chat_messages(chat_id: str, payload: AppendMessagesRequest, request: Request) -> dict:
    if not payload.messages:
        raise HTTPException(status_code=400, detail="Список сообщений пуст")
    chat_store = request.app.state.chat_store
    raw_messages = [m.model_dump() for m in payload.messages]
    return chat_store.append_messages(
        session_id=chat_id,
        messages=raw_messages,
        fallback_title=payload.title,
    )


@router.patch("/chats/{chat_id}")
def rename_chat(chat_id: str, payload: RenameChatRequest, request: Request) -> dict:
    if not payload.title.strip():
        raise HTTPException(status_code=400, detail="Название не может быть пустым")
    chat_store = request.app.state.chat_store
    ok = chat_store.rename_session(chat_id, payload.title.strip())
    if not ok:
        raise HTTPException(status_code=404, detail="Чат не найден")
    return {"status": "renamed", "id": chat_id, "title": payload.title.strip()}


@router.delete("/chats/{chat_id}")
def delete_chat(chat_id: str, request: Request) -> dict:
    chat_store = request.app.state.chat_store
    ok = chat_store.delete_session(chat_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Чат не найден")
    return {"status": "deleted", "id": chat_id}
