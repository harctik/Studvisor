"""Chat routes: replies from the student's records, with history and streaming."""
import json
from typing import Optional

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.chatbot import detect_emotion, process_chat
from backend.app.database import get_db
from backend.app.models import ChatHistory
from backend.core.config import get_settings
from backend.core.ratelimit import chat_limit, limiter
from backend.core.security import get_current_student

router = APIRouter(prefix="/chat", tags=["Chat"])


def remember(db: Session, student, data, response: str) -> None:
    """Keep the exchange in the student's history. On the public demo every visitor
    is the same student, so nothing is kept and one visitor's questions are never shown to the next."""
    if get_settings().PUBLIC_DEMO:
        return
    db.add(ChatHistory(student_id=student.id, query=data.query, response=response, context_page=data.context_page))
    db.commit()


class ChatInput(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    context_page: Optional[str] = Field(default=None, max_length=40)


@router.post("/")
@limiter.limit(chat_limit)
def chat(data: ChatInput, request: Request, student=Depends(get_current_student), db: Session = Depends(get_db)):
    """Answer a question from the student's records."""
    response = process_chat(db, student, data.query)
    remember(db, student, data, response)
    return {"response": response, "emotion": detect_emotion(data.query)}


@router.post("/stream")
@limiter.limit(chat_limit)
async def chat_stream(data: ChatInput, request: Request, student=Depends(get_current_student), db: Session = Depends(get_db)):
    """The same reply as server-sent events."""
    response = process_chat(db, student, data.query)
    remember(db, student, data, response)

    def generate():
        # One event per line. Joining the tokens gives back the reply exactly,
        # so Markdown tables and lists survive.
        lines = response.splitlines(keepends=True) or [""]
        for i, line in enumerate(lines):
            yield f"data: {json.dumps({'token': line, 'done': i == len(lines) - 1})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.get("/history")
def history(student=Depends(get_current_student), db: Session = Depends(get_db)):
    """Last 50 chat messages for this student."""
    if get_settings().PUBLIC_DEMO:
        return {"messages": []}
    msgs = db.query(ChatHistory).filter(
        ChatHistory.student_id == student.id
    ).order_by(ChatHistory.created_at.desc()).limit(50).all()
    return {"messages": [{"query": m.query, "response": m.response,
                          "context_page": m.context_page, "date": str(m.created_at)} for m in msgs]}


@router.delete("/history")
def clear_history(student=Depends(get_current_student), db: Session = Depends(get_db)):
    """Clear chat history for this student."""
    db.query(ChatHistory).filter(ChatHistory.student_id == student.id).delete()
    db.commit()
    return {"message": "Chat history cleared"}


@router.get("/suggestions")
def suggestions(student=Depends(get_current_student), db: Session = Depends(get_db)):
    """Context-aware question suggestions based on student state."""
    from backend.app.models import Attendance
    records = db.query(Attendance).filter(Attendance.student_id == student.id).all()
    total = len(records)
    present = sum(1 for r in records if r.status == "P")
    pct = round(present / total * 100, 1) if total > 0 else 100

    base = [
        "What is my CGPA?",
        "Show my attendance",
        "Which subjects need improvement?",
        "Am I eligible for exams?",
    ]

    if pct < 75:
        base.insert(0, "How many classes do I need to reach 75%?")
        base.append("Can I still write exams?")
    elif pct >= 90:
        base.append("Is it safe to bunk a class?")

    return {"suggestions": base}
