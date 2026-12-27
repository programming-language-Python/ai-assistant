from typing import Annotated

from fastapi import APIRouter
from fastapi.params import Depends
from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session

from app.ai.agent import build_agent
from app.ai.llm import get_llm
from app.db.session import get_db
from app.schemas.ask import ChatRequest, ChatResponse, AgentRequest
from app.services.chat import answer

router = APIRouter()


@router.post("/ask")
def ask(
        payload: ChatRequest,
        llm: Annotated[BaseChatModel, Depends(get_llm)],
        db: Annotated[Session, Depends(get_db)]
):
    response = answer(db, payload.question, llm)

    if response.need_human_supports:
        # функция отправления уведомления например на telegram
        print("Зовём поддержку!")

    return response


@router.post("/agent")
def ask_agent(
        payload: AgentRequest,
        llm: Annotated[BaseChatModel, Depends(get_llm)],
):
    agent = build_agent(llm)

    results = agent.invoke(
        {"messages": [("human", payload.question)]},
        config={
            "configurable": {
                "thread_id": payload.thread_id
            }
        }
    )

    return ChatResponse(answer=results["messages"][-1].text)
