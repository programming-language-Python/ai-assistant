from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from ai.prompts import SYSTEM_PROMPT
from db.session import SessionLocal
from services.knowledge import get_context

# краткосрочная память
memory_saver = InMemorySaver()


@tool
def search_base(question: str):
    """Ищет документы векторным поиском по запросу пользователя"""
    with SessionLocal as db:
        return get_context(db, question)


def build_agent(llm: BaseChatModel):
    return create_agent(
        model=llm,
        tools=[search_base],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=memory_saver,
    )
