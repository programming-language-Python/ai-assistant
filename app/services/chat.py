from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from sqlalchemy.orm import Session

from app.ai.prompts import SYSTEM_PROMPT
from app.services.knowledge import get_context


# Вариант 1 RAG
def answer(db: Session, question: str, llm: BaseChatModel):
    context = get_context(db, question)

    if not context:
        return "В базе знаний нет информации для ответа."

    # Шаблоны промптов и цепочки LCEL
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Контекст: {context}. Вопрос: {question}")
    ])

    chain = prompt | llm  # цепочки. Объединил цепочку invoke
    # основная функция в langchain
    # с цепочкой делает сначала invoke с prompt, а результат prompt поставит в llm, а затем выполнит invoke с llm
    return chain.invoke({"context": context, "question": question}).text
