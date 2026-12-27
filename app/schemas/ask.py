from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str


class AgentRequest(BaseModel):
    question: str
    thread_id: int


class ChatResponse(BaseModel):
    answer: str
    source_id: list[int] = Field(
        description="ID использованных документов"
    )
    need_human_supports: bool = Field(
        description="Требуется ли помощь поддержки"
    )
