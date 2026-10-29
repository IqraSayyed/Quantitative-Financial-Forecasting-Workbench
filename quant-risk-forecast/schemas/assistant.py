from typing import List, Optional
from pydantic import BaseModel, Field


class AssistantChatContext(BaseModel):
    asset: str
    modelId: str
    horizonDays: int
    currentRegime: Optional[str] = "Bull"
    lastPrice: Optional[float] = None
    forecastEndpoint: Optional[float] = None
    percentChange: Optional[float] = None


class ChatMessage(BaseModel):
    role: str
    content: str


class AssistantChatRequest(BaseModel):
    message: str
    context: AssistantChatContext
    conversationHistory: List[ChatMessage] = Field(default_factory=list)


class AssistantChatResponse(BaseModel):
    success: bool
    reply: str
    suggestions: Optional[List[str]] = None
    isSimulated: bool = False
    error: Optional[str] = None
