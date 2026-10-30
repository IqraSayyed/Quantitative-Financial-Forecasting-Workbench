"""
Research assistant chat routes.
"""

import logging
from fastapi import APIRouter

from schemas.assistant import AssistantChatRequest, AssistantChatResponse
from services.assistant_service import assistant_service

logger = logging.getLogger("quant_risk.api.assistant")

router = APIRouter(tags=["Assistant"])


@router.post("/api/assistant/chat", response_model=AssistantChatResponse)
def assistant_chat(req: AssistantChatRequest) -> AssistantChatResponse:
    """
    Context-aware research assistant grounded in computed financial and risk metrics.
    """
    try:
        return assistant_service.generate_reply(req)
    except Exception as exc:  # noqa: BLE001
        logger.error("Assistant generation error: %s", exc, exc_info=True)
        return AssistantChatResponse(
            success=False,
            reply=(
                "The research assistant encountered an internal error. Quantitative "
                "calculations remain unaffected."
            ),
            isSimulated=True,
            error="assistant_generation_failed",
        )
