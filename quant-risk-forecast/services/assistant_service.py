"""
Research Assistant Service for Quant Risk Forecast Platform.

Provides context-aware analysis grounded strictly in computed financial metrics.
Supports optional LLM integration (Groq / OpenAI) if an API key is provided via environment variables,
with fallback to deterministic quantitative synthesis without inventing numerical metrics.
"""

import os
import logging
from typing import Dict, List, Optional, Tuple, Any

from schemas.assistant import AssistantChatRequest, AssistantChatResponse

logger = logging.getLogger("quant_risk.services.assistant")


class AssistantService:
    """
    Quantitative research assistant service.
    """

    def __init__(self):
        self.groq_key = os.environ.get("GROQ_API_KEY", "").strip()
        self.openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

    def generate_reply(self, req: AssistantChatRequest) -> AssistantChatResponse:
        """
        Generate grounded assistant response.
        """
        ctx = req.context
        query = req.message.lower().strip()

        # If Groq is configured, attempt LLM call
        if self.groq_key:
            try:
                from groq import Groq
                client = Groq(api_key=self.groq_key)
                system_prompt = (
                    "You are a Senior Quantitative Risk Researcher and Financial ML Assistant. "
                    "Analyze time series forecasts and risk metrics based strictly on the provided context. "
                    "Do NOT fabricate market prices or probabilities not present in the context. "
                    f"Context: Asset: {ctx.asset}, Model: {ctx.modelId}, Horizon: {ctx.horizonDays} days, "
                    f"Regime: {ctx.currentRegime}, Last Price: {ctx.lastPrice}, "
                    f"Forecast Endpoint: {ctx.forecastEndpoint}, Percent Change: {ctx.percentChange}%."
                )
                messages = [{"role": "system", "content": system_prompt}]
                for m in req.conversationHistory[-4:]:
                    messages.append({"role": m.role, "content": m.content})
                messages.append({"role": "user", "content": req.message})

                completion = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=messages,
                    max_tokens=600,
                    temperature=0.2,
                )
                reply_text = completion.choices[0].message.content or ""
                return AssistantChatResponse(
                    success=True,
                    reply=reply_text,
                    suggestions=[
                        f"Explain downside VaR for {ctx.asset}",
                        "Compare TimesFM against the Zero Baseline",
                        "What factors drove the current regime classification?",
                    ],
                    isSimulated=False,
                )
            except Exception as exc:
                logger.warning(f"Groq API call failed: {exc}, falling back to deterministic synthesis.")

        # Deterministic grounded quantitative synthesis
        last_p = f"${ctx.lastPrice:.2f}" if ctx.lastPrice else "N/A"
        end_p = f"${ctx.forecastEndpoint:.2f}" if ctx.forecastEndpoint else "N/A"
        pct = f"{ctx.percentChange:+.2f}%" if ctx.percentChange is not None else "N/A"
        regime = ctx.currentRegime or "Neutral"

        if "risk" in query or "var" in query or "drawdown" in query:
            reply = (
                f"### Quantitative Risk Synthesis for **{ctx.asset}**\n\n"
                f"- **Market State:** Classified under **{regime}** regime via Gaussian HMM.\n"
                f"- **Latest Price:** {last_p}\n"
                f"- **Risk Considerations:** In a {regime.lower()} market state, downside fat-tail risks "
                f"typically exhibit excess kurtosis. Parametric Gaussian VaR may underestimate tail vulnerability; "
                f"refer to non-parametric Historical VaR (95% and 99%) and Expected Shortfall in the Regimes & Risk tab."
            )
        elif "compare" in query or "model" in query or "baseline" in query:
            reply = (
                f"### Model Comparison Insight for **{ctx.asset}**\n\n"
                f"- **Active Model:** `{ctx.modelId}`\n"
                f"- **Horizon:** {ctx.horizonDays} trading days\n"
                f"- **Projected Trajectory:** {last_p} → {end_p} ({pct})\n\n"
                f"Open the Models tab to compare registered methods over one shared window. "
                f"Error metrics are reported only when genuinely observed prices are "
                f"available after the evaluation origin; otherwise the comparison states "
                f"that they cannot be computed."
            )
        elif "regime" in query or "hmm" in query:
            reply = (
                f"### Regime Detection Architecture\n\n"
                f"The current market state for **{ctx.asset}** is a **4-state Gaussian Hidden Markov Model (HMM)** "
                f"classification computed with causal forward filtering:\n"
                f"- Features: trailing 20-day mean return, annualized volatility, maximum drawdown, "
                f"VIX percentile proxy, trend ratio, market breadth and a constant cross-asset correlation proxy.\n"
                f"- Regime labels are descriptive analytics, not trading signals, and are fully decoupled "
                f"from the forecasting model."
            )
        else:
            reply = (
                f"### Analysis Overview for **{ctx.asset}**\n\n"
                f"- **Origin Price:** {last_p}\n"
                f"- **Forecast Endpoint ({ctx.horizonDays}d):** {end_p} ({pct})\n"
                f"- **Operating Regime:** **{regime}**\n"
                f"- **Forecasting Engine:** Base TimesFM 200M parameter foundation model.\n\n"
                f"Would you like to examine the historical drawdown curve or compare this forecast with conservative baselines?"
            )

        suggestions = [
            f"Explain downside risk metrics for {ctx.asset}",
            "Compare forecast against the Zero Baseline",
            "What factors define the current HMM regime?",
        ]

        return AssistantChatResponse(
            success=True,
            reply=reply,
            suggestions=suggestions,
            isSimulated=True,
        )


# Global singleton instance
assistant_service = AssistantService()
