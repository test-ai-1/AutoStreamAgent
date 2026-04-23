from __future__ import annotations

import logging
import os
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential


logger = logging.getLogger(__name__)


class IntentClassification(BaseModel):
    intent: Literal["greeting", "product_query", "high_intent"] = Field(
        ..., description="Predicted user intent class."
    )
    rationale: str = Field(..., description="Short reason for the classification.")


class IntentClassifier:
    def __init__(self, model_name: str = "llama-3.1-8b-instant") -> None:
        self.llm = ChatGroq(
            model=model_name,
            temperature=0,
            groq_api_key=os.getenv("GROQ_API_KEY"),
        )
        self.structured_llm = self.llm.with_structured_output(IntentClassification)
        self.prompt = ChatPromptTemplate.from_template(
            """You are an intent classifier for AutoStream sales conversations.
Classify the user message into exactly one label:
- greeting: greetings, small talk, opening messages.
- product_query: asks about product, pricing, features, policy, support, comparison.
- high_intent: shows purchase intent or signup readiness.

High-intent examples include:
- "I want to buy"
- "I want Pro plan"
- "How do I sign up?"
- "Let's proceed"

Conversation history:
{history}

Current user message:
{message}

Return structured output only."""
        )

    @retry(wait=wait_exponential(multiplier=1, min=1, max=8), stop=stop_after_attempt(3))
    def classify(self, message: str, history: str) -> IntentClassification:
        chain = self.prompt | self.structured_llm
        result = chain.invoke({"message": message, "history": history})
        logger.info("Intent classified as %s (%s)", result.intent, result.rationale)
        return result
