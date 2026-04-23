from __future__ import annotations

import logging
import os
import re
from typing import Dict, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from tenacity import retry, stop_after_attempt, wait_exponential

from agent.intent import IntentClassifier
from agent.rag import RAGService
from agent.state import AgentState
from agent.tools import mock_lead_capture


logger = logging.getLogger(__name__)

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def history_to_text(history: list[dict[str, str]]) -> str:
    return "\n".join([f"{m['role']}: {m['content']}" for m in history[-8:]])


class AgentNodes:
    def __init__(self, rag_service: RAGService, model_name: str = "llama-3.1-8b-instant") -> None:
        self.rag = rag_service
        self.intent_classifier = IntentClassifier(model_name=model_name)
        self.llm = ChatGroq(
            model=model_name,
            temperature=0.3,
            groq_api_key=os.getenv("GROQ_API_KEY"),
        )
        self.rag_answer_prompt = ChatPromptTemplate.from_template(
            """You are AutoStream's product assistant.
Answer the user using only the provided context.

Rules:
- Sound energetic, helpful, and premium.
- Be concise (max 3 sentences).
- Do not greet repeatedly.
- Use light persuasive language that highlights value and outcomes.
- End with one short, friendly CTA that keeps momentum (for example: ask if they want the best-fit plan).
- Do not ask for budget, payment, billing, or any extra sales qualification.
- If context does not contain the answer, say that clearly and ask one focused follow-up question.

User message:
{message}

Retrieved context:
{rag_context}
"""
        )

    def intent_classifier_node(self, state: AgentState) -> Dict:
        history = history_to_text(state.get("conversation_history", []))
        latest = state.get("latest_user_message", "")

        if state.get("awaiting_field") and not state.get("lead_captured"):
            intent = "high_intent"
        else:
            intent = self.intent_classifier.classify(latest, history).intent
        return {"intent": intent}

    def rag_retrieval_node(self, state: AgentState) -> Dict:
        latest = state.get("latest_user_message", "")
        context = self.rag.retrieve_context(latest)
        return {"rag_context": context}

    def _next_missing_field(self, state: AgentState) -> Optional[str]:
        if not state.get("name"):
            return "name"
        if not state.get("email"):
            return "email"
        if not state.get("platform"):
            return "platform"
        return None

    def lead_collection_node(self, state: AgentState) -> Dict:
        updates: Dict = {}
        awaiting_field = state.get("awaiting_field")
        text = state.get("latest_user_message", "").strip()

        # If collection just started, ask for the first missing field.
        if not awaiting_field:
            updates["awaiting_field"] = self._next_missing_field(state)
            return updates

        if awaiting_field == "name":
            updates["name"] = text
        elif awaiting_field == "email":
            if EMAIL_REGEX.match(text):
                updates["email"] = text
            else:
                updates["response"] = "That email looks invalid. Please share a valid email address."
                updates["awaiting_field"] = "email"
                return updates
        elif awaiting_field == "platform":
            updates["platform"] = text

        merged_state = {**state, **updates}
        updates["awaiting_field"] = self._next_missing_field(merged_state)
        return updates

    def tool_execution_node(self, state: AgentState) -> Dict:
        name = state.get("name")
        email = state.get("email")
        platform = state.get("platform")

        if state.get("lead_captured"):
            return {}
        if not (name and email and platform):
            return {}
        if not EMAIL_REGEX.match(email):
            return {"response": "I still need a valid email before I can submit your lead."}

        result = mock_lead_capture(name=name, email=email, platform=platform)
        return {
            "lead_captured": True,
            "just_captured": True,
            "tool_result": result,
            "awaiting_field": None,
        }

    @retry(wait=wait_exponential(multiplier=1, min=1, max=8), stop=stop_after_attempt(3))
    def _generate_rag_response(self, payload: Dict) -> str:
        chain = self.rag_answer_prompt | self.llm
        return chain.invoke(payload).content

    def _ask_for_field(self, field_name: str) -> str:
        prompts = {
            "name": "Awesome choice, let's get you set up. What is your full name?",
            "email": "Perfect, you are one step away. What is your best email address?",
            "platform": "Great. Which platform are you focused on right now (Instagram, YouTube, or TikTok)?",
        }
        return prompts[field_name]

    def response_generator_node(self, state: AgentState) -> Dict:
        if state.get("response"):
            return {}

        # Confirm exactly once right after successful tool call.
        if state.get("just_captured") and state.get("tool_result"):
            return {
                "response": "Excellent, your details are in. Our team will reach out shortly and help you pick the fastest path to results."
            }

        awaiting_field = state.get("awaiting_field")
        if awaiting_field:
            return {"response": self._ask_for_field(awaiting_field)}

        intent = state.get("intent", "")
        if intent == "greeting":
            return {
                "response": "Hey, great to have you here. I can help you find the best AutoStream plan in minutes - want pricing, features, or a quick recommendation?"
            }

        if intent == "product_query":
            rag_context = state.get("rag_context", "")
            if not rag_context:
                return {
                    "response": "I do not have that exact detail in my current knowledge base yet. What would you like me to compare for you so I can guide you to the right plan?"
                }
            response = self._generate_rag_response(
                {
                    "message": state.get("latest_user_message", ""),
                    "rag_context": rag_context,
                }
            )
            return {"response": response}

        # High intent without active lead collection means capture is done or user changed topic.
        if state.get("lead_captured"):
            return {
                "response": "Your signup details are already submitted. If you want, I can still help you compare plans so you choose the most profitable one."
            }

        response = "I can help you choose the right plan and get started fast. If you are ready, I will quickly collect your name, email, and platform."
        return {"response": response}
