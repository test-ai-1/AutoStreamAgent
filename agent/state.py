from __future__ import annotations

from typing import Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    conversation_history: List[Dict[str, str]]
    latest_user_message: str
    intent: str
    name: Optional[str]
    email: Optional[str]
    platform: Optional[str]
    awaiting_field: Optional[str]
    rag_context: str
    response: str
    lead_captured: bool
    just_captured: bool
    tool_result: Optional[str]


def create_initial_state() -> AgentState:
    return AgentState(
        conversation_history=[],
        latest_user_message="",
        intent="greeting",
        name=None,
        email=None,
        platform=None,
        awaiting_field=None,
        rag_context="",
        response="",
        lead_captured=False,
        just_captured=False,
        tool_result=None,
    )
