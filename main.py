from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv

from agent.graph import build_graph
from agent.nodes import AgentNodes
from agent.rag import RAGService
from agent.state import AgentState, create_initial_state


def configure_logging() -> None:
    logging.basicConfig(
        filename="autostream_agent.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


def append_turn(state: AgentState, role: str, content: str) -> None:
    history = state.get("conversation_history", [])
    history.append({"role": role, "content": content})
    state["conversation_history"] = history


def run_turn(app, state: AgentState, user_message: str) -> AgentState:
    state["latest_user_message"] = user_message
    state["rag_context"] = ""
    state["response"] = ""
    state["just_captured"] = False

    append_turn(state, "user", user_message)
    updated = app.invoke(state)
    reply = updated.get("response", "Could you rephrase that?")
    append_turn(updated, "assistant", reply)
    logging.info("User: %s", user_message)
    logging.info("Assistant: %s", reply)
    return updated


def print_turn(user: str, assistant: str) -> None:
    print(f"\nUser: {user}")
    print(f"Assistant: {assistant}")


def run_scripted_conversation(app, messages: Iterable[str], title: str) -> None:
    state = create_initial_state()
    print(f"\n=== {title} ===")
    for msg in messages:
        state = run_turn(app, state, msg)
        print_turn(msg, state.get("response", ""))


def interactive_loop(app) -> None:
    state = create_initial_state()
    print("AutoStream Agent is live. Type 'exit' to stop.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Session ended.")
            break
        state = run_turn(app, state, user_input)
        print(f"Agent: {state.get('response', '')}")


def main() -> None:
    load_dotenv()
    configure_logging()

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found. Set it in your .env file.")

    parser = argparse.ArgumentParser(description="AutoStream conversational lead agent")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run built-in test conversations instead of interactive mode.",
    )
    args = parser.parse_args()

    kb_path = Path("data/knowledge_base.json")
    rag_service = RAGService(str(kb_path))
    model_name = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    nodes = AgentNodes(rag_service=rag_service, model_name=model_name)
    app = build_graph(nodes)

    if args.demo:
        run_scripted_conversation(
            app,
            [
                "Hi there!",
                "Can you share pricing for AutoStream?",
                "I want the Pro plan. How do I sign up?",
                "John Carter",
                "john.carter@example.com",
                "Instagram",
            ],
            title="Demo 1: Greeting -> Pricing -> High Intent -> Lead Capture",
        )
        run_scripted_conversation(
            app,
            [
                "I want to buy now",
                "Sarah",
                "sarah-at-mail.com",
                "sarah@mail.com",
                "YouTube",
            ],
            title="Demo 2: Missing/Invalid Email Handling",
        )
        run_scripted_conversation(
            app,
            [
                "Hello",
                "What is your refund policy?",
                "Maybe later",
                "I want to sign up now",
                "Mike",
                "mike@mail.com",
                "TikTok",
            ],
            title="Demo 3: Policy Query and Delayed High Intent",
        )
    else:
        interactive_loop(app)


if __name__ == "__main__":
    main()
