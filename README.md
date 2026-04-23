# AutoStream Social-to-Lead Conversational Agent

Production-style conversational AI agent for SaaS lead qualification.  
It uses LangGraph stateful orchestration, Groq-hosted LLMs, and FAISS-backed RAG to answer grounded product questions and capture qualified leads only when complete user data is available.

## 1) Setup Instructions

1. Ensure Python 3.9+ is installed.
2. Go to the project folder:
   ```bash
   cd project
   ```
3. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Update `.env` with your Groq key:
   ```env
   GROQ_API_KEY=your_real_key
   GROQ_MODEL=llama-3.1-8b-instant
   ```

## 2) How To Run Locally

- Interactive mode:
  ```bash
  python main.py
  ```
- Built-in test conversations:
  ```bash
  python main.py --demo
  ```

## 3) Architecture (Why This Is Production-Oriented)

The agent is implemented as a LangGraph workflow with explicit nodes for intent detection, retrieval, lead collection, tool execution, and final response generation. This graph-first architecture provides deterministic control over non-deterministic LLM behavior. Every user turn is classified using a structured LLM output into `greeting`, `product_query`, or `high_intent`. Product and policy questions route through a FAISS retriever backed by HuggingFace sentence embeddings, ensuring semantic matching rather than fragile keyword rules. Retrieved context is injected into response generation, and prompts enforce grounded answering to minimize hallucinations.

For high-intent users, the graph transitions to progressive lead collection where `name`, `email`, and `platform` are captured in order and persisted in graph state. Email input is validated via regex. A guarded tool node executes `mock_lead_capture(...)` only after all required fields are present and valid, preventing premature calls. Conversation history and outcomes are logged for observability, and LLM calls include retry behavior for transient failures. This design balances flexibility (natural conversation) with strict business constraints (qualified lead capture and controlled automation).

## 4) Why LangGraph Was Used

- Supports explicit stateful orchestration across multiple turns.
- Enables strict routing and tool gating (critical for lead capture correctness).
- Easier to extend with additional nodes (CRM writeback, compliance checks, scoring).
- More robust for production than linear chains for branching conversation logic.

## 5) How State Is Managed

State (`agent/state.py`) stores:
- `conversation_history`
- `intent`
- `name`
- `email`
- `platform`
- `awaiting_field`
- `lead_captured`
- `rag_context`
- `response`

Each turn updates state and re-enters the graph. Lead data persists until completion.

## 6) How RAG Is Implemented

- Knowledge source: `data/knowledge_base.json`
- Chunking: word-window chunking with overlap
- Embeddings: HuggingFace `sentence-transformers/all-MiniLM-L6-v2`
- Vector DB: FAISS
- Retrieval: top-k semantic retrieval
- Grounding: response prompt instructs model to use retrieved context only

## 7) WhatsApp Webhook Integration Approach

To integrate with WhatsApp (Meta Cloud API):

1. Build a small FastAPI/Flask endpoint to receive webhook messages.
2. Map each WhatsApp user ID to a persisted `AgentState` (Redis or DB).
3. On inbound message:
   - load state,
   - call graph invoke for that user,
   - save updated state.
4. Send assistant response back via WhatsApp send-message API.
5. On lead capture, trigger CRM sync (HubSpot/Salesforce) in tool node extension.

This architecture keeps LangGraph as the conversation brain while webhooks handle transport.

## Project Structure

```
project/
├── main.py
├── agent/
│   ├── __init__.py
│   ├── graph.py
│   ├── state.py
│   ├── nodes.py
│   ├── tools.py
│   ├── intent.py
│   └── rag.py
├── data/
│   └── knowledge_base.json
├── requirements.txt
├── README.md
└── .env
```
