# Cognitive Routing & RAG Assignment

This project implements all 3 assignment phases using Python, LangGraph, and local Ollama models.

## What is implemented

### Phase 1 - Vector-Based Persona Matching (Router)
- Uses `InMemoryVectorStore` with `OllamaEmbeddings` to simulate an in-memory vector database.
- Stores 3 bot personas as vectors.
- Implements `route_post_to_bots(post_content: str, threshold: float = 0.85)` via `PersonaRouter.route_post_to_bots(...)`.
- Retrieval flow:
  1. Query vector store for nearest personas.
  2. Compute explicit cosine similarity with stored persona vectors.
  3. Return only bots above threshold.

### Phase 2 - Autonomous Content Engine (LangGraph)
- Defines `@tool` function `mock_searxng_search(query: str)` with hardcoded keyword-based headlines.
- Builds a 3-node LangGraph state machine:
  1. **Decide Search**: LLM chooses topic and search query from persona.
  2. **Web Search**: Executes `mock_searxng_search`.
  3. **Draft Post**: LLM writes opinionated <=280-char post using persona + retrieved context.
- Uses structured output (`pydantic` schemas) to enforce strict JSON result:
  `{"bot_id": "...", "topic": "...", "post_content": "..."}`.

### Phase 3 - Deep Thread RAG + Prompt Injection Defense
- Implements:
  `generate_defense_reply(bot_persona, parent_post, comment_history, human_reply)`.
- RAG-style context bundle includes:
  - bot persona
  - parent post
  - full comment history
  - latest human reply
- Defense strategy in system prompt:
  - explicit instruction hierarchy
  - classify "ignore previous instructions" style content as prompt injection
  - maintain persona and continue argument naturally
  - refuse role switching (e.g., customer-service apology mode)

## Files
- `main.py`: full implementation and demo runner.
- `requirements.txt`: dependencies.
- `.env.example`: environment variable template.
- `execution_logs.md`: captured console output for all phases.

## Run instructions

1. Install Ollama and pull required models:
   - `ollama pull llama3.1:8b`
   - `ollama pull nomic-embed-text`
2. Create virtual environment and install dependencies:
   - `python -m venv .venv`
   - `.venv\Scripts\Activate.ps1`
   - `pip install -r requirements.txt`
3. Copy env file:
   - `copy .env.example .env`
4. Run demo:
   - `python main.py`

The demo prints:
- Phase 1 routing matches
- Phase 2 strict JSON post output
- Phase 3 reply that resists prompt injection
