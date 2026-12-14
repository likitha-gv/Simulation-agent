"""Chat loop (stage 3): an agent with one tool, run_hh_simulation, which it may call several
times per request (up to the step limit).

Usage (from hh-tool-sim/, Ollama running):  python -m agent.chat
"""

import os
import uuid

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from tools.hh_simulation import run_hh_simulation


# Set by environment variables (the hosted model is chosen by `source .env`); defaults are local Ollama.
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3:4b-instruct")  # non-thinking; see root CLAUDE.md
LLM_API_KEY = os.environ.get("LLM_API_KEY", "ollama")  # secret: never print or log

SYSTEM_PROMPT = """You help a researcher run Hodgkin-Huxley simulations. When they ask for one, call run_hh_simulation.
After a simulation, report its observations as they are. Do not explain causes or add conclusions.
If asked why something happens, say you can run simulations but cannot explain causes yet."""


# Chat loop: one turn per user message; create_agent runs the model/tool loop inside each turn.
def main():
    print(f"Model: {LLM_MODEL} at {LLM_BASE_URL}")
    #Regarding OLLAMA:
    # Context window: ChatOpenAI cannot set num_ctx (Ollama's /v1 endpoint ignores it), so for local
    # Ollama it is set on the server: OLLAMA_CONTEXT_LENGTH=8192 (default 4096 on 16 GB).
    #  ~700 tokens/sim round, ~500/tool result, so 8192 fits ~10 simulations. 
    # One turn allowed to hold up to 6 rounds (recursion_limit below). 
    # Ctx overflow silently drops the oldest messages,including the system prompt.
   
    # Regarding hosted model - DeepSeek
    # Thinking off: start at the cheapest setting and move up only when evals show a failure (see CHANGELOG).
    # DeepSeek-specific; check that output tokens per call stay small, to confirm the host applied it.
    llm = ChatOpenAI(
        base_url=LLM_BASE_URL, model=LLM_MODEL, api_key=LLM_API_KEY, temperature=0,
        extra_body={"thinking": {"type": "disabled"}},
    )
    agent = create_agent(
        llm, tools=[run_hh_simulation], system_prompt=SYSTEM_PROMPT, checkpointer=InMemorySaver()
    )
    thread_id = str(uuid.uuid4())  # one conversation per thread; the checkpointer holds its history
    while True:
        try:
            text = input("\nRequest, quit, or reset: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in ("quit", "exit"):
            break
        if text.lower() == "reset": # use to switch to an unrelated simulation / when exceeding context window and model starts ignoring system prompt
            thread_id = str(uuid.uuid4())
            print("Conversation reset.")
            continue
        if text:
            # recursion_limit counts graph steps (model call or tool run = 1 each): 13 = at most 6 tool rounds.
            config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 13}
            try:
                for update in agent.stream({"messages": [HumanMessage(text)]}, config, stream_mode="updates"):
                    for step in update.values():  # {"model" | "tools": {"messages": [...]}}
                        for message in step["messages"]:
                            message.pretty_print()
            except GraphRecursionError:
                thread_id = str(uuid.uuid4())  # the old thread ends on an unanswered tool call
                print("Stopped: step limit reached. Conversation reset.")


if __name__ == "__main__":
    main()
