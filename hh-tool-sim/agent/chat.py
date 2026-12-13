"""Chat loop (stage 3): an agent with one tool, run_hh_simulation, which it may call several
times per request (up to the step limit).

Usage (from hh-tool-sim/, Ollama running):  python -m agent.chat
"""

import uuid

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from tools.hh_simulation import run_hh_simulation


LLM_MODEL = "qwen3:4b-instruct"  # non-thinking; see root CLAUDE.md

SYSTEM_PROMPT = """You help a researcher run Hodgkin-Huxley simulations. When they ask for one, call run_hh_simulation.
After a simulation, report its observations as they are. Do not explain causes or add conclusions.
If asked why something happens, say you can run simulations but cannot explain causes yet."""


# Chat loop: one turn per user message; create_agent runs the model/tool loop inside each turn.
def main():
    # num_ctx: Ollama default context window from available memory (4096 tokens on 16 GB machine)
    # manually set to 8192 here. Each sim round is ~700 tokens
    # (the tool result alone is ~500), so 8192 fits ~10 simulations. 
    # One turn allowed to hold up to 6 rounds (recursion_limit below). 
    # Ctx overflow silently drops the oldest messages,including the system prompt.
    llm = ChatOllama(model=LLM_MODEL, reasoning=False, temperature=0, num_ctx=8192)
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
