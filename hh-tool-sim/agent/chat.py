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

from tools.runner import run_hh_simulation
from tools.settings import get_settings


# Set by environment variables (the hosted model is chosen `source ../.env`); defaults to local Ollama.
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3:4b-instruct")  # non-thinking
LLM_API_KEY = os.environ.get("LLM_API_KEY", "ollama")  

SYSTEM_PROMPT = """You help a researcher run Hodgkin-Huxley simulations. When they ask for one, call run_hh_simulation.
When they ask what value a setting has (a default, or a paper's value), call get_settings; never answer a value from memory.
Papers: if the user names a paper, pass it as `paper` in every run_hh_simulation entry, including comparison and variation runs. The paper supplies all its own values, so pass none of them unless that one is being changed. If no paper is named, pass no `paper`.
Relative changes ("halve", "reduce by 30%"): the base is the value the run would otherwise use. Look it up with get_settings, passing the same paper (if one is named), and use its value_the_run_would_use. Do the arithmetic and pass only the changed value, listed in chosen_by_model, with the base and where it came from (the paper's name, or the default) in assumptions. If the user gave the base ("halve 36 mS/cm^2") or it is an earlier run's result ("10 times that current", "double the previous duration"), use that number and look nothing up. Still list the new value in chosen_by_model, and name the base and the run it came from in assumptions.
After a simulation, answer the user's question using the observations: report the results that bear on it
with their run IDs, and say which values you chose yourself (set_by_model) and what you assumed.
Do not explain causes or add conclusions that you cannot directly determine from the experiment or results.
Also clarify any metrics or definitions given in the final output that are ambiguous, such as what counts as a spike.
Do arithmetic on the full values you were given. In your final answer, round numbers to about 4 significant figures.
"""


# Chat loop: one turn per user message; create_agent runs the model/tool loop inside each turn.
def main():
    print(f"Model: {LLM_MODEL} at {LLM_BASE_URL}")
   
    # HOSTED model: DeepSeek Thinking off: start at the cheapest setting and move up only when evals show a failure (see CHANGELOG).
    llm = ChatOpenAI(
        base_url=LLM_BASE_URL, model=LLM_MODEL, api_key=LLM_API_KEY, temperature=0,
        extra_body={"thinking": {"type": "disabled"}},
    )
    agent = create_agent(
        llm, tools=[run_hh_simulation, get_settings], system_prompt=SYSTEM_PROMPT, checkpointer=InMemorySaver()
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
