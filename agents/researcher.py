from langchain_core.messages import SystemMessage

from agents.model import model
from config import get_research_tools
from states.state import ResearchState

# Specialized researcher agent node: dynamically binds tools for the selected source
def researcher(state: ResearchState):
    source = state["source"]
    searches = state.get("searches_done", [])

    # Dynamically retrieve and bind tools corresponding to the user-selected source
    research_tools = get_research_tools(source)
    research_model = model.bind_tools(research_tools)

    # Inform user when synthesizing retrieved evidence
    if state.get("evidence_found", False):
        print("Synthesizing research findings...")

    # Keep static instructions first for prompt caching; avoid duplicating raw tool outputs from state["messages"]
    system_prompt = f"""You are a research agent. Selected source: {source}.
Only use the tools available to you for that source.

RULES:
- Base your answer ONLY on evidence returned in tool results.
- If tools find no relevant evidence, or results are unrelated, DO NOT answer from memory; return exactly:
  "Could not find relevant information in the selected source: {source}"
- Always research before answering. Do not repeat or rephrase previous searches.
- If a tool says the query was already searched, use the existing evidence.
- Stop as soon as you have sufficient reliable evidence.
- Cite ONLY URLs, filenames, or source details explicitly present in tool results. Never invent sources.

OUTPUT FORMAT:
1. A concise, well-structured answer based ONLY on retrieved evidence.
2. A Sources section listing ONLY sources found in the tool results."""

    messages = [SystemMessage(content=system_prompt)]
    if searches:
        messages.append(SystemMessage(content=f"Already searched (do not repeat): {searches}"))
    messages.extend(state["messages"])

    response = research_model.invoke(messages)

    return {
        "messages": [response]
    }

# Tracks search history, source results, and detects whether valid evidence was found across steps
def update_searches(state: ResearchState):

    searches = state.get("searches_done", []).copy()
    sources = state.get("sources_used", []).copy()

    # Preserve any evidence found in earlier turns
    evidence_found = state.get("evidence_found", False)

    # Inspect tool responses in the current step to determine if valid evidence exists
    for message in reversed(state["messages"]):
        if message.type == "tool":
            content = str(message.content)
            # If tool returns content that does not start with NO_RESULTS, evidence was found
            if content and not content.startswith("NO_RESULTS:"):
                evidence_found = True
                if content not in sources:
                    sources.append(content)
        elif message.type == "ai":
            break

    # Track distinct search queries attempted by the researcher ai output
    for message in reversed(state["messages"]):
        if hasattr(message, "tool_calls") and message.tool_calls:
            for tool_call in message.tool_calls:
                if "topic" in tool_call["args"]:
                    topic = tool_call["args"]["topic"].lower()

                    if topic not in searches:
                        searches.append(topic)
            break

    return {
        "searches_done": searches,
        "sources_used": sources,
        "evidence_found": evidence_found,
    }
