from langgraph.graph import StateGraph, START, END
from states.state import AgentState
from agents.main_agent import agent, tool_node

# Routing after the main agent runs:
# If the agent requests a tool call (e.g., calculator or research), route to "tools".
# Otherwise, finish the graph and return the response.
def should_continue(state: AgentState):
    last_message = state["messages"][-1]

    if last_message.tool_calls:
        return "tools"

    return END

# Routing after tool execution:
# The research tool already returns a fully synthesized answer (or RESEARCH_FAILED:),
# so return directly to END without paying for a second main-agent pass-through LLM call.
# Other tools (e.g., calculator) return to "agent" to compose the final reply.
def should_continue_after_tools(state: AgentState):
    messages = state["messages"]
    last_message = messages[-1]

    if last_message.type == "tool" and getattr(last_message, "name", None) == "research":
        # Only short-circuit if research was the sole tool call in this turn
        if len(messages) >= 2 and getattr(messages[-2], "tool_calls", None) and len(messages[-2].tool_calls) == 1:
            return END
        if isinstance(last_message.content, str) and last_message.content.startswith("RESEARCH_FAILED:"):
            return END

    return "agent"

# Build the main StateGraph
graph_builder = StateGraph(AgentState)

# Add agent and tool nodes
graph_builder.add_node("agent", agent)
graph_builder.add_node("tools", tool_node)

# Connect START to the main agent node
graph_builder.add_edge(START, "agent")

# Add conditional routing from the agent
graph_builder.add_conditional_edges(
    "agent",
    should_continue
)

# Add conditional routing after tool execution
graph_builder.add_conditional_edges(
    "tools",
    should_continue_after_tools,
    {"agent": "agent", END: END}
)

# complete the graph/ create it
graph = graph_builder.compile()