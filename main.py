from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import START, StateGraph, END
from pydantic import BaseModel
from langchain_cohere import ChatCohere
import json
from typing import (
    Annotated,
    Sequence,
    TypedDict,
)
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from langchain_core.messages import ToolMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from tavily import TavilyClient


@tool
def internet_search(topic: str) -> str:
    """Search the internet for information about the given topic."""
    tavily_client = TavilyClient()
    response = tavily_client.search(topic)
    # Convert response to a string format that the model can understand
    if hasattr(response, 'results'):
        # If response has results attribute, extract and format them
        results = response.results if response.results else []
        return json.dumps([{"title": r.get("title", ""), "url": r.get("url", ""), "content": r.get("content", "")} for r in results], indent=2)
    else:
        # Otherwise, try to convert to string
        return str(response)


class AgentState(TypedDict):
    """The state of the agent."""
    messages: Annotated[Sequence[BaseMessage], add_messages]
    topic: str

class GraphInput(BaseModel):
    topic: str

class GraphOutput(BaseModel):
    report: str

llm = ChatCohere()
tools = [internet_search]
tools_by_name = {tool.name: tool for tool in tools}


model = llm.bind_tools(tools)

# Define tool node
def tool_node(state: AgentState):
    outputs = []
    for tool_call in state["messages"][-1].tool_calls:
        tool_result = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
        # tool_result is already a string from the tool function
        outputs.append(
            ToolMessage(
                content=tool_result if isinstance(tool_result, str) else json.dumps(tool_result),
                name=tool_call["name"],
                tool_call_id=tool_call["id"],
            )
        )
    return {"messages": outputs}

def call_model(state: AgentState, config: RunnableConfig):
    # Always prepend system and user prompts to provide context
    # This ensures the model sees the original task and system instructions in every call
    system_prompt = SystemMessage(content="You are a report generator. Please provide a brief report based on the given topic.")
    user_prompt = HumanMessage(content=state["topic"])
    
    messages = [system_prompt, user_prompt] + list(state.get("messages", []))
    
    response = model.invoke(messages, config)
    return {"messages": [response]}

def should_continue(state: AgentState):
    messages = state.get("messages", [])
    if not messages:
        return "end"
    last_message = messages[-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "continue"
    else:
        return "end"



builder = StateGraph(state_schema=AgentState, input_schema=GraphInput, output_schema=GraphOutput)

builder.add_node("agent", call_model)
builder.add_node("tools", tool_node)

builder.add_edge(START, "agent")

builder.add_conditional_edges(
    "agent",
    should_continue,
    {
        "continue": "tools",
        "end": END,
    }
)

builder.add_edge("tools", "agent")


graph = builder.compile()
