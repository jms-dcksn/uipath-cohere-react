# LangGraph ReAct Agent with ChatCohere

A LangGraph ReAct (Reasoning + Acting) agent built from scratch that uses Cohere models via `ChatCohere` to generate reports on any topic. The agent can search the internet using Tavily and iteratively refine its responses through tool use.

## Overview

This agent implements a ReAct pattern using LangGraph, where the agent:
1. **Reasons** about the task using Cohere's language model
2. **Acts** by calling tools (internet search) when needed
3. **Observes** the tool results and continues reasoning
4. **Repeats** until it has enough information to generate a final report

The agent is built with:
- **LangGraph**: For building the agent graph and managing state
- **ChatCohere**: For accessing Cohere's language models
- **Tavily**: For internet search capabilities
- **UiPath CLI**: For deployment and execution

## Architecture

The agent graph consists of:
- **Agent Node**: Calls the Cohere model to reason and decide whether to use tools
- **Tools Node**: Executes tool calls (internet search) and returns results
- **Conditional Edges**: Routes between agent and tools based on whether tool calls are needed

```
START → agent → (has tool calls?) → tools → agent → (no tool calls?) → END
```

## Prerequisites

- Python 3.10 or higher
- [uv](https://github.com/astral-sh/uv) package manager
- UiPath CLI tools installed
- Cohere API key (set in environment variables)
- Tavily API key (set in environment variables)

## Setup

### 1. Install Dependencies

Install all project dependencies using `uv`:

```bash
uv sync
```

### 2. Environment Variables

Make sure to set the following environment variables:

```bash
export COHERE_API_KEY="your-cohere-api-key"
export TAVILY_API_KEY="your-tavily-api-key"
```

Or create a `.env` file in the project root:

```
COHERE_API_KEY=your-cohere-api-key
TAVILY_API_KEY=your-tavily-api-key
```

### 3. Authenticate with UiPath

Authenticate your CLI with UiPath:

```bash
uipath auth
```

Follow the prompts to complete authentication.

### 4. Initialize the Agent

Initialize the agent configuration:

```bash
uipath init
```

This sets up the necessary configuration files for your agent.

## Usage

### Running the Agent

Run the agent with an input file:

```bash
uipath run agent --file input.json
```

The `input.json` file should contain a `topic` field:

```json
{
    "topic": "UIPath agentic automation"
}
```

The agent will:
1. Receive the topic
2. Search the internet for relevant information
3. Generate a comprehensive report based on the search results
4. Return the final report

### Example Input

Create an `input.json` file:

```json
{
    "topic": "LangGraph ReAct agents"
}
```

## Deployment

### Pack the Agent

Package the agent for deployment:

```bash
uipath pack
```

This creates a distributable package of your agent.

### Publish the Agent

Publish the agent to UiPath:

```bash
uipath publish
```

This deploys your agent to the UiPath platform.

## Agent Details

### Tools

- **internet_search**: Searches the internet using Tavily for information about a given topic

### State Management

The agent uses LangGraph's state management with:
- **AgentState**: Contains the conversation messages and topic
- **GraphInput**: Accepts a topic string
- **GraphOutput**: Returns a report string

### Model Configuration

The agent uses `ChatCohere()` by default. You can customize the model by modifying the `llm` initialization in `main.py`:

```python
llm = ChatCohere(model="command-r-plus", temperature=0.7)
```





