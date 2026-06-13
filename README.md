# Agentic Research Assistant

A production-ready agentic AI application built with raw Python and the Anthropic API. Implements all four agentic design patterns from the DeepLearning.AI Agentic AI course.

## Design Patterns Implemented

| Pattern | Description | Module |
|---|---|---|
| Reflection | Agent critiques and refines its own outputs iteratively | `reflection_agent()` |
| Tool Use | Agent autonomously selects and invokes tools in a loop | `tool_use_agent()` |
| Planning | Agent decomposes goals into steps and executes them | `planning_agent()` |
| Multi-Agent | Specialized agents (researcher, writer, critic) orchestrated by a coordinator | `orchestrator_agent()` |

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
python src/agent.py
```

## Architecture

```
User Task
    │
    ▼
Orchestrator Agent
    ├── Researcher Agent  ──► Factual research
    ├── Writer Agent      ──► Structured article
    └── Critic Agent      ──► Quality review
```

The reflection loop runs up to 3 iterations, improving output quality each pass. Tool use follows the standard Anthropic agentic loop: call → execute → return results → repeat until `end_turn`.

## Outputs

Results are saved to `outputs/` as JSON and plain text files.
