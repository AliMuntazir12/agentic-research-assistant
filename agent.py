"""
Agentic Research Assistant
Implements: Reflection, Tool Use, Planning, Multi-Agent patterns
"""

import os
import json
import time
import datetime
from typing import Any
from anthropic import Anthropic

client = Anthropic()

# ─── Tool Definitions ────────────────────────────────────────────────────────

TOOLS = [
    {
        "name": "web_search",
        "description": "Search the web for current information on a topic.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"}
            },
            "required": ["query"]
        }
    },
    {
        "name": "save_to_file",
        "description": "Save content to a local file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string"},
                "content": {"type": "string"}
            },
            "required": ["filename", "content"]
        }
    },
    {
        "name": "read_file",
        "description": "Read content from a local file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string"}
            },
            "required": ["filename"]
        }
    },
    {
        "name": "summarize_text",
        "description": "Summarize a long piece of text into key points.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "max_points": {"type": "integer", "default": 5}
            },
            "required": ["text"]
        }
    }
]


# ─── Tool Executor ────────────────────────────────────────────────────────────

def execute_tool(name: str, inputs: dict) -> str:
    """Route tool calls to their implementations."""
    if name == "web_search":
        return mock_web_search(inputs["query"])
    elif name == "save_to_file":
        return save_file(inputs["filename"], inputs["content"])
    elif name == "read_file":
        return read_file(inputs["filename"])
    elif name == "summarize_text":
        return summarize(inputs["text"], inputs.get("max_points", 5))
    return f"Unknown tool: {name}"


def mock_web_search(query: str) -> str:
    """Simulated web search — replace with real API (SerpAPI, Tavily, etc.)"""
    results = {
        "generative ai": "Generative AI includes GANs, VAEs, and diffusion models used for data synthesis...",
        "agentic ai": "Agentic AI systems autonomously plan, reflect, and use tools to accomplish goals...",
        "llm evaluation": "LLMs are evaluated using BLEU, ROUGE, perplexity, and human preference scores...",
    }
    for key in results:
        if key in query.lower():
            return results[key]
    return f"Search results for '{query}': Found 10 relevant papers on the topic published in 2024-2025."


def save_file(filename: str, content: str) -> str:
    os.makedirs("outputs", exist_ok=True)
    path = os.path.join("outputs", filename)
    with open(path, "w") as f:
        f.write(content)
    return f"Saved to {path}"


def read_file(filename: str) -> str:
    try:
        with open(os.path.join("outputs", filename)) as f:
            return f.read()
    except FileNotFoundError:
        return f"File not found: {filename}"


def summarize(text: str, max_points: int) -> str:
    sentences = [s.strip() for s in text.split(".") if s.strip()]
    points = sentences[:max_points]
    return "\n".join(f"- {p}." for p in points)


# ─── Pattern 1: Reflection Agent ─────────────────────────────────────────────

def reflection_agent(task: str, max_iterations: int = 3) -> str:
    """
    Generates a response, then critiques and refines it.
    Design Pattern: Reflection
    """
    print(f"\n[Reflection Agent] Task: {task}")

    # Initial draft
    draft_response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        messages=[{"role": "user", "content": f"Complete this task:\n{task}"}]
    )
    draft = draft_response.content[0].text

    for i in range(max_iterations):
        # Critic pass
        critique_response = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=512,
            messages=[
                {"role": "user", "content": (
                    f"Original task: {task}\n\n"
                    f"Draft response:\n{draft}\n\n"
                    "Identify specific weaknesses. Be concise."
                )}
            ]
        )
        critique = critique_response.content[0].text
        print(f"  Iteration {i+1} critique: {critique[:80]}...")

        # Refinement pass
        refined_response = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=1024,
            messages=[
                {"role": "user", "content": (
                    f"Task: {task}\n\n"
                    f"Previous draft:\n{draft}\n\n"
                    f"Critique:\n{critique}\n\n"
                    "Write an improved version addressing all critique points."
                )}
            ]
        )
        draft = refined_response.content[0].text

    return draft


# ─── Pattern 2: Tool-Use Agent ────────────────────────────────────────────────

def tool_use_agent(task: str) -> str:
    """
    Autonomously selects and calls tools in an agentic loop.
    Design Pattern: Tool Use
    """
    print(f"\n[Tool-Use Agent] Task: {task}")
    messages = [{"role": "user", "content": task}]

    while True:
        response = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=1024,
            tools=TOOLS,
            messages=messages
        )

        # Append assistant turn
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            return next(
                (b.text for b in response.content if hasattr(b, "text")), ""
            )

        if response.stop_reason != "tool_use":
            break

        # Execute all tool calls
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"  Tool called: {block.name}({json.dumps(block.input)[:60]})")
                result = execute_tool(block.name, block.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result
                })

        messages.append({"role": "user", "content": tool_results})

    return "Agent loop ended unexpectedly."


# ─── Pattern 3: Planning Agent ────────────────────────────────────────────────

def planning_agent(goal: str) -> str:
    """
    Decomposes a goal into steps, executes each, then synthesizes.
    Design Pattern: Planning
    """
    print(f"\n[Planning Agent] Goal: {goal}")

    # Step 1: Generate plan
    plan_response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=512,
        messages=[{
            "role": "user",
            "content": (
                f"Break this goal into 3-5 concrete steps. "
                f"Return ONLY a JSON array of step strings.\n\nGoal: {goal}"
            )
        }]
    )
    raw = plan_response.content[0].text.strip()
    # Strip markdown fences if present
    raw = raw.replace("```json", "").replace("```", "").strip()
    steps = json.loads(raw)
    print(f"  Plan: {steps}")

    # Step 2: Execute each step
    results = []
    for i, step in enumerate(steps):
        print(f"  Executing step {i+1}: {step}")
        step_response = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=512,
            messages=[{"role": "user", "content": f"Execute this task:\n{step}"}]
        )
        results.append(step_response.content[0].text)
        time.sleep(0.5)  # Rate limit buffer

    # Step 3: Synthesize
    synthesis_response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": (
                f"Original goal: {goal}\n\n"
                f"Step results:\n{json.dumps(results, indent=2)}\n\n"
                "Synthesize a final comprehensive answer."
            )
        }]
    )
    return synthesis_response.content[0].text


# ─── Pattern 4: Multi-Agent System ───────────────────────────────────────────

def researcher_agent(topic: str) -> str:
    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=512,
        system="You are a research specialist. Provide factual, cited information.",
        messages=[{"role": "user", "content": f"Research this topic: {topic}"}]
    )
    return response.content[0].text


def writer_agent(research: str, topic: str) -> str:
    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=768,
        system="You are a technical writer. Write clear, structured content.",
        messages=[{
            "role": "user",
            "content": f"Write a structured summary on '{topic}' using this research:\n\n{research}"
        }]
    )
    return response.content[0].text


def critic_agent(content: str) -> str:
    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=256,
        system="You are a quality reviewer. Give a score 1-10 and list improvements.",
        messages=[{"role": "user", "content": f"Review this content:\n\n{content}"}]
    )
    return response.content[0].text


def orchestrator_agent(topic: str) -> dict[str, Any]:
    """
    Coordinates researcher → writer → critic pipeline.
    Design Pattern: Multi-Agent
    """
    print(f"\n[Orchestrator] Topic: {topic}")

    research = researcher_agent(topic)
    print("  Researcher done.")

    article = writer_agent(research, topic)
    print("  Writer done.")

    review = critic_agent(article)
    print("  Critic done.")

    return {
        "topic": topic,
        "research": research,
        "article": article,
        "review": review,
        "timestamp": datetime.datetime.now().isoformat()
    }


# ─── Main Demo ────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Agentic Research Assistant — Demo Run")
    print("=" * 60)

    topic = "Data Augmentation using Generative AI"

    # 1. Reflection
    refined = reflection_agent(
        f"Explain the key benefits of generative models for data augmentation in ML."
    )
    print(f"\n[Reflection Result]\n{refined[:300]}...")

    # 2. Tool Use
    tool_result = tool_use_agent(
        f"Search for recent advances in {topic} and save a summary to 'research_notes.txt'."
    )
    print(f"\n[Tool Use Result]\n{tool_result[:300]}...")

    # 3. Planning
    plan_result = planning_agent(
        f"Create a comprehensive overview of evaluation metrics for generative AI models."
    )
    print(f"\n[Planning Result]\n{plan_result[:300]}...")

    # 4. Multi-Agent
    multi_result = orchestrator_agent(topic)
    print(f"\n[Multi-Agent Review]\n{multi_result['review']}")

    # Save final output
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/final_report.json", "w") as f:
        json.dump(multi_result, f, indent=2)

    print("\n✓ Demo complete. Outputs saved to outputs/")


if __name__ == "__main__":
    main()
