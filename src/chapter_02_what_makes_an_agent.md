# Chapter 2: What Makes an Agent?

## What You'll Learn

- A precise, practical definition of AI agents — and why clearer definitions lead to better engineering decisions
- The agency spectrum: six levels from scripted automation to learning agents, with concrete examples at each level
- The four core properties of agency — autonomy, goal-directedness, adaptability, and persistence — and how they shape agent design
- How to distinguish agents from pipelines and orchestrators, and when each pattern is the right tool for the job
- A minimal working agent in Python that embodies every concept in this chapter

---

Ask five engineers what an AI agent is, and you'll get six definitions. One will tell you it's any LLM wrapped in a loop. Another will insist it requires persistent memory and multi-step planning. A third will say the term is meaningless hype — that every "agent" is just a fancy chatbot with tools bolted on. They're all partially right, and that's the problem. Without a clear definition, we can't build clear architectures, set clear expectations, or make clear engineering decisions. This chapter gives you that definition — not as an academic exercise, but as a practical tool for deciding what to build and how.

## 2.1 Defining the Indefinable: What Is an Agent?

The word "agent" is overloaded. In software engineering, an **agent** has long meant a program that acts on behalf of a user. In philosophy, it means an entity that takes action. In the multi-agent systems literature, it's a software entity with properties like autonomy, reactivity, and proactivity. In today's AI discourse, "agent" has become a buzzword applied to everything from a simple prompt template to an autonomous system that manages its own goals.

We need to be more precise. Here is the definition we'll use throughout this book:

> An **AI agent** is a system that **perceives** its environment, **reasons** about how to achieve goals, and **acts** upon the world to change it.

This definition has three essential components — the **Perception-Reasoning-Action (PRA) triad**:

- **Perception**: The agent receives information about the state of its environment. This could be a user message, an API response, a database query result, or the output of a tool it just called.
- **Reasoning**: The agent processes what it perceives and decides what to do next. This isn't just pattern matching — it involves evaluating options, considering constraints, and selecting actions that advance toward a goal.
- **Action**: The agent executes a decision that changes the state of the world. This could be calling an API, sending an email, writing code, or generating a response to the user.

Remove any one of these, and you no longer have an agent. A system that perceives and reasons but never acts is just an analyzer. A system that perceives and acts without reasoning is a **reflex** — a thermostat, not an agent. A system that reasons and acts without perception is operating blind.

This leads to a practical litmus test, **the three questions of agency**:

1. Does it **perceive** something about its environment?
2. Does it **make decisions** based on what it perceives?
3. Does it **take actions** that change the state of the world?

If the answer to all three is yes, you have an agent. If not, you have something else — and that's fine, as long as you build it with the right expectations.

**Why LLMs alone aren't agents.** A large language model sitting behind an API endpoint perceives text input and generates text output, but it doesn't act on the world. It doesn't call tools, maintain state across interactions, or pursue goals over multiple steps. It's a component — a powerful reasoning engine — but not an agent. The agent is the system that *wraps* the LLM: the code that feeds it observations, parses its decisions, executes its actions, and loops back with new observations.

**Why scripts alone aren't agents.** A shell script that backs up a database every night at 2 AM "acts" on the world, but it doesn't perceive or reason. It follows a deterministic sequence regardless of what it encounters. If the backup directory is full, the script fails. An agent would notice the error, reason about alternatives, and try a different approach.

> **Common Pitfall: Calling everything an "agent."** If it's a fixed sequence of API calls with no runtime decision-making, it's a pipeline. Using agent terminology for pipelines obscures real design decisions and sets wrong expectations. A pipeline with 50 steps is still a pipeline. An agent with 3 steps can still be an agent. The difference is *how decisions are made*, not *how many steps there are*.

## 2.2 The Agency Spectrum: From Automation to Autonomy

Agenthood isn't binary. It's a spectrum, and confusing the ends leads to bad architecture decisions. A system that looks up a record and returns it is not on the same level as a system that decomposes a complex goal, iterates on a plan, and adapts when things go wrong. We need a vocabulary for this range.

Here are **six levels of agency** that form a useful heuristic:

**Level 0: Scripted Automation.** Deterministic if-then rules with no reasoning. A CRON job. A Zapier workflow. A Python script that calls API A, then API B, then API C, in that order, always. These systems are useful and reliable, but they have zero agency. If anything deviates from the expected path, they fail.

```python
# Level 0: Scripted automation — no perception, no reasoning
def backup_database() -> None:
    """Fixed sequence. No decisions. Pure automation."""
    subprocess.run(["pg_dump", "mydb", "-f", "backup.sql"])
    subprocess.run(["aws", "s3", "cp", "backup.sql", "s3://backups/"])
    subprocess.run(["rm", "backup.sql"])
```

**Level 1: Retrieval-Augmented Generation (RAG).** The system receives a query, retrieves relevant context, and generates a response. There's perception (the query and retrieved documents) and action (the generated response), but the reasoning is single-shot. No multi-step planning. No tool use beyond retrieval. No adaptation if the retrieved context is incomplete.

```python
# Level 1: RAG — perceive query, retrieve, respond. No multi-step reasoning.
def rag_respond(query: str, vector_store: VectorStore) -> str:
    """Retrieve context, generate response. Single-turn."""
    context = vector_store.search(query, top_k=5)
    return llm.generate(f"Context: {context}\n\nQuestion: {query}")
```

**Level 2: Tool-Using Assistant.** The system can invoke tools, but it follows a relatively fixed plan. It perceives a request, selects a tool, calls it, and returns the result. ChatGPT with web browsing operates at this level. The system adapts its *tool selection* based on the query, but it doesn't replan or iterate. If the tool returns an error, its ability to recover is limited.

```python
# Level 2: Tool-using assistant — selects tools, limited adaptation
def tool_assistant(query: str, tools: dict[str, Tool]) -> str:
    """Select and call a tool based on the query."""
    tool_name = llm.select_tool(query, available_tools=list(tools.keys()))
    result = tools[tool_name].execute(query)
    return llm.generate(f"Tool result: {result}\nAnswer the question: {query}")
```

**Level 3: Reasoning Agent.** This is where real agency begins. The system interleaves thinking and acting in a loop — the **ReAct** pattern. It can adapt when tools fail, try alternative approaches, and reason about what to do next based on what it just observed. If the web search returns nothing, it tries a different query. If the API returns an error, it reasons about the error and adjusts.

```python
# Level 3: Reasoning agent — interleaved thinking and acting
def reason_and_act(goal: str, llm: LLM, tools: dict[str, Tool]) -> str:
    """Think, act, observe, repeat."""
    context = f"Goal: {goal}\n"
    for step in range(10):
        thought = llm.reason(context + "\nWhat should I do next?")
        action, args = llm.choose_action(thought, tools)
        if action == "FINISH":
            return args
        observation = tools[action].execute(args)
        context += f"\nThought: {thought}\nAction: {action}({args})\nObservation: {observation}"
    return "Max steps reached."
```

**Level 4: Planning Agent.** The system decomposes complex goals into subgoals, maintains state across steps, and can revise its plan when circumstances change. It doesn't just react to what it sees — it *plans* before acting, maintains a model of progress, and replans when needed. This is the level where agents become truly useful for complex, multi-step tasks like "research the competitive landscape for enterprise AI tools and write a summary report."

```python
# Level 4: Planning agent — decompose, plan, execute, replan
class PlanningAgent:
    def __init__(self, llm: LLM, tools: dict[str, Tool]):
        self.llm = llm
        self.tools = tools

    def run(self, goal: str) -> str:
        plan = self.llm.create_plan(goal)
        results: list[str] = []
        for step in plan:
            result = self.execute_step(step)
            results.append(result)
            if self.needs_replan(step, result):
                plan = self.llm.replan(goal, results, remaining=plan.remaining())
        return self.llm.synthesize(results, goal)
```

**Level 5: Learning Agent.** The system improves from experience. It reflects on its own actions, critiques its performance, and updates its behavior for future interactions. This might involve updating a memory store with lessons learned, adjusting its prompting strategy, or fine-tuning its tool selection. **Reflexion**-style agents that evaluate their own outputs and retry are at this level.

```python
# Level 5: Learning agent — reflects and improves
class LearningAgent:
    def __init__(self, llm: LLM, tools: dict[str, Tool], memory: Memory):
        self.llm = llm
        self.tools = tools
        self.memory = memory

    def run(self, goal: str, max_attempts: int = 3) -> str:
        for attempt in range(max_attempts):
            relevant_lessons = self.memory.retrieve(goal)
            result = self.execute_with_lessons(goal, relevant_lessons)
            critique = self.llm.critique(result, goal)
            if critique.is_acceptable():
                return result.output
            self.memory.store(lesson=critique.feedback, context=goal)
        return result.output  # Best effort after max attempts
```

The key insight: **higher agency levels are not universally better.** They trade predictability for flexibility, simplicity for capability, and debuggability for adaptability. A Level 0 script does exactly what you expect, every time. A Level 4 agent might surprise you — sometimes pleasantly, sometimes not.

> **Common Pitfall: Over-agenting.** This is the anti-pattern of using a Level 4 agent when Level 1 would suffice. If your task is predictable, well-defined, and doesn't require runtime adaptation, a simpler system will be more reliable, faster, cheaper, and easier to debug. Reach for higher agency levels only when the problem demands it.

**When to choose which level:**
- **Level 0** when: the task is deterministic, well-understood, and won't change
- **Level 1** when: you need contextual responses but no multi-step reasoning
- **Level 2** when: you need tool-calling but the tool selection is straightforward
- **Level 3** when: the task requires adaptation, error recovery, or iterative reasoning
- **Level 4** when: the task is complex, multi-step, and the path can't be fully specified in advance
- **Level 5** when: the task recurs and the agent should improve over time

## 2.3 Core Properties of Agency

The agency spectrum is a useful heuristic, but to make engineering decisions, we need to understand the properties that underpin it. Every agent exhibits four core properties, though to different degrees: **autonomy**, **goal-directedness**, **adaptability**, and **persistence**.

### Autonomy

**Autonomy** is the ability to operate without constant human direction. It's not about being fully independent — it's about the degree to which the agent can make decisions on its own.

Autonomy exists on a spectrum within the agency spectrum:
- **Supervised autonomy**: The agent acts, but a human approves every significant action. Think of a coding assistant that suggests changes but waits for your approval before applying them.
- **Semi-autonomous**: The agent handles routine decisions independently and escalates unusual or high-stakes situations to a human. A customer support agent that processes refunds under $50 but escalates larger amounts.
- **Fully autonomous**: The agent pursues its goal independently, executing actions without human intervention. A data pipeline agent that detects, diagnoses, and fixes issues at 3 AM.

More autonomy demands better **alignment** — confidence that the agent will pursue the right goals in the right way. A fully autonomous agent with poor alignment isn't impressive; it's dangerous.

### Goal-Directedness

**Goal-directedness** means the agent pursues objectives rather than merely reacting to stimuli. A spam filter reacts to email features and classifies. A goal-directed email agent understands that the goal is "keep the inbox organized" and takes multiple actions to achieve it.

Goal specification matters. How you express the goal affects the agent's behavior:
- **Natural language goals**: "Research the competitive landscape for AI coding tools." Flexible, but potentially ambiguous.
- **Explicit state targets**: "Reduce the number of unresolved support tickets to zero." Clearer, but requires understanding what "resolved" means.
- **Reward functions**: "Maximize customer satisfaction scores." Precise, but susceptible to Goodhart's law — the agent may find ways to game the metric.

Goal **decomposition** — breaking a complex goal into subgoals — is what separates Level 3+ agents from simpler systems. "Research the competitive landscape" decomposes into "identify competitors," "gather data on each," "compare features and pricing," and "synthesize findings." Each subgoal can be further decomposed into concrete actions.

### Adaptability

**Adaptability** is the capacity to handle unexpected situations, tool failures, and new information. This is what makes agents resilient and what distinguishes them from brittle scripts.

There are two kinds of adaptation:
- **Reactive adaptation**: Handling an immediate problem. An API returns an error, so the agent retries with different parameters or tries an alternative API. This is essential for Level 3+ agents.
- **Strategic adaptation**: Changing the plan. The agent discovers that its original approach won't work and pivots to a different strategy. This requires Level 4+ planning capability.

Brittle agents fail because every error path must be manually specified. Adaptable agents reason about errors and generate novel solutions. The difference is between a script that says `if error_code == 429: retry` and an agent that says, "I got a rate limit error. Let me wait 60 seconds and try a different approach."

### Persistence

**Persistence** is the ability to maintain state across interactions. An agent that can't remember what it did five minutes ago is just a stateless function with a loop around it.

Two kinds of persistence matter:
- **Working memory**: The current context. What has the agent done so far? What has it learned? What remains to be done? This is typically managed through the LLM's context window or a short-term scratchpad.
- **Long-term memory**: Learned patterns, user preferences, past experiences. This requires external storage — vector databases, relational databases, or file systems — and retrieval mechanisms that surface relevant information when needed.

Why does persistence matter? Because stateless "agents" — those that start fresh every turn — can't learn, can't recover gracefully from interruption, and can't maintain coherent multi-session interactions. They're just fancy prompts.

> **Common Pitfall: Ignoring state management from day one.** Agents that don't persist state can't learn, can't recover from interruption, and can't maintain coherent multi-session interactions. Designing memory and state management is not an afterthought — it's a core architectural decision that should be made early.

## 2.4 Agents vs. Pipelines vs. Orchestrators

With the agency spectrum and core properties in hand, let's make one more distinction that causes endless confusion: the difference between agents, pipelines, and orchestrators.

**Pipelines** are linear data flows with no branching and no feedback loops. Data goes in one end, passes through a sequence of processing stages, and comes out the other end. An ETL pipeline that extracts data, transforms it, and loads it into a warehouse is a pipeline. It's deterministic, predictable, and debuggable. When the input is well-defined and the transformation doesn't require judgment, pipelines are the right tool.

```python
# Pipeline: fixed sequence, no branching, no adaptation
def etl_pipeline(source: DataSource) -> DataFrame:
    raw = extract(source)           # Step 1: Extract
    cleaned = transform(raw)        # Step 2: Transform
    load(cleaned, destination)      # Step 3: Load
    return cleaned
```

**Orchestrators** are predefined workflows with conditional logic. They can branch based on conditions and retry on failure, but the workflow is determined at design time, not runtime. A Zapier automation that routes emails based on subject line, or a CI/CD pipeline that runs different test suites based on which files changed — these are orchestrators. They handle more complexity than pipelines, but they can't adapt beyond their programmed branches.

```python
# Orchestrator: predefined workflow with conditionals
def order_workflow(order: Order) -> Result:
    if order.total > 1000:
        result = manual_review(order)    # Branch: high-value
    else:
        result = auto_process(order)      # Branch: standard
    if result.failed:
        notify_team(result.error)          # Branch: failure
    return result
```

**Agents** make dynamic decisions based on runtime observations. The path through the system isn't predetermined — it emerges from the agent's reasoning about its goals and the current state of the world. A research agent that plans which sources to search, adapts when a source is unavailable, and shifts strategy when initial findings suggest a different angle — that's an agent.

**When to use which:**
- Use a **pipeline** when: the transformation is fixed, the steps are deterministic, and there's no need for runtime judgment
- Use an **orchestrator** when: the workflow is known but has meaningful conditional branches
- Use an **agent** when: the path cannot be fully specified in advance and runtime reasoning is required

The reality of production systems is that most are **hybrids**. An agent might use pipelines internally (for well-defined subtasks) and be orchestrated by a higher-level workflow (for predictable scaffolding). The key is matching each component to its appropriate level of agency.

## 2.5 Anatomy of an Agent: A Minimal Working Example

Let's bring everything together with a minimal Python agent that exhibits all four properties of agency. This isn't a toy — it's a stripped-down version of the patterns you'll build throughout this book.

```python
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class Action:
    """An action the agent can take."""
    name: str
    args: dict[str, str]

@dataclass
class Observation:
    """Something the agent perceives."""
    content: str
    source: str

class MinimalAgent:
    """A minimal agent that perceives, reasons, and acts."""

    def __init__(
        self,
        llm: LLM,
        tools: dict[str, Tool],
        max_steps: int = 10,
    ):
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps           # Persistence: configured limits
        self.memory: list[str] = []           # Persistence: conversation history

    def run(self, goal: str) -> str:
        """Execute the agent loop: perceive, think, act."""
        context = f"Goal: {goal}\n"

        for step in range(self.max_steps):      # Goal-directed: pursuing the goal
            # REASON: Decide what to do next
            thought = self.llm.reason(context)
            action, args = self.llm.choose_action(thought, self.tools)

            # Check: has the agent achieved its goal?
            if action == "FINISH":
                self.memory.append(f"Completed: {args}")  # Persistence: record
                return args

            # ACT: Execute the chosen tool
            if action in self.tools:
                observation = self.tools[action].execute(args)  # Action!
            else:
                # ADAPT: Handle unknown tool gracefully
                observation = f"Error: Unknown tool '{action}'. Available: {list(self.tools.keys())}"

            # PERCEIVE: Incorporate the observation
            context += f"\nThought: {thought}\nAction: {action}({args})\nObservation: {observation}"
            self.memory.append(observation)     # Persistence: accumulate

        return "Max steps reached without completing the goal."
```

This `MinimalAgent` is a Level 3 reasoning agent. It perceives (takes in observations), reasons (uses the LLM to decide), acts (calls tools), and exhibits adaptability (handles unknown tools), goal-directedness (pursues the goal until FINISH or max steps), autonomy (doesn't require human input during the loop), and persistence (maintains memory across steps).

It's also recognizably simple — and that's the point. Every agent you'll build in this book, no matter how sophisticated, is built on this same perceive-reason-act loop. The chapters ahead add complexity: better reasoning strategies, richer memory, more sophisticated planning, multi-agent coordination. But the core loop remains.

---

### Try This

1. **Agency Audit.** Take three "AI agent" products you've read about. For each, identify where it falls on the agency spectrum. What perception capabilities does it have? What actions can it take? Is it truly adaptive, or does it just have more branches in its decision tree? You'll often find that products marketed as "autonomous agents" are Level 2 at best.

2. **Build the Minimal Agent.** Using the code example above, implement `MinimalAgent` with a real LLM API. Give it a goal like "Find the current population of Tokyo" with a web search tool. Watch its thought-action-observation loop. Then break the web search tool and observe: does it adapt? What happens?

3. **Pipeline-to-Agent Refactor.** Take a pipeline you've previously built (even a simple script). Identify one failure mode that requires manual intervention. Redesign that segment as an agent loop with error recovery. Compare the two versions: what did you gain in robustness, and what did you sacrifice in simplicity?

4. **The Litmus Test.** For each of the following, answer the three agency questions (perceive, reason, act): (a) a spam filter, (b) a Roomba, (c) ChatGPT with browsing, (d) a CRON job that backs up a database. Which are agents, and what level of the spectrum do they occupy?

---

## Key Takeaways

- **An AI agent perceives, reasons, and acts.** The PRA triad is the minimal definition. Remove any component, and you have something else — a tool, a script, or a chatbot.
- **Agency is a spectrum, not a binary.** Level 0 (scripted automation) through Level 5 (learning agent) gives you a vocabulary for matching your architecture to your problem. More agency is not always better.
- **Four properties define agency: autonomy, goal-directedness, adaptability, and persistence.** Understanding these properties helps you decide what to build and what trade-offs to make.
- **Agents, pipelines, and orchestrators are different patterns for different problems.** Use a pipeline for fixed transformations, an orchestrator for known workflows, and an agent for dynamic decision-making. Most production systems combine all three.
- **Start with the simplest level that solves your problem.** You can always add agency later, but over-agenting early leads to systems that are hard to debug, expensive to run, and unpredictable in production.