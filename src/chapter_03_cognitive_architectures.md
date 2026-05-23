# Chapter 3: Cognitive Architectures

## What You'll Learn

- The perception-thought-action (PTA) loop as the fundamental unit of agent cognition — and why every agent, from a thermostat to a research assistant, runs on it
- Three architectural paradigms — reactive, deliberative, and hybrid — and when each is the right choice
- The BDI (Belief-Desire-Intention) model and how it maps to modern LLM-based agent systems
- A decision framework for choosing the right architecture based on your task's latency, cost, complexity, and error tolerance requirements

---

Every agent, whether it's a thermostat or a research assistant, runs on the same fundamental cycle: perceive the world, think about what to do, and act on that decision. This **perception-thought-action (PTA) loop** is the heartbeat of agent cognition. But *how* an agent thinks — whether it reacts instantly to stimuli, deliberates over possible futures, or blends both approaches — is what separates a spam filter from a strategic planner.

This chapter introduces the three major cognitive architectures that define how agents think: reactive systems that respond instinctively, deliberative systems that plan before they act, and hybrid systems that know when to do each. These aren't abstract taxonomies — they're engineering decisions you'll make every time you build an agent, and choosing the wrong one means building the wrong system.

## 3.1 The Perception-Thought-Action Loop

Before we differentiate architectures, let's understand what they share. Every agent architecture implements the PTA loop. The differences lie in how much time the agent spends in the "thought" phase, whether it maintains an internal model, and whether it plans ahead.

The PTA loop has three phases:

**Perception**: The agent gathers information about its environment. For an LLM-based agent, this means receiving user input, reading tool outputs, querying a database, or retrieving documents from a vector store. Perception is the agent's window into the world. What it can perceive determines what it can reason about.

**Thought**: The agent processes what it perceives and decides what to do. This might be a fast classification (reactive), a multi-step reasoning chain (deliberative), or something in between (hybrid). The thought phase is where the LLM earns its keep — transforming raw observations into actionable decisions.

**Action**: The agent executes a decision that changes the state of the world. Calling an API, sending a message, writing code, updating a database — these are actions. An action without perception is blind. An action without thought is reckless. An action without either is a bug.

Let's trace one complete cycle for a research agent tasked with analyzing competitive dynamics in the AI coding tools market:

1. **Perception**: The agent receives the goal "Analyze the competitive landscape for AI coding tools" and observes that it has access to a web search tool and a document store.
2. **Thought**: "I need to identify the major players, gather data on each, and compare features. Let me start by searching for the top AI coding tools in 2025."
3. **Action**: `web_search("top AI coding tools 2025 market share")`
4. **Perception**: The search returns results mentioning Cursor, GitHub Copilot, Codeium, and Tabnine, along with market data.
5. **Thought**: "Good. I have four major players. Now I need feature comparisons. Let me search for a detailed comparison article."
6. **Action**: `web_search("Cursor vs GitHub Copilot vs Codeium feature comparison 2025")`
7. **Perception**: The comparison article loads with feature matrices, pricing, and user reviews.
8. **Thought**: "I have enough data to synthesize a competitive analysis. Let me compose the report."
9. **Action**: `generate_report(findings)`

Each iteration of the loop builds on the last. The observation from one action becomes the perception for the next thought. This iterative structure is what makes agents powerful — they can adapt, course-correct, and gather information incrementally.

Here's the PTA loop expressed as code, the pattern that underlies every agent in this book:

```python
from dataclasses import dataclass
from typing import Optional

@dataclass
class AgentContext:
    """Mutable context carried through the agent loop."""
    goal: str
    observations: list[str]
    thoughts: list[str]
    actions: list[str]

def agent_loop(
    agent: Agent,
    goal: str,
    env: Environment,
    max_steps: int = 20,
) -> AgentResult:
    """The fundamental PTA loop: perceive, think, act."""
    context = AgentContext(goal=goal, observations=[], thoughts=[], actions=[])

    for step in range(max_steps):
        # PERCEIVE: Gather information from the environment
        perception = env.observe(context)
        context.observations.append(perception.content)

        # THINK: Reason about what to do next
        thought = agent.think(context, perception)
        context.thoughts.append(thought.reasoning)

        # Check: Has the agent achieved its goal?
        if thought.is_complete:
            return agent.finalize(thought)

        # ACT: Execute the chosen action
        action = agent.decide(thought)
        context.actions.append(f"{action.name}({action.args})")
        result = env.execute(action)

        # The result feeds back into perception on the next iteration
        context.observations.append(result.output)

    return AgentResult(status="max_steps_exceeded", context=context)
```

**Why the loop matters.** You might wonder: why not just pass everything to the LLM in one big prompt? Three reasons. First, **you often don't know in advance what information you need.** The agent discovers what to search for by reasoning about what it already knows. Second, **the world changes between steps.** An API might return different results, a database might be updated, a web page might have changed. The loop lets the agent adapt. Third, **errors happen, and the loop provides recovery.** A single-pass system has no recovery mechanism. A loop lets the agent observe the error, reason about it, and try a different approach.

**Why the loop must terminate.** An agent that can always keep thinking can loop forever. Every PTA loop needs halting conditions: goal satisfaction checks, maximum step limits, timeouts, or detection of repeated states. We'll cover halting strategies in detail later, but the principle is important now: **unbounded loops are bugs, not features.**

The PTA loop connects directly to the **ReAct** pattern you'll encounter throughout this book. In ReAct, the loop produces a **Thought-Action-Observation (TAO) trace** — a record of what the agent thought, what it did, and what it observed. This trace is both the execution log (for debugging) and the context (for the next reasoning step).

## 3.2 Reactive Architectures

A **reactive architecture** responds directly to stimuli without explicit internal planning. The pattern is simple:

```
Stimulus → Response
```

There is no deliberation, no planning, no internal world model. The agent perceives an input, maps it to an action, and executes. This is the thermostat model: sense temperature, turn heater on or off. It's effective when the mapping from perception to action is clear, fast, and doesn't require multi-step reasoning.

Reactive agents work well when:
- **Response speed matters more than optimality.** Real-time systems, content moderation, intent routing — these need answers in milliseconds, not seconds.
- **The action space is small and well-defined.** When there are only a few possible actions, the mapping from perception to action is straightforward.
- **Ambiguity is low.** If the stimulus clearly determines the response, there's no need for deliberation.

Modern LLM-based reactive agents don't look like the simple reflex agents of classical AI. They use language models for classification, but the architecture is still reactive:

```python
class ReactiveAgent:
    """A reactive agent that maps inputs to actions via fast classification."""

    def __init__(self, llm: LLM, action_map: dict[str, Action]):
        self.llm = llm
        self.action_map = action_map

    def act(self, user_input: str) -> Action:
        """Classify the input and select the corresponding action."""
        intent = self.llm.classify(
            input=user_input,
            labels=list(self.action_map.keys()),
        )
        return self.action_map[intent]
```

Consider a customer support router:

```python
# Define the reactive routing agent
router = ReactiveAgent(
    llm=LLM(),
    action_map={
        "billing": Action(name="transfer_to_billing", args={}),
        "technical": Action(name="transfer_to_tech_support", args={}),
        "general": Action(name="answer_from_faq", args={}),
        "escalate": Action(name="escalate_to_human", args={}),
    },
)

# Single-turn: perceive intent, route immediately
response = router.act("I was charged twice for my subscription")
# → transfers to billing
```

This is Level 0–1 on the agency spectrum. It's useful, fast, and predictable. It's also limited in ways that matter:

**Limitations of reactive architectures:**

- **No multi-step goals.** A reactive agent can't plan a sequence of actions. It can route a support ticket, but it can't "resolve the customer's issue" if that requires multiple steps.
- **No error recovery by replanning.** If an action fails, a reactive agent can't step back, reason about why, and try a different approach. It can have a fallback (transfer to human), but it can't *strategize*.
- **No decomposition of complex tasks.** Ask a reactive agent to "research the competitive landscape" and it will fail. Not because it can't search the web, but because it can't plan the sequence of searches, syntheses, and evaluations that the task requires.

> **Common Pitfall: Starting with the most complex architecture.** If your task can be solved reactively, use a reactive architecture. You can always add deliberative layers later, but you can't easily simplify an over-engineered system. The reactive agent that routes 90% of support tickets correctly is more valuable than the deliberative agent that routes 92% at 10x the cost and latency.

## 3.3 Deliberative Architectures

A **deliberative architecture** maintains an internal model of the world and reasons about future states before acting. The pattern is:

```
Sense → Plan → Act
```

Instead of reacting immediately, a deliberative agent first constructs a plan — a sequence of actions expected to achieve its goal — and then executes that plan. If conditions change, it can replan.

The key concepts of deliberative architectures:

- **World model**: The agent's representation of the current state of its environment. For LLM agents, this is typically a combination of the context window, retrieved memories, and structured state objects.
- **Plan space**: The set of possible action sequences the agent considers. A planning agent might generate multiple candidate plans, evaluate them, and select the best one.
- **Plan evaluation**: Comparing candidate plans against goals and constraints. Is this plan likely to succeed? Is it efficient? Does it violate any constraints?
- **Plan execution**: Carrying out the selected plan while monitoring for deviations. If the world changes or a step fails, the agent must decide whether to continue or replan.

Here's a deliberative agent that separates planning from execution:

```python
class DeliberativeAgent:
    """An agent that plans before it acts, then monitors execution."""

    def __init__(self, llm: LLM, tools: dict[str, Tool], max_steps: int = 20):
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps

    def run(self, goal: str, env: Environment) -> str:
        """Plan, then execute the plan with replanning on deviation."""
        # Phase 1: Plan
        world_state = env.get_state()
        plan = self.llm.create_plan(goal, world_state)

        # Phase 2: Execute with monitoring
        completed_steps: list[StepResult] = []
        while plan.has_remaining_steps():
            step = plan.next_step()

            # Execute the current step
            result = self.executor.run_step(step, env)
            completed_steps.append(result)

            # Check: did the world change in a way that invalidates the plan?
            if env.state_changed_since(world_state):
                world_state = env.get_state()
                # REPLAN: Adjust the plan based on new information
                plan = self.llm.replan(
                    goal=goal,
                    current_state=world_state,
                    completed=completed_steps,
                    remaining=plan.remaining_steps(),
                )

        return self.llm.synthesize(completed_steps, goal)
```

Deliberative architectures are essential when:
- **The task is complex and multi-step.** Research, planning, analysis — tasks that require coordinating multiple actions over time demand a planning approach.
- **The cost of wrong actions is high.** If an agent is modifying production databases, sending emails to customers, or executing financial trades, you want it to plan before it acts.
- **Explainability matters.** Plans can be inspected, reviewed, and approved before execution. This is valuable in high-stakes domains where human oversight is required.
- **The path to the goal isn't obvious.** When there are many possible approaches and the agent needs to reason about which is best, deliberation is necessary.

**Modern LLM deliberative patterns:**

The **Plan-and-Execute** pattern (which we'll implement in detail in Chapter 9) separates planning from execution entirely. The planner generates a full plan upfront, and the executor carries it out step by step. This makes the agent's behavior predictable and inspectable — you can review the plan before it's executed.

**Tree-of-Thought** extends deliberation by exploring multiple reasoning paths in parallel. Instead of committing to a single plan, the agent generates several candidate plans, evaluates each, and selects the best. This is particularly useful when the solution space is large and the best path isn't obvious.

**Reflexion** adds a self-critique loop to deliberation. The agent generates a plan, executes it, evaluates the result, and then revises the plan based on what went wrong. This is the beginning of Level 5 agency — learning from experience.

**Limitations of deliberative architectures:**

- **Slower.** Planning takes time and tokens. A reactive agent responds in one LLM call. A deliberative agent might need several calls just to generate the plan, then more for execution.
- **More expensive.** More LLM calls mean higher API costs and more compute.
- **Risk of over-planning.** Some agents spend more time planning than acting. In fast-changing environments, a perfect plan that takes five minutes to generate is worse than a good-enough plan generated in five seconds.
- **Brittle if the world changes faster than the plan.** A deliberative agent that constantly replans may never finish. The replanning loop needs termination conditions just like the PTA loop.

## 3.4 Hybrid Architectures

Pure reactive agents are fast but can't plan. Pure deliberative agents can plan but are slow and may over-think. Production agents need the best of both: quick responses for routine situations and deliberate planning for complex tasks.

**Hybrid architectures** combine reactive and deliberative subsystems. The reactive subsystem handles fast, routine, well-defined tasks. The deliberative subsystem handles slow, complex, ambiguous tasks. The challenge isn't building either subsystem — it's **orchestrating** them.

### The BDI Model: Belief-Desire-Intention

The most influential framework for hybrid agents comes not from the LLM era but from classical multi-agent systems research: the **BDI (Belief-Desire-Intention) model**, proposed by Rao and Georgeff in 1995. Despite being three decades old, BDI maps remarkably well to modern LLM-based agents.

The three components:

- **Beliefs**: What the agent knows about the world. For LLM agents, beliefs are the context window, retrieved memories, and conversation history. Beliefs are updated by perception — when the agent observes something new, its beliefs change.
- **Desires**: The agent's goals — what it wants to achieve. In LLM agents, desires come from the user's prompt, the system instructions, and any explicit goal specifications. Desires can conflict (a user wants both thoroughness and speed), and the agent must prioritize.
- **Intentions**: The agent's committed plans — what it has decided to do. An intention is a desire that the agent has chosen to pursue, along with a plan for achieving it. Intentions persist until completed or explicitly abandoned.

How BDI maps to modern LLM agents:

| BDI Component | Modern LLM Agent Equivalent |
|---|---|
| Beliefs | Context window + memory retrieval + tool outputs |
| Desires | System prompt goals + user instructions |
| Intentions | Current plan + committed action sequence |

Here's a BDI agent implemented in Python:

```python
from dataclasses import dataclass, field

@dataclass
class Belief:
    """Something the agent believes about the world."""
    content: str
    source: str
    confidence: float

class BeliefBase:
    """Maintains the agent's beliefs about the world."""
    def __init__(self) -> None:
        self.beliefs: list[Belief] = []

    def update(self, observation: Observation) -> None:
        """Add or revise beliefs based on new observations."""
        self.beliefs.append(Belief(
            content=observation.content,
            source=observation.source,
            confidence=observation.confidence,
        ))

    def summarize(self) -> str:
        """Return a summary of current beliefs for the LLM."""
        return "\n".join(f"- {b.content} (from {b.source})" for b in self.beliefs[-10:])

class GoalStack:
    """Maintains the agent's desires (goals), prioritized."""
    def __init__(self) -> None:
        self.goals: list[str] = []

    def push(self, goal: str) -> None:
        self.goals.append(goal)

    def current(self) -> str:
        return self.goals[-1] if self.goals else ""

class PlanQueue:
    """Maintains the agent's intentions (committed plans)."""
    def __init__(self) -> None:
        self.steps: list[str] = []
        self.current_index: int = 0

    def set_plan(self, steps: list[str]) -> None:
        self.steps = steps
        self.current_index = 0

    def next_step(self) -> Optional[str]:
        if self.current_index < len(self.steps):
            step = self.steps[self.current_index]
            self.current_index += 1
            return step
        return None

    def has_remaining(self) -> bool:
        return self.current_index < len(self.steps)

class BDIAgent:
    """A hybrid agent combining reactive and deliberative subsystems."""

    def __init__(self, llm: LLM, tools: dict[str, Tool]):
        self.llm = llm
        self.tools = tools
        self.beliefs = BeliefBase()
        self.desires = GoalStack()
        self.intentions = PlanQueue()
        self.reactive = ReactiveSubsystem(llm, tools)
        self.deliberative = DeliberativeSubsystem(llm, tools)

    def step(self, observation: Observation) -> Action:
        """One step of the BDI agent loop."""
        # Update beliefs based on new observation
        self.beliefs.update(observation)

        # Check: can the reactive subsystem handle this quickly?
        if self.reactive.can_handle(observation, self.beliefs):
            return self.reactive.respond(observation)  # Fast path

        # Deliberative path: plan or continue existing plan
        if not self.intentions.has_remaining():
            # No current plan — create one
            plan_steps = self.deliberative.plan(
                goal=self.desires.current(),
                beliefs=self.beliefs.summarize(),
            )
            self.intentions.set_plan(plan_steps)

        # Execute the next step of the plan
        return self.intentions.next_step()
```

### The Fast Brain / Slow Brain Pattern

Daniel Kahneman's **System 1 / System 2** framework from *Thinking, Fast and Slow* provides a useful analogy for hybrid agents:

- **The fast brain (System 1 / reactive)**: Handles routine tasks quickly and automatically. In LLM agents, this is pattern-matching, simple classifications, formatting responses, applying guardrails, and executing well-practiced tool calls. It's fast, cheap, and reliable for the tasks it knows.

- **The slow brain (System 2 / deliberative)**: Handles complex tasks that require reasoning, planning, and evaluation. In LLM agents, this is multi-step reasoning, planning, evaluating alternatives, recovering from errors, and handling novel situations. It's slower, more expensive, and more capable.

The key insight: most production agent interactions should use the fast brain. The slow brain engages only when needed — when the task is complex, when an error occurs, or when the stakes are high. This isn't just an efficiency optimization; it's a reliability strategy. The fast brain is more predictable (it's doing well-defined tasks). The slow brain is more capable but less predictable.

### Modern Hybrid Patterns

Several architecture patterns you'll encounter in later chapters are hybrid in practice:

**ReAct (Reasoning + Acting)** interleaves reactive tool calls with deliberative reasoning steps. The agent doesn't plan everything upfront — it thinks one step ahead, acts, observes, and then thinks again. This is hybrid because each individual step is reactive (respond to the current observation), but the overall trajectory is goal-directed (the agent is pursuing a goal across multiple steps). We'll implement ReAct in detail in Chapter 8.

**Planner-Executor** separates planning from execution. The planner (deliberative) generates a plan, and the executor (reactive) carries it out step by step. If the executor encounters a problem, it can call the planner to replan. This pattern gives you the benefits of both: deliberate planning when it's needed, fast execution when it's not. We'll implement this in Chapter 9.

**Supervisor-Worker** assigns a supervisory agent (deliberative) to manage one or more worker agents (reactive). The supervisor plans the overall approach, assigns subtasks to workers, and synthesizes results. Workers focus on executing specific subtasks quickly. We'll implement multi-agent patterns in Chapter 10.

> **Common Pitfall: Treating hybrid architectures as "just concatenating" reactive and deliberative code.** The challenge of hybrid architectures is orchestration — deciding when to use which subsystem. Without clear handoff rules, you get the worst of both worlds: the latency of deliberative with the brittleness of reactive. The BDI model provides these rules: beliefs update from all observations, the reactive system handles what it can, and the deliberative system plans when it must.

## 3.5 Architecture Selection: A Decision Framework

You've seen the three architectures. Now, how do you choose? Here's a decision framework based on five factors:

**Latency requirements.** How fast does the agent need to respond?
- Sub-second: Reactive. No time for planning.
- Seconds: Hybrid (reactive for common cases, deliberative for complex ones).
- Minutes or more: Deliberative. Planning time is acceptable.

**Cost budget (token usage).** How much can each interaction cost?
- Tight budget: Reactive (1–2 LLM calls per interaction).
- Moderate budget: Hybrid (variable calls, fast path is cheap).
- Generous budget: Deliberative (multiple calls for planning and execution).

**Error tolerance.** How bad is it when the agent makes a mistake?
- Low tolerance (irreversible actions): Deliberative. Plan carefully, verify plans, get human approval.
- Medium tolerance: Hybrid. Use deliberative planning for high-stakes decisions, reactive for routine ones.
- High tolerance (easy to undo): Reactive. Speed and simplicity matter more than perfection.

**Explainability needs.** Do you need to understand *why* the agent did what it did?
- Must explain: Deliberative. Plans are inspectable.
- Nice to have: Hybrid. The fast brain can't explain much, but the slow brain can.
- Not needed: Reactive. Faster and simpler.

**Task complexity.** How many steps and decisions does the task require?
- Single decision: Reactive.
- 2–5 decisions with clear branching: Hybrid (reactive for most, deliberative for key decisions).
- 5+ decisions with interdependencies: Deliberative.

Here's a summary comparison:

| Factor | Reactive | Deliberative | Hybrid |
|---|---|---|---|
| **Latency** | Fast (< 1s) | Slow (seconds–minutes) | Variable (fast path < 1s) |
| **Cost** | Low (1–2 calls) | High (5–20+ calls) | Medium (variable) |
| **Explainability** | Low | High (inspectable plans) | Medium |
| **Adaptability** | Low (fixed mappings) | High (replanning) | High (replanning when needed) |
| **Best for** | Routing, classification, simple actions | Complex goals, high-stakes decisions | Most production agents |

**The practical recommendation: start reactive, add deliberation when needed.** Most production agents should be hybrid by default. Route common, well-defined cases through the fast path. Escalate complex, novel, or high-stakes cases to the deliberative path. This gives you the speed and predictability of reactive for routine tasks and the capability of deliberative for the hard problems.

This progression — from reactive to hybrid — mirrors the maturity path of most agent systems in production. You start with a reactive router that handles 80% of cases. You add a deliberative subsystem for the 20% that need planning. Over time, you refine both: the reactive system handles more cases as patterns emerge, and the deliberative system handles truly novel situations.

Chapters 8 through 11 will dive deep into specific architecture patterns — ReAct, Plan-and-Execute, Multi-Agent, and Human-in-the-Loop — with full implementations. But the framework from this chapter should guide your choice: match the architecture to the task, start simple, and add complexity only when the problem demands it.

---

### Try This

1. **Trace the PTA Loop.** Pick a real-world task: "Book a flight to Tokyo for next Monday under $800." Write out 5 iterations of the PTA loop on paper. For each iteration, document: What does the agent perceive? What does it think? What action does it take? Where does the loop naturally terminate? What would cause it to loop forever? This exercise builds intuition for how agents actually operate.

2. **Build All Three Architectures.** Using a simple LLM API, implement reactive, deliberative, and hybrid versions of a task router that handles user queries like "What's the weather?", "Compare flights to Tokyo", and "Help me plan a trip." Give each the same set of 10 queries. Measure: (a) accuracy, (b) average latency, (c) average token cost. What tasks does each architecture handle best?

3. **BDI Mapping Exercise.** Take the Generative Agents paper (Park et al., 2023) and map its architecture to BDI. What are the "beliefs"? (Observation records, relationship summaries.) What are the "desires"? (Daily schedules, social goals.) What are the "intentions"? (The current plan for the day.) This builds intuition for how decades-old formalisms map to modern systems.

4. **Halting Condition Design.** Write a function that determines when an agent should stop:
    ```python
    def should_halt(context: AgentContext) -> bool:
        """Determine whether the agent loop should terminate."""
        # Implement at least three of:
        # (a) goal achieved — the LLM signals completion
        # (b) max steps reached — prevent infinite loops
        # (c) confidence threshold — the agent is sufficiently certain
        # (d) timeout — elapsed time exceeds budget
        # (e) repeated state detection — the agent is stuck in a loop
        ...
    ```
    Test your halting conditions against a simple agent loop. What happens when the agent is 95% confident but wrong? What happens when it keeps repeating the same action?

5. **Architecture Mismatch Detector.** Describe a real task you've encountered at work or personally. Classify it as reactive-appropriate, deliberative-appropriate, or hybrid-appropriate using the decision framework above. Then describe what goes wrong if you choose the *wrong* architecture. What fails if you use reactive for a task that needs planning? What's wasted if you use deliberative for a simple classification?

---

## Key Takeaways

- **Every agent runs on the perception-thought-action loop.** The PTA loop is the fundamental unit of agent cognition. Architectures differ in how much time they spend in the "thought" phase and whether they maintain an internal world model.
- **Reactive architectures are fast but limited.** They map stimuli to responses without planning. Use them for routing, classification, and simple actions where speed matters more than strategy.
- **Deliberative architectures plan before they act.** They maintain world models, generate plans, and can replan when conditions change. Use them for complex, multi-step, high-stakes tasks where explainability and careful reasoning matter.
- **Hybrid architectures combine fast and slow thinking.** The BDI model (Belief-Desire-Intention) provides a framework for orchestrating reactive and deliberative subsystems. Most production agents should be hybrid by default.
- **Start reactive, add deliberation when needed.** Match the architecture to the task. A reactive system that handles 80% of cases reliably is more valuable than a deliberative system that handles 95% at 10x the cost — and that often can't be understood or trusted. Add deliberation only where the problem demands it.
- **Every agent loop needs halting conditions.** Unbounded loops are bugs. Design termination criteria from the start: goal satisfaction, max steps, timeouts, and repeated-state detection.