# Part I: Foundations — Chapter Outlines (Chapters 1–3)

**Book:** Building AI Agents: From Principles to Production  
**Book ID:** BOOK-002  
**Date:** 2026-05-23  
**Status:** Research & Outline Complete

---

## Chapter 1: The Age of AI Agents

**Target word count:** 2,500  
**Chapter purpose:** Hook the reader, establish why AI agents represent a paradigm shift, and set the stage for the rest of the book. Show the journey from static chatbots to autonomous systems that think, reason, and act.

---

### 1.1 Section Outline

**Section 1.1 — From Chatbots to Agents: The Evolution** (~600 words)

- The trajectory from rule-based chatbots (ELIZA, 1966) through statistical NLP to LLM-powered assistants
- Why "just a model" became "just a chatbot" and why that's no longer enough
- The inflection point: when LLMs gained the ability to use tools and take actions (function calling, code interpreter, web browsing)
- The conceptual leap from question-answering to goal-achieving
- Key moment: the 2023 explosion of agent frameworks (AutoGPT, BabyAGI, LangChain agents)

**Section 1.2 — Why Now? The Convergence of Capabilities** (~600 words)

- Three enabling conditions that made agents possible *now*:
  1. **LLM reasoning** — chain-of-thought and instruction-following at scale
  2. **Tool integration** — function calling APIs, code execution environments
  3. **Infrastructure maturity** — API ecosystems, cloud compute, vector databases
- Why earlier attempts at AI agents (SOAR, GOFAI expert systems) fell short and what changed
- The "prompt as program" paradigm: natural language as a flexible control mechanism
- The role of open-source models in democratizing agent building

**Section 1.3 — Agents in the Wild: Real-World Applications** (~700 words)**

- Concrete examples of agent systems in production or near-production:
  - Customer support agents (handling multi-turn, multi-system interactions)
  - Software development assistants (Devin, Cursor, GitHub Copilot Workspace)
  - Research and synthesis agents (perex literature review, competitive analysis)
  - Data analysis agents (natural language → SQL → insight → visualization)
  - Enterprise workflow automation (RPA evolved into agent-based orchestration)
- What these have in common: perception of state, reasoning over goals, action in the world
- Where agents still fail today: honest assessment of limitations

**Section 1.4 — The Promise and the Peril** (~400 words)

- The productivity multiplier: why agents matter for software engineers
- Autonomy vs. control: the fundamental tension in agent design
- Safety concerns: prompt injection, goal misalignment, unintended actions at scale
- Why this book takes a "principles to production" approach — you need both theory and engineering rigor
- Book roadmap: what you'll learn and how the chapters build on each other

**Section 1.5 — What You'll Learn in This Book** (~200 words)

- Brief chapter-by-chapter roadmap (1 paragraph per part)
- Prerequisites check: what you should already know
- How to use this book: sequential read vs. reference
- Companion code repository overview (GitHub link placeholder)

---

### 1.2 Key Concepts and Terminology

- **Agent** — an AI system that perceives its environment, reasons about goals, and takes actions (formal definition deferred to Ch. 2, but introduce intuitively)
- **LLM (Large Language Model)** — the reasoning engine at the core of modern AI agents
- **Function calling / Tool use** — the mechanism by which an LLM invokes external capabilities
- **Autonomy** — the degree to which an agent operates without human intervention
- **Goal-directed behavior** — acting to achieve specified outcomes rather than responding to single prompts
- **Agentic loop** — the perceive-think-act cycle that defines agent operation
- **Prompt as program** — using natural language instructions as a flexible, composable control mechanism
- **RPA (Robotic Process Automation)** — the predecessor paradigm that agents are now supPlanting

---

### 1.3 Authoritative Sources

1. **Yao, S. et al. (2023). "ReAct: Synergizing Reasoning and Acting in Language Models."** ICLR 2023.  
   https://arxiv.org/abs/2210.03629  
   *Foundational paper showing how interleaving reasoning and acting dramatically improves agent performance.*

2. **Significant Gravitas. "AutoGPT" (2023).**  
   https://github.com/Significant-Gravitas/AutoGPT  
   *The open-source project that catalyzed the agent wave; practical demonstration of autonomous goal-pursuit.*

3. **Shinn, N. et al. (2023). "Reflexion: Language Agents with Verbal Reinforcement Learning."** NeurIPS 2023.  
   https://arxiv.org/abs/2305.14992  
   *Demonstrates self-reflection as a mechanism for agent improvement.*

4. **Yao, S. et al. (2023). "Tree of Thoughts: Deliberate Problem Solving with Large Language Models."** NeurIPS 2023.  
   https://arxiv.org/abs/2305.10625  
   *Extends reasoning beyond linear chain-of-thought; key concept for agent planning.*

5. **Weizenbaum, J. (1966). "ELIZA—A Computer Program for the Study of Natural Language Communication Between Man and Machine."** CACM.  
   https://dl.acm.org/doi/10.1145/357980.357991  
   *Historical anchor: where "chatbot" began, setting up the evolution narrative.*

6. **Wooldridge, M. & Jennings, N.R. (1995). "Intelligent Agents: Theory and Practice."** The Knowledge Engineering Review.  
   https://doi.org/10.1017/S0269888900008132  
   *Classic multi-agent systems (MAS) foundations; connects modern agents to decades of research.*

7. **Chase, H. (2022–2024). LangChain Documentation.**  
   https://docs.langchain.com  
   *The framework that popularized compositional agent building; practical context.*

8. **OpenAI (2023). "GPT-4 Function Calling."** OpenAI Blog.  
   https://platform.openai.com/docs/guides/function-calling  
   *The API feature that made tool-using agents practical at scale.*

---

### 1.4 Code Example Ideas

1. **Simple prompt → response vs. agent loop comparison** — A minimal Python snippet contrasting a single LLM call with a loop that perceives, thinks, and acts:
   ```python
   # Chatbot: single turn
   response = llm.chat("What's the weather in NYC?")
   
   # Agent: perceive, think, act
   observation = weather_api.get("New York")
   response = llm.chat(f"Given observation: {observation}, answer: What's the weather?")
   ```

2. **Minimal agent loop** — The canonical "while not done" structure that appears throughout the book:
   ```python
   while not done:
       thought = agent.reason(observation)
       action = agent.act(thought)
       observation = environment.execute(action)
   ```

3. **Evolution timeline in code** — Show how agent complexity grew from rule-based → retrieval → tool-calling, using a toy customer-service example at each level.

---

### 1.5 Common Pitfalls and Try This Exercises

**Common Pitfalls:**

- **Pitfall: Treating agents as "just chatbots with tools."** Agents involve fundamentally different design decisions — state management, error recovery, and multi-step reasoning — that chatbot patterns don't address.
- **Pitfall: Assuming more autonomy is always better.** Autonomy is a spectrum, not an absolute. A fully autonomous agent in a high-stakes domain (finance, healthcare) is often the wrong design choice.
- **Pitfall: Ignoring the "last mile" of agent deployment.** It's easy to build a demo that works 70% of the time; production requires handling the 30% failure modes with graceful degradation.

**Try This Exercises:**

1. **Agent vs. Chatbot A/B Test:** Take a task (e.g., "Find the cheapest flight from SFO to JFK next Friday"). Implement it first as a single prompt, then as a simple agent loop with a web search tool. Compare the results and note where the agent succeeds and the chatbot fails.

2. **Capability Convergence Journal:** List three API services or tools that didn't exist 3 years ago. For each, describe how an agent could use them to accomplish a task that was previously impractical. This builds intuition for *why now*.

3. **Draw an Agent Loop:** Sketch the perceive-think-act loop for a specific agent scenario (e.g., an email triage agent). Label where information enters, where decisions are made, and where actions are taken. You'll reuse this diagram style throughout the book.

---

### 1.6 Draft Opening Paragraph

Something changed in 2023, and it wasn't just that language models got better at answering questions. For the first time, AI systems could reliably *do* things — search the web, call APIs, write and execute code, and then reason about what happened before deciding what to do next. This shift, from question-answering to goal-achieving, is what we mean when we talk about AI agents. But agents didn't appear from nowhere. They emerged from a convergence of three capabilities: large language models that can reason step by step, tool interfaces that let those models interact with the outside world, and an infrastructure ecosystem mature enough to support the whole thing at scale. Understanding this convergence — and learning to build systems that harness it — is what this book is about. In the pages ahead, we'll move from first principles to production deployments, starting with the most fundamental question of all: what exactly is an agent, and what makes it different from the AI systems you've already used?

---

## Chapter 2: What Makes an Agent?

**Target word count:** 3,000  
**Chapter purpose:** Provide a rigorous but accessible definition of AI agents. Distinguish agents from scripts, chatbots, and pipelines. Introduce the agency spectrum and the core properties that define agenthood.

---

### 2.1 Section Outline

**Section 2.1 — Defining the Indefinable: What Is an Agent?** (~700 words)

- The word "agent" is overloaded: software agents, rational agents, embodied agents, AI agents — disambiguate
- Formal definition: an AI agent is a system that **perceives** its environment, **reasons** about how to achieve goals, and **acts** upon the world to change it
- The minimal triad: Perception → Reasoning → Action
- Why LLMs alone aren't agents (no persistent perception, no action-taking, no goal-driven loop)
- Why scripts alone aren't agents (no reasoning, no adaptability)
- The "agency litmus test": three questions to determine if something is an agent
  1. Does it perceive something about its environment?
  2. Does it make decisions based on what it perceives?
  3. Does it take actions that change the state of the world?

**Section 2.2 — The Agency Spectrum: From Automation to Autonomy** (~800 words)

- Agenthood isn't binary — it's a spectrum, and confusing the ends leads to bad architecture decisions
- **Level 0: Scripted automation** — deterministic if/then rules, no reasoning (e.g., CRON job, Zapier workflow)
- **Level 1: Retrieval-augmented generation** — query → context → response, no multi-step reasoning, no action beyond generation
- **Level 2: Tool-using assistant** — can invoke tools, but follows a fixed plan; limited reasoning (e.g., ChatGPT with browsing)
- **Level 3: Reasoning agent** — interleaves thinking and acting (ReAct-style), can adapt when tools fail, can replan
- **Level 4: Planning agent** — decomposes complex goals into subgoals, maintains state across steps, can revise plans
- **Level 5: Learning agent** — improves from experience (Reflexion-style self-critique, memory-updated prompts)
- When to choose which level: engineering trade-offs of autonomy vs. predictability vs. cost
- The "over-agenting" anti-pattern: using Level 4 when Level 1 would suffice

**Section 2.3 — Core Properties of Agency** (~800 words)

Deep dive into each property with examples:

- **Autonomy** — the ability to operate without constant human direction
  - Degrees of autonomy: supervised, semi-autonomous, fully autonomous
  - Autonomy vs.Alignment: more autonomy demands better guardrails
- **Goal-directedness** — the agent pursues objectives, not just responds to stimuli
  - Goal specification: natural language goals vs. reward functions vs. explicit state targets
  - Goal decomposition: breaking "research competitive landscape" into concrete sub-tasks
- **Adaptability** — the agent handles unexpected situations, tool failures, and new information
  - Reactive adaptation (handle an API error) vs. strategic adaptation (change the plan)
  - Why brittle agents fail: when every error path must be manually specified
- **Persistence** — the agent maintains state across interactions
  - Working memory (current context) vs. long-term memory (learned patterns)
  - Why stateless "agents" are just fancy prompts

**Section 2.4 — Agents vs. Pipelines vs. Orchestrators** (~500 words)

- Clear comparison table/description of three patterns:
  - **Pipeline**: linear data flow, no branching, no feedback loops (e.g., ETL → model → output)
  - **Orchestrator**: predefined workflow with conditional logic, but no reasoning at runtime
  - **Agent**: dynamic decision-making that adapts based on observations
- When to use which: a decision framework
  - Use a pipeline when: fixed transformation, deterministic steps
  - Use an orchestrator when: known workflow with conditionals
  - Use an agent when: the path cannot be fully specified in advance
- The hybrid reality: most production systems combine all three

**Section 2.5 — Anatomy of an Agent: A Minimal Working Example** (~200 words)

- Walk through a complete, minimal Python agent that exhibits all four properties
- Tie back to the definitions introduced in 2.1–2.3
- This sets up Chapter 3's deep dive into architectures

---

### 2.2 Key Concepts and Terminology

- **Perception-Reasoning-Action (PRA) triad** — the three essential capabilities of any agent
- **Agency spectrum** — the continuum from scripted automation to learning autonomy
- **Autonomy** — operating without constant human oversight
- **Goal-directedness** — pursuing objectives rather than merely reacting
- **Adaptability** — responding to unexpected inputs, errors, or environmental changes
- **Persistence** — maintaining state across interactions and sessions
- **Over-agenting** — applying agent patterns where simpler patterns would suffice
- **Agentic loop** — the iterative perceive-reason-act cycle
- **Statefulness** — whether an agent carries context between turns or sessions
- **Reactive vs. Deliberative** — responding to immediate stimuli vs. planning over time horizons

---

### 2.3 Authoritative Sources

1. **Russell, S. & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach*, 4th ed.** Pearson.  
   *The canonical AI textbook; Chapter 2 defines intelligent agents formally with the PRA model.*

2. **Wooldridge, M. (2009). *An Introduction to MultiAgent Systems*, 2nd ed.** Wiley.  
   *Classic definition of software agents with properties like autonomy, reactivity, proactivity, and social ability.*

3. **Yao, S. et al. (2023). "ReAct: Synergizing Reasoning and Acting in Language Models."** ICLR 2023.  
   https://arxiv.org/abs/2210.03629  
   *Defines the reasoning+acting paradigm that is the foundation of Level 3+ agents.*

4. **Shridhar, M. et al. (2023). "BEHAVIOR-1K: A Human-Centered, Everyday Activities Benchmark."**  
   https://arxiv.org/abs/2403.09227  
   *Illustrates goal-directed task decomposition; useful for framing what "goals" mean in practice.*

5. **Huang, W. et al. (2022). "Inner Monologue: Embodied Reasoning through Planning with Language Models."**  
   https://arxiv.org/abs/2207.05608  
   *Demonstrates the transition from passive language generation to active, goal-driven planning.*

6. **Liu, A. et al. (2023). "Chain of Thought Empowers Transformers to Solve Inherently Serial Problems."**  
   https://arxiv.org/abs/2402.12875  
   *Formal reasoning about why step-by-step thinking enables more complex agent behavior.*

7. **Gao, L. et al. (2023). "Toolformer: Language Models Can Teach Themselves to Use Tools."** NeurIPS 2023.  
   https://arxiv.org/abs/2302.04761  
   *Key paper for understanding the tool-use dimension of agency.*

8. **Bradley, A. et al. (2024). "Agent Architectures" series.** Lag.ai blog / technical posts.  
   https://www.lennsann.com/  
   *Practical, engineer-focused breakdown of agent patterns and the agency spectrum.*

---

### 2.4 Code Example Ideas

1. **The Minimal Agent** — A complete Python agent (~50 lines) that loops through the PRA triad:
   ```python
   class MinimalAgent:
       def __init__(self, llm, tools, max_steps=10):
           self.llm = llm
           self.tools = tools
           self.max_steps = max_steps
       
       def run(self, goal: str) -> str:
           context = f"Goal: {goal}\n"
           for step in range(self.max_steps):
               thought = self.llm.reason(context)
               action, args = self.llm.choose_action(thought, self.tools)
               if action == "FINISH":
                   return args  # final answer
               observation = self.tools[action].execute(args)
               context += f"Thought: {thought}\nAction: {action}({args})\nObservation: {observation}\n"
           return "Max steps reached without completion."
   ```

2. **Agency Spectrum Demonstration** — Same task (e.g., "find the weather in SF") implemented at Levels 0–3:
   - Level 0: hardcoded curl
   - Level 1: RAG-style prompt with weather data pre-fetched
   - Level 2: tool-calling LLM that decides to invoke `get_weather`
   - Level 3: ReAct agent that reasons about *which* API to call, handles errors, and can try alternatives

3. **Agent vs. Pipeline Side-by-Side** — A data processing task implemented as (a) a pipeline and (b) an agent, showing where the agent adapts to a missing data scenario that breaks the pipeline.

4. **The "Over-Agenting" Detector** — A decision flowchart/function that takes a task description and recommends the appropriate agency level based on criteria (determinism, error-handling needs, goal complexity).

---

### 2.5 Common Pitfalls and Try This Exercises

**Common Pitfalls:**

- **Pitfall: Calling everything an "agent."** If it's a fixed sequence of API calls with no runtime decision-making, it's a pipeline. Using agent terminology for pipelines obscures real design decisions and sets wrong expectations.
- **Pitfall: Maximizing autonomy without considering alignment.** Higher agency levels require more robust guardrails. A Level 4 agent without error recovery and output validation is a liability, not an asset.
- **Pitfall: Ignoring state management from day one.** Agents that don't persist state can't learn, can't recover from interruption, and can't maintain coherent multi-session interactions.
- **Pitfall: Choosing the architecture before understanding the problem.** Start with the agency spectrum. A Level 1 system is faster to build, easier to debug, and more predictable. Reach for higher levels only when the problem demands it.

**Try This Exercises:**

1. **Agency Audit:** Take three "AI agent" products you've read about. For each, identify where it falls on the agency spectrum. What perception capabilities does it have? What actions can it take? Is it truly adaptive, or does it just have more branches in its decision tree?

2. **Build the Minimal Agent:** Using the code example in this chapter, implement `MinimalAgent` with a real LLM API. Give it a goal like "Find the current population of Tokyo" with a web search tool. Watch its thought-action-observation loop. Then break the web search tool and observe: does it adapt?

3. **Pipeline-to-Agent Refactor:** Take a pipeline you've previously built (even a simple ETL script). Identify one failure mode that requires manual intervention. Redesign that segment as an agent loop with error recovery. Compare the two versions: what did you gain, and what did you sacrifice?

4. **The Litmus Test:** For each of the following, answer the three agency questions (perceive, reason, act): (a) a spam filter, (b) a Roomba, (c) ChatGPT with browsing, (d) a cron job that backs up a database. Which are agents, and what level of the spectrum do they occupy?

---

### 2.6 Draft Opening Paragraph

Ask five engineers what an AI agent is, and you'll get six definitions. One will tell you it's any LLM wrapped in a loop. Another will insist it requires persistent memory and multi-step planning. A third will say the term is meaningless hype — that every "agent" is just a fancy chatbot with tools bolted on. They're all partially right, and that's the problem. Without a clear definition, we can't build clear architectures, set clear expectations, or make clear engineering decisions. This chapter gives you that definition — not as an academic exercise, but as a practical tool for deciding what to build and how. We'll establish the properties that distinguish agents from pipelines, scripts, and chatbots; map the spectrum from simple automation to full autonomy; and build a minimal working agent that embodies every concept we discuss. By the end, you'll have a vocabulary and a framework you can use to evaluate any "agent" claim you encounter.

---

## Chapter 3: Cognitive Architectures

**Target word count:** 3,500  
**Chapter purpose:** Introduce the major cognitive architectures for AI agents — reactive, deliberative, and hybrid — and the perception-thought-action loop that underlies them all. Connect classic MAS theory to modern LLM-based implementations.

---

### 3.1 Section Outline

**Section 3.1 — The Perception-Thought-Action Loop** (~800 words)

- The PRA loop as the fundamental unit of agent cognition
  - **Perception**: gathering information from the environment (API responses, user input, tool outputs, database queries)
  - **Thought**: reasoning about the current state and next action (chain-of-thought, planning, evaluation)
  - **Action**: executing a decision that changes the world (tool calls, API requests, message generation)
- The loop in action: trace one complete cycle for a research agent
  - Perception: "User asked for competitive analysis of five companies"
  - Thought: "I need to search for each company, then compare. Let me start with Company A."
  - Action: `web_search("Company A market share 2024")`
  - Observation feeds back into Perception → next Thought → next Action
- The loop vs. a single forward pass: why iteration matters
- Why the loop must terminate: halting conditions, max steps, goal satisfaction checks
- Connection to ReAct: the Thought-Action-Observation (TAO) trace

**Section 3.2 — Reactive Architectures** (~600 words)

- Definition: agents that respond directly to stimuli without explicit internal planning
  - Stimulus → Response (S-R) paradigm
  - No internal model of the world; no multi-step planning
- When reactive architectures work well:
  - Fast response requirements (real-time systems)
  - Simple, well-defined action spaces
  - Low ambiguity in mapping perception to action
- Modern LLM reactive agents:
  - Reflex-based tool calling (perceive query → select tool → execute → return)
  - Single-shot classification with function calling
  - Guardrail classifiers (perceive → approve/reject)
- Limitations: can't handle multi-step goals, can't recover from errors by replanning, can't decompose complex tasks
- Example: a simple intent-based router that directs user queries to the appropriate handler

**Section 3.3 — Deliberative Architectures** (~900 words)

- Definition: agents that maintain an internal model and reason about future states before acting
  - The sense → plan → act cycle
  - Explicit representation of goals, state, and plans
- Key concepts:
  - **World model**: the agent's representation of the current state of its environment
  - **Plan space**: the set of possible action sequences the agent considers
  - **Plan evaluation**: comparing candidate plans against goals and constraints
  - **Plan execution**: carrying out the selected plan while monitoring for deviations
- Modern LLM deliberative agents:
  - **Plan-and-Execute**: generate a full plan, then execute each step (Ch. 9 goes deeper)
  - **Tree-of-Thought**: branch and evaluate multiple reasoning paths
  - **Reflexion**: generate, execute, critique, and revise
- When deliberative architectures are essential:
  - Complex, multi-step goals
  - High cost of wrong actions (irreversible operations)
  - Need for explainability (you can inspect the plan)
- Limitations: slower, higher compute cost, risk of over-planning, brittleness if environment changes faster than the plan
- Deliberative architecture pseudocode:
  ```python
  plan = agent.plan(goal, world_state)
  for step in plan:
      if world_state.has_changed():
          plan = agent.replan(goal, world_state, partial_plan=plan)
      observation = agent.execute(step)
      world_state.update(observation)
  ```

**Section 3.4 — Hybrid Architectures** (~800 words)

- Why pure reactive and pure deliberative are both insufficient for production agents
- The hybrid approach: reactive subsystem for fast responses, deliberative subsystem for complex goals
- BDI (Belief-Desire-Intention) model as a classic hybrid framework:
  - **Beliefs**: what the agent knows about the world (perception-updated)
  - **Desires**: the agent's goals (possibly conflicting)
  - **Intentions**: committed plans the agent is actively pursuing
- How BDI maps to modern LLM agents:
  - Beliefs → context window + memory retrieval
  - Desires → system prompt goals + user instructions  
  - Intentions → current plan + committed action sequence
- The "fast brain / slow brain" pattern:
  - Fast brain (reactive): handle routine tool calls, format responses, apply guardrails
  - Slow brain (deliberative): plan complex tasks, evaluate alternatives, recover from failures
- Modern architectural patterns:
  - **ReAct** (reasoning + acting interleaved): hybrid in practice — reactive steps within a deliberative loop
  - **Planner-Executor**: deliberate plan, then reactive execution with monitoring
  - **Supervisor-Worker**: supervisor deliberates, workers react
- When to choose hybrid: most production agents should be hybrid by default
- The danger zone: architecture mismatch (reactive for what needs planning, deliberative for what needs speed)

**Section 3.5 — Architecture Selection: A Decision Framework** (~400 words)

- Decision tree for choosing an architecture:
  - **Simple, fast, well-defined tasks** → Reactive
  - **Complex, multi-step, high-stakes tasks** → Deliberative  
  - **Mixed task profile** → Hybrid
- Factors to weigh:
  - Latency requirements
  - Cost budget (token usage)
  - Error tolerance
  - Explainability needs
  - Task complexity
- A comparison table summarizing the three architectures across these dimensions
- Preview of Chapters 8–11, which dive deep into specific architecture patterns
- Reminder: most real systems evolve from reactive → hybrid as requirements grow

---

### 3.2 Key Concepts and Terminology

- **Perception-Thought-Action (PTA) loop** — the fundamental cognitive cycle of an agent (also called sense-think-act, or the agent loop)
- **Reactive architecture** — direct stimulus-response mapping without internal planning
- **Deliberative architecture** — world model-based planning and reasoning before action
- **Hybrid architecture** — combining reactive and deliberative subsystems
- **BDI model** — Belief-Desire-Intention: a classic hybrid agent framework
- **World model** — the agent's internal representation of the environment
- **Plan space** — the set of possible action sequences under consideration
- **Plan-and-Execute** — an architecture pattern that separates planning from execution
- **Thought-Action-Observation (TAO) trace** — the interleaved reasoning and acting record in ReAct-style agents
- **Replan** — recomputing a plan when the environment changes or a step fails
- **Fast brain / slow brain** — analogy for reactive vs. deliberative subsystems, borrowed from Kahneman's System 1/System 2

---

### 3.3 Authoritative Sources

1. **Russell, S. & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach*, 4th ed.** Pearson.  
   *Chapters 2 and 3 provide the formal definition of rational agents and the PTA loop.*

2. **Rao, A. & Georgeff, M. (1995). "BDI Agents: From Theory to Practice."** ICMAS 1995.  
   https://dl.acm.org/doi/10.5555/215599.215644  
   *The foundational paper on the BDI model — directly applicable to modern hybrid agents.*

3. **Yao, S. et al. (2023). "ReAct: Synergizing Reasoning and Acting in Language Models."** ICLR 2023.  
   https://arxiv.org/abs/2210.03629  
   *ReAct is a hybrid architecture in practice; essential for connecting classical theory to modern implementation.*

4. **Brooks, R. (1986). "A Robust Layered Control System for a Mobile Robot."** IEEE J. Robotics and Automation.  
   https://ieeexplore.ieee.org/document/1087032  
   *The subsumption architecture: foundational reactive agent design. Still relevant for understanding when reactive is sufficient.*

5. **Wang, X. et al. (2024). "A Survey on Large Language Model based Agents."**  
   https://arxiv.org/abs/2404.06568  
   *Comprehensive 2024 survey mapping classical agent architectures to modern LLM-based implementations.*

6. **Shinn, N. et al. (2023). "Reflexion: Language Agents with Verbal Reinforcement Learning."** NeurIPS 2023.  
   https://arxiv.org/abs/2305.14992  
   *Demonstrates deliberative self-reflection as an architecture pattern.*

7. **Kahneman, D. (2011). *Thinking, Fast and Slow*.** Farrar, Straus and Giroux.  
   *System 1 / System 2 framework — the "fast brain / slow brain" analogy for hybrid architectures.*

8. **Park, J.S. et al. (2023). "Generative Agents: Interactive Simulacra of Human Behavior."** UIST 2023.  
   https://arxiv.org/abs/2304.03442  
   *Demonstrates hybrid architecture in practice: agents that observe, reflect, and plan in a simulated town.*

---

### 3.4 Code Example Ideas

1. **The PTA Loop in Code** — A concrete implementation of the perception-thought-action cycle:
   ```python
   def agent_loop(agent: Agent, goal: str, env: Environment) -> AgentResult:
       context = AgentContext(goal=goal)
       for step in range(agent.max_steps):
           perception = env.observe(context)          # Perception
           thought = agent.think(context, perception) # Thought
           if thought.is_complete():
               return agent.finalize(thought)
           action = agent.decide(thought)              # Action selection
           result = env.execute(action)                # Action execution
           context.update(perception, thought, action, result)
       return AgentResult(status="max_steps_exceeded")
   ```

2. **Reactive Agent** — A stimulus-response router:
   ```python
   class ReactiveAgent:
       def act(self, user_input: str) -> Action:
           intent = self.classify(user_input)  # Fast classification
           return self.action_map[intent]       # Direct mapping
   ```

3. **Deliberative Agent with Planner-Executor** — Separate planning and execution phases:
   ```python
   class DeliberativeAgent:
       def run(self, goal: str, env: Environment) -> str:
           world_state = env.get_state()
           plan = self.planner.create_plan(goal, world_state)
           while plan.has_steps():
               step = plan.next_step()
               result = self.executor.run_step(step, env)
               if env.state_changed(world_state):
                   plan = self.planner.replan(goal, env.get_state(), plan.completed_steps())
               world_state = env.get_state()
           return self.synthesize(plan.results)
   ```

4. **Hybrid BDI Agent** — Belief-Desire-Intention with reactive and deliberative paths:
   ```python
   class BDIAgent:
       def __init__(self):
           self.beliefs = BeliefBase()
           self.desires = GoalStack()
           self.intentions = PlanQueue()
           self.reactive = ReactiveSubsystem()
           self.deliberative = DeliberativeSubsystem()
       
       def step(self, observation):
           self.beliefs.update(observation)
           if self.reactive.can_handle(observation):
               return self.reactive.respond(observation)  # Fast path
           self.intentions.update(self.deliberative.plan(self.beliefs, self.desires))
           return self.intentions.execute_next()
   ```

5. **Architecture Comparison Benchmark** — Same task (e.g., "research and summarize a topic") implemented with reactive, deliberative, and hybrid agents, showing differences in accuracy, latency, and token cost.

---

### 3.5 Common Pitfalls and Try This Exercises

**Common Pitfalls:**

- **Pitfall: Starting with the most complex architecture.** If your task can be solved reactively, use a reactive architecture. You can always add deliberative layers later, but you can't easily simplify an over-engineered system.
- **Pitfall: Forgetting the halting condition.** Deliberative agents that can always replan can loop forever. Every agent loop needs termination criteria: max steps, goal satisfaction checks, or timeout thresholds.
- **Pitfall: Ignoring perception design.** Most agent design discussions focus on reasoning and actions, but what the agent *perceives* determines what it can reason about. Garbage in, garbage out applies doubly to agents.
- **Pitfall: Treating hybrid architectures as "just concatenating" reactive and deliberative code.** The challenge is *orchestration* — deciding when to use which subsystem. Without clear handoff rules, you get the worst of both worlds: the latency of deliberative with the brittleness of reactive.
- **Pitfall: Rebuilding BDI from scratch without understanding it.** The BDI model has been studied for 30+ years. Before designing your own architecture, understand what BDI already formalizes about beliefs, desires, and intentions.

**Try This Exercises:**

1. **Trace the PTA Loop:** Pick a real-world task (e.g., "Book a flight to Tokyo for next Monday under $800"). Write out 5 iterations of the PTA loop on paper: what the agent perceives, what it thinks, and what action it takes. Where does the loop naturally terminate? What would cause it to loop forever?

2. **Build All Three Architectures:** Using a simple LLM API, implement reactive, deliberative, and hybrid versions of a task router. Give each the same set of 10 user queries. Measure: (a) accuracy, (b) average latency, (c) average token cost. What tasks does each architecture handle best?

3. **BDI Mapping Exercise:** Take the Generative Agents paper (Park et al., 2023) and map its architecture to BDI. What are the "beliefs"? What are the "desires"? What are the "intentions"? This builds intuition for how decades-old formalisms map to modern systems.

4. **Halting Condition Design:** Write a function that determines when an agent should stop. Consider: (a) goal achieved, (b) max steps reached, (c) confidence threshold, (d) timeout, (e) repeated state detection. Implement at least three of these and test them against a ReAct-style agent loop.

5. **Architecture Mismatch Detector:** Describe a real task you've encountered (at work or personally). Classify it as reactive, deliberative, or hybrid-appropriate. Then describe what goes wrong if you choose the *wrong* architecture. What fails if you use reactive for a task that needs planning? What's wasted if you use deliberative for a simple classification?

---

### 3.6 Draft Opening Paragraph

Every agent, whether it's a thermostat or a research assistant, runs on the same fundamental cycle: perceive the world, think about what to do, and act on that decision. This perception-thought-action loop is the heartbeat of agent cognition. But *how* an agent thinks — whether it reacts instantly to stimuli, deliberates over possible futures, or blends both approaches — is what separates a spam filter from a strategic planner. This chapter introduces the three major cognitive architectures that define how agents think: reactive systems that respond instinctively, deliberative systems that plan before they act, and hybrid systems that know when to do each. These aren't abstract taxonomies — they're engineering decisions you'll make every time you build an agent, and choosing the wrong one means building the wrong system. We'll connect the theoretical foundations (including the classic BDI model that's been around longer than the web) to the modern LLM-based patterns you'll implement in later chapters, and we'll give you a decision framework for selecting the right architecture for your task.

---

## Cross-Chapter Notes

- **Ch. 1 → Ch. 2 connection**: Chapter 1 motivates *why* agents matter; Chapter 2 defines *what* an agent is. The transition should feel natural — from "here's the exciting landscape" to "here's how we rigorously think about these systems."
- **Ch. 2 → Ch. 3 connection**: Chapter 2 defines agency properties (autonomy, goal-directedness, adaptability, persistence); Chapter 3 shows how those properties are *implemented* in different architectures. The minimal agent from Ch. 2 should be recognizable as a simple reactive architecture in Ch. 3.
- **Ch. 3 → Ch. 4 connection**: Chapter 3 introduces the PTA loop and architectures; Chapter 4 dives deep into the "Thought" component (reasoning engine). The deliberative architecture preview in Ch. 3 sets up the detailed reasoning techniques in Ch. 4.
- **Recurring references**: ReAct, Plan-and-Execute, and Reflexion are introduced in Ch. 1, defined in Ch. 2, and architecturally categorized in Ch. 3. They'll be implemented in detail in Ch. 8–9. This layered introduction builds familiarity without repeating content.

---

*Research document prepared for BOOK-002: Building AI Agents: From Principles to Production.*  
*Part I (Foundations) — Chapters 1–3 outlines v2.*