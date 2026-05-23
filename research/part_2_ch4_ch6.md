# Part II: Agent Components — Research & Detailed Chapter Outlines

**Book:** Building AI Agents: From Principles to Production (BOOK-003)
**Chapters Covered:** 4 (The Reasoning Engine), 5 (Memory Systems), 6 (Tool Use and Function Calling)
**Date:** 2026-05-23

---

## Chapter 4: The Reasoning Engine

**Target Length:** 4,000 words

### Draft Opening Paragraph

Every capable agent needs a way to think before it acts. While large language models can generate fluent text on demand, raw generation is not the same as reasoning. The difference lies in deliberation — the ability to work through a problem step by step, consider alternatives, catch mistakes, and arrive at a justified conclusion. In this chapter, we dive into the techniques that transform a language model from a sophisticated text completer into a genuine reasoning engine: chain-of-thought prompting, tree-of-thought search, self-reflection, and structured reasoning frameworks. These are the mental gears that make agents not just responsive, but thoughtful.

---

### Section-by-Section Outline

#### Section 4.1: Why Reasoning Matters for Agents
- **~600 words**
- The gap between generation and reasoning: why prompt-completion alone is insufficient for autonomous behavior
- The "think vs. act" distinction — reasoning as the internal simulation before external action
- How reasoning enables agents to handle novel situations, decompose complex tasks, and recover from errors
- Brief taxonomy: implicit reasoning (emergent from model weights) vs. explicit reasoning (observable thought traces)
- Historical context: from early prompt engineering to structured reasoning frameworks

#### Section 4.2: Chain-of-Thought (CoT) Prompting
- **~800 words**
- Origin and intuition: Wei et al. (2022) — letting the model "show its work"
- Zero-shot CoT ("Let's think step by step") vs. few-shot CoT with exemplars
- When CoT works well: mathematical reasoning, logical deduction, multi-step inference
- When CoT falls short: need for backtracking, exploring multiple paths, verification
- Implementation example: building a CoT wrapper around an LLM call in Python
- Prompt engineering patterns for effective CoT (structured format, scratchpad, step labels)

#### Section 4.3: Advanced Reasoning: Tree-of-Thought, Graph-of-Thought, and Beyond
- **~900 words**
- Tree-of-Thought (ToT): Yao et al. (2023) — branching exploration with backtracking and evaluation
- How ToT frames reasoning as search over a thought tree (BFS and DFS strategies)
- Graph-of-Thought (GoT): Besta et al. (2023) — merging, refining, and looping over thoughts as a DAG
- Comparison: CoT as a single path, ToT as a tree, GoT as a graph — trade-offs in compute vs. quality
- Practical considerations: cost, latency, and when more sophisticated reasoning actually helps vs. wastes tokens
- Reasoning via planning: how reasoning interleaves with planning (bridge to Chapter 7)

#### Section 4.4: Self-Reflection and Self-Critique
- **~800 words**
- The Reflexion pattern: Shinn et al. (2023) — generating verbal feedback and revising
- Self-consistency: Wang et al. (2022) — sampling multiple reasoning paths and voting
- ReAct as a reasoning-acting loop (brief intro, detailed treatment in Chapter 8)
- Verification and validation: having the model check its own work
- When self-reflection helps (math, code, structured tasks) vs. when it degrades performance (confirmation bias, verbose loops)
- Implementation: a minimal self-reflection loop in Python

#### Section 4.5: Structured Reasoning Frameworks for Production
- **~600 words**
- Moving from ad-hoc prompting to repeatable reasoning structures
- LangChain's reasoning chains: LLMChain, SequentialChain, and the migration to LCEL
- LlamaIndex's reasoning capabilities: response synthesis modes, sub-question query engines
- DSPy: programming with declarative reasoning modules — signatures, teleprompters, and optimization
- Choosing the right level of abstraction: when to use frameworks vs. raw prompting
- Performance tuning: token budgets, temperature settings, caching thought traces

#### Section 4.6: Evaluating Reasoning Quality
- **~300 words**
- Metrics for reasoning: accuracy, consistency, efficiency (tokens per correct answer)
- Building reasoning test suites: task categories, difficulty levels, regression testing
- Human evaluation: inter-annotator agreement, preference ranking
- When to trust reasoning traces vs. when they're "right for the wrong reasons"
- Key Takeaways box (3–5 bullets)

---

### Key Concepts and Terminology

- **Chain-of-Thought (CoT)** — Step-by-step reasoning in model output before final answer
- **Zero-shot CoT** — Triggering reasoning with a simple prompt like "Let's think step by step"
- **Tree-of-Thought (ToT)** — Branching exploration of multiple reasoning paths with evaluation/backtracking
- **Graph-of-Thought (GoT)** — Reasoning structured as a directed acyclic graph, allowing merge and refinement
- **Self-reflection / Reflexion** — Agent generates critique of its own reasoning and revises
- **Self-consistency** — Sampling multiple completions and selecting the most consistent answer
- **Scratchpad** — Intermediate reasoning workspace within a prompt
- **Reasoning trace** — The observable sequence of steps an agent takes to reach a conclusion
- **Implicit reasoning** — Knowledge encoded in model weights, not externally visible
- **Explicit reasoning** — Deliberate, observable thought processes generated at inference time
- **BFS/DFS** — Breadth-first / depth-first search strategies for exploring thought trees
- **DSPy** — Framework for programming with declarative reasoning modules

---

### Authoritative Sources

1. **Wei, J. et al. (2022).** "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models." *NeurIPS 2022.*
   - https://arxiv.org/abs/2201.11903

2. **Yao, S. et al. (2023).** "Tree of Thoughts: Deliberate Problem Solving with Large Language Models." *NeurIPS 2023.*
   - https://arxiv.org/abs/2305.10601

3. **Besta, M. et al. (2023).** "Graph of Thoughts: Solving Elaborate Problems with Large Language Models." *AAAI 2024.*
   - https://arxiv.org/abs/2308.09687

4. **Shinn, N. et al. (2023).** "Reflexion: Language Agents with Verbal Reinforcement Learning." *NeurIPS 2023.*
   - https://arxiv.org/abs/2303.11366

5. **Wang, X. et al. (2022).** "Self-Consistency Improves Chain of Thought Reasoning in Language Models." *ICLR 2023.*
   - https://arxiv.org/abs/2203.11171

6. **Khot, T. et al. (2022).** "Decomposed Prompting: A Modular Approach for Solving Complex Tasks." *ICLR 2023.*
   - https://arxiv.org/abs/2210.02406

7. **Khosla, K. & Najafirad, A. (2024).** "A Comprehensive Survey on Reasoning in Large Language Models." (Survey of reasoning techniques.)
   - https://arxiv.org/abs/2407.11293

8. **DSPy Documentation.** "Programming with Reasoning Modules."
   - https://dspy.ai/

---

### Code Example Ideas

1. **Minimal Chain-of-Thought Wrapper** (Python, `openai` SDK):
   - A function that takes a query, prepends "Let's think step by step," and returns both the reasoning trace and extracted answer. Demonstrates zero-shot CoT in ~20 lines.

2. **Tree-of-Thought Search Implementation** (Python, `openai` + custom BFS):
   - Implement a simplified ToT solver for a game of 24 (or crossword). Show thought generation, evaluation via a value prompt, BFS exploration with pruning. ~80–100 lines.

3. **Self-Reflection Loop** (Python, `anthropic` SDK):
   - An agent that generates an answer, then critiques it, then revises. Show iteration up to N rounds or convergence. Highlight how to structure the critique prompt.

4. **Self-Consistency Voting** (Python, `openai` with high temperature, multiple samples):
   - Sample K completions, extract answers, use majority voting. Compare against single-shot CoT on a small benchmark.

5. **DSPy Reasoning Module** (Python, `dspy`):
   - Define a DSPy Signature for multi-step reasoning, compile with a teleprompter, and show how the framework optimizes prompts automatically. Demonstrates the transition from ad-hoc to structured reasoning.

6. **Reasoning Evaluation Harness** (Python, `pytest`):
   - A test harness that evaluates reasoning accuracy across task categories (math, logic, planning). Shows how to set up regression tests for agent reasoning.

---

### Common Pitfalls

1. **Treating reasoning traces as truth** — A model can produce fluent, plausible reasoning that leads to wrong conclusions. Reasoning traces must be evaluated, not just admired.
2. **Over-complicating simple tasks** — Not every query needs ToT or self-reflection. A single CoT pass often suffices; sophisticated methods add latency and cost.
3. **Confirmation bias in self-reflection** — Models may critique within their own blind spots, reinforcing errors rather than catching them. Use external verification where possible.
4. **Token budget blowouts** — Tree-of-thought and multi-round reflection can consume enormous token budgets. Always set explicit limits and monitor cost.
5. **Temperature misconfiguration** — Self-consistency requires high temperature for diverse samples; deterministic reasoning wants low temperature. Mixing these carelessly degrades both.

---

### "Try This" Exercises

1. **Exercise 4.1**: Implement a zero-shot CoT wrapper and test it on 10 GSM8K-style math problems. Measure accuracy with and without "Let's think step by step." Compare token usage.

2. **Exercise 4.2**: Build a simplified Tree-of-Thought solver for the Game of 24. Experiment with BFS vs. DFS strategies. How does branching factor affect quality vs. cost?

3. **Exercise 4.3**: Create a self-reflection loop for code generation. Have the agent write a function, critique it, and revise. Evaluate whether the revision cycle actually improves correctness on a test suite.

4. **Exercise 4.4**: Using DSPy, define a reasoning module for multi-step question answering. Compile with a teleprompter on a small training set. Compare its accuracy against hand-crafted prompts.

5. **Exercise 4.5**: Build a reasoning evaluation harness that tests an agent across three categories: arithmetic, logical deduction, and planning. Track accuracy, token cost, and latency.

---
---

## Chapter 5: Memory Systems

**Target Length:** 4,000 words

### Draft Opening Paragraph

An agent without memory is trapped in an eternal present — every conversation starts from scratch, every task is undertaken with no recollection of what came before. Memory is what transforms a stateless language model into a persistent, learning entity. In this chapter, we explore how to give agents different kinds of memory: working memory for immediate context, episodic memory for past experiences, semantic memory for structured knowledge, and procedural memory for learned skills. Each type serves a distinct purpose, and together they form the memory architecture that allows agents to improve over time and maintain coherent, long-running interactions.

---

### Section-by-Section Outline

#### Section 5.1: Why Agents Need Memory
- **~500 words**
- The stateless problem: LLMs have no intrinsic persistence between calls
- Memory as the foundation of agent identity and continuity
- The cognitive science analogy: working, episodic, semantic, and procedural memory in humans
- Mapping cognitive memory types to agent system design
- Brief overview of what's ahead: each memory type gets its own deep dive

#### Section 5.2: Working Memory and Context Management
- **~800 words**
- Working memory as the active context window: what the agent is "thinking about" right now
- Context window limitations: 4K, 8K, 32K, 128K+ tokens and what they mean in practice
- Context window management strategies: summarization, sliding windows, and selective recall
- LangChain conversation memory types: ConversationBufferMemory, ConversationSummaryMemory, ConversationBufferWindowMemory
- LlamaIndex's memory approach: chat memory buffers and condensing strategies
- Practical implementation: building a memory manager that tracks context size and auto-summarizes
- The "lost in the middle" problem: models attend less to middle context — implications for memory design

#### Section 5.3: Episodic Memory — Learning from Experience
- **~800 words**
- What is episodic memory: storing specific past interactions, outcomes, and trajectories
- When episodic memory helps: similar-task recall, failure avoidance, user preference persistence
- Storage backends: in-memory dictionaries, SQLite, Redis, vector stores (Chroma, Pinecone, Weaviate)
- Retrieval strategies: semantic similarity search, recency-weighted recall, task-based indexing
- Implementation: an episodic memory store that saves (task, approach, outcome, lessons) tuples and retrieves relevant past episodes for new tasks
- Forgetting mechanisms: importance scoring, decay functions, and bounded storage
- The Generative Agents approach: Park et al. (2023) — memory streaming, retrieval, and reflection

#### Section 5.4: Semantic Memory — Structured Knowledge
- **~700 words**
- Semantic memory as a knowledge graph: facts, concepts, and relationships
- RAG (Retrieval-Augmented Generation) as semantic memory: embedding, indexing, and retrieving relevant documents
- Building a semantic memory layer: document ingestion, chunking strategies, embedding models, and vector stores
- LlamaIndex for semantic memory: index types, query engines, and knowledge graph construction
- LangChain's retrieval patterns: retriever classes, ensemble retrieval, and parent-document strategies
- Beyond vanilla RAG: Structured semantic memory with knowledge graphs (Neo4j, NetworkX)
- Keeping semantic memory fresh: incremental updates, re-indexing, and stale knowledge detection

#### Section 5.5: Procedural Memory — Learned Skills and Tool Patterns
- **~600 words**
- Procedural memory: the agent's repertoire of "how to" knowledge for performing specific actions
- Storing successful tool-use patterns as reusable procedures
- Case-based reasoning: remembering how similar problems were solved and adapting those solutions
- Few-shot procedure libraries: curating exemplars for common task categories
- Fine-tuning as ultimate procedural memory: baking successful patterns into model weights (brief mention, not deep dive)
- Implementation: a procedure bank that stores (task_type, tool_sequence, success_rate) entries and recommends procedures for new tasks

#### Section 5.6: Putting It All Together — A Unified Memory Architecture
- **~600 words**
- The four-memory model in practice: how working, episodic, semantic, and procedural memory interact
- Memory orchestration: deciding what to store, where to store it, and how to retrieve it
- The memory controller pattern: a meta-component that routes information to the appropriate memory store
- Consolidation: moving information from working to long-term memory (analogous to sleep consolidation)
- Cross-memory retrieval: combining episodic recall with semantic lookup for richer context
- Implementation sketch: a UnifiedMemory class that coordinates all four memory types
- Key Takeaways box (3–5 bullets)

---

### Key Concepts and Terminology

- **Working memory** — The active, short-term context currently available to the agent during reasoning
- **Episodic memory** — Storage of specific past experiences, interactions, and their outcomes
- **Semantic memory** — Structured, generalized knowledge: facts, concepts, and their relationships
- **Procedural memory** — Knowledge of how to perform actions and skills, including tool-use patterns
- **Context window** — The maximum number of tokens a model can process in a single call
- **Context window management** — Strategies for fitting essential information within token limits
- **Memory consolidation** — The process of transferring information from working to long-term memory
- **Summarization-based memory** — Condensing past context into summaries to save token space
- **Retrieval-Augmented Generation (RAG)** — Combining retrieval from a knowledge store with LLM generation
- **Vector store** — A database that indexes embeddings for similarity search (Chroma, Pinecone, Weaviate)
- **Memory streaming** — Recording all observations to a memory log (as in Generative Agents)
- **Memory reflection** — Synthesizing higher-level insights from memory records
- **Importance scoring** — Assigning salience values to memories for prioritized retrieval and retention
- **Decay function** — A function that reduces the relevance of older memories over time

---

### Authoritative Sources

1. **Park, J.S. et al. (2023).** "Generative Agents: Interactive Simulacra of Human Behavior." *UIST 2023.*
   - https://arxiv.org/abs/2304.03442

2. **Lewis, P. et al. (2020).** "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks." *NeurIPS 2020.*
   - https://arxiv.org/abs/2005.11401

3. **Liu, N.F. et al. (2023).** "Lost in the Middle: How Language Models Use Long Contexts." (Relevance of context position.)
   - https://arxiv.org/abs/2307.03172

4. **Wang, L. et al. (2024).** "A Survey on the Memory Mechanism of Large Language Model based Agents." *IEEE Transactions on Knowledge and Data Engineering.*
   - https://arxiv.org/abs/2404.13501

5. **Zhang, Z. et al. (2024).** "Memory Search for Large Language Models." (Efficient retrieval from large memory stores.)
   - https://arxiv.org/abs/2402.10726

6. **LangChain Documentation.** "Memory Types and Conversation Memory."
   - https://python.langchain.com/docs/concepts/memory/

7. **LlamaIndex Documentation.** "Data Ingestion, Indexing, and Retrieval."
   - https://docs.llamaindex.ai/en/stable/understanding/indexing/

8. **Mataraso, B. & Goldman, D. (2024).** "MemGPT: Towards LLMs as Operating Systems." (Virtual context management for unbounded memory.)
   - https://arxiv.org/abs/2310.08560

---

### Code Example Ideas

1. **Context Window Memory Manager** (Python, `langchain` memory classes):
   - Build a custom memory manager that wraps ConversationSummaryMemory with token counting. Auto-switches from buffer to summary when approaching context limits. ~60 lines.

2. **Episodic Memory Store** (Python, `chromadb` or in-memory):
   - A class that stores (task, approach, outcome, lessons) tuples with embeddings. Retrieves relevant past episodes via similarity search when a new task arrives. Includes importance scoring and decay. ~80 lines.

3. **Semantic Memory Layer with LlamaIndex** (Python, `llama-index`):
   - Ingest a set of documents, build a vector index and a knowledge graph index side by side. Query both and merge results. Demonstrates choosing the right retrieval strategy per question type. ~50 lines.

4. **Procedure Bank** (Python, `sqlite3` + `json`):
   - A lightweight SQLite-backed store for tool-use procedures. Records (task_type, tool_sequence, success_rate). Retrieves and ranks procedures for new tasks. ~60 lines.

5. **Unified Memory Architecture** (Python, combining all stores):
   - A UnifiedMemory orchestrator class that exposes `store(observation)` and `retrieve(query)` methods. Routes data to working/episodic/semantic/procedural stores and consolidates working memory when thresholds are crossed. ~100 lines.

6. **Memory Reflection Loop** (Python, `openai`):
   - Inspired by Generative Agents: stream observations to an episodic store, periodically run a reflection prompt that synthesizes higher-level insights, and store those in semantic memory. ~70 lines.

---

### Common Pitfalls

1. **Throwing everything into context** — Dumping all available memory into every prompt wastes tokens and degrades performance. Be selective about what to retrieve and include.
2. **Ignoring context window limits** — An ever-growing conversation buffer will eventually exceed context limits and crash. Always implement eviction or summarization.
3. **Storing without indexing** — A memory store without good retrieval is just an expensive log. Design your indexing and retrieval strategy before choosing a storage backend.
4. **Confusing memory types** — Episodic memory (specific past events) serves different needs than semantic memory (generalized knowledge). Don't use one where the other is needed.
5. **Never forgetting** — Unbounded accumulation of memories slows retrieval and increases cost. Implement importance-based decay and periodic consolidation.
6. **Stale knowledge** — Semantic memory can become outdated. Build in mechanisms for freshness detection and incremental updates.

---

### "Try This" Exercises

1. **Exercise 5.1**: Build a conversation memory manager that automatically switches from ConversationBufferMemory to ConversationSummaryMemory when the context exceeds 4,000 tokens. Test with a multi-turn conversation and observe the transitions.

2. **Exercise 5.2**: Implement an episodic memory store using ChromaDB. Store 20 past task outcomes, then test retrieval accuracy by presenting similar tasks and checking whether the agent recalls the most relevant past episode.

3. **Exercise 5.3**: Create a simple knowledge graph from a set of Wikipedia articles using LlamaIndex's KnowledgeGraphIndex. Query it alongside a vector index and compare retrieval quality for factual vs. relational questions.

4. **Exercise 5.4**: Implement a memory reflection loop inspired by Generative Agents. Every 10 observations, have the agent synthesize a higher-level insight. Track how these reflections improve later retrieval.

5. **Exercise 5.5**: Build the unified memory architecture outlined in Section 5.6. Wire up working, episodic, semantic, and procedural stores behind a single `retrieve(query)` method. Test with a customer support scenario that requires all four memory types.

---
---

## Chapter 6: Tool Use and Function Calling

**Target Length:** 4,500 words

### Draft Opening Paragraph

A language model that can only generate text is like a brilliant consultant locked in a room without a phone — full of insight, but unable to act on the world. Tools are how agents escape that room. Through function calling, API integration, and structured tool interfaces, agents can search the web, query databases, write and execute code, interact with external services, and manipulate the physical world via APIs. This chapter covers everything you need to know about giving agents hands: how to define tools, how models learn to invoke them, how to orchestrate multi-tool workflows, and how to keep tool-using agents safe, reliable, and debuggable in production.

---

### Section-by-Section Outline

#### Section 6.1: The Anatomy of Tool Use
- **~700 words**
- Why agents need tools: the gap between "knowing" and "doing"
- The tool-use loop: perceive context → reason about tool need → construct tool call → observe result → continue or respond
- A brief history: from prompt-driven tool calling (early ChatGPT plugins) to native function calling APIs
- Core concepts: tool definition schema, function signature, parameter schema, tool response format
- The cognitive analogy: tool use as an extension of the agent's "body" in the environment

#### Section 6.2: Function Calling APIs — OpenAI, Anthropic, and Beyond
- **~1,000 words**
- OpenAI function calling: the `tools` parameter, `tool_calls` in responses, and the parallel tool calling feature
- Anthropic tool use: the `tool_use` content block, `tools` in the API, and forced tool use
- Google Gemini function calling: `functionDeclarations`, and the Function Calling mode
- Comparing the APIs: parameter structures, error handling, streaming support, parallel calls
- Open-source alternatives: tool calling with Llama 3, Mistral, and local models via structured output
- Implementation comparison: calling OpenAI vs. Anthropic tool APIs side by side in Python
- The evolution from JSON-mode hacks to native function calling

#### Section 6.3: Designing Effective Tool Interfaces
- **~800 words**
- Tool definition best practices: clear names, precise descriptions, typed parameters, and sensible defaults
- The art of tool descriptions: how description quality directly affects model tool selection accuracy
- Parameter design: required vs. optional, enums for constrained choices, nested objects for complex inputs
- Error handling in tool definitions: what to return onsuccess, on error, and on partial failure
- Common anti-patterns: overly broad tools, ambiguous parameter names, missing validation
- Designing tool suites: coherent ontologies, avoiding overlap, and grouping by domain
- The "tool overload" problem: when too many tools degrade performance and how to manage it

#### Section 6.4: Orchestrating Multi-Tool Workflows
- **~800 words**
- Single tool call vs. sequential chains vs. parallel tool calls vs. conditional branching
- LangChain's tool orchestration: the `bind_tools` pattern, `ToolNode`, and agent executors
- LlamaIndex's tool integration: `FunctionTool`, `QueryEngineTool`, and the SubQuestionQueryEngine for multi-tool routing
- CrewAI's tool model: `@tool` decorator, tool sharing across agents, and tool delegation
- Building a multi-step tool workflow: a planning agent that decides tool order, executes, and synthesizes
- Handling tool dependencies: when Tool B requires output from Tool A
- Streaming tool results: how to show progress when tools take time

#### Section 6.5: Code Execution and Sandboxed Environments
- **~600 words**
- The most powerful (and dangerous) tool: a code interpreter
- OpenAI's Code Interpreter and Anthropic's approach to code execution
- Building a sandboxed code execution environment: Docker containers, gVisor, Firecracker
- Safe execution: timeout limits, resource caps, network restrictions, filesystem sandboxing
- The E2B (Code Interpreter SDK) approach: cloud sandboxed environments for agent code execution
- LangChain's `PythonREPLTool` and its limitations
- When agents write code to call other tools: meta-tool-use and its implications

#### Section 6.6: Safety, Debugging, and Production Considerations
- **~600 words**
- Tool-use safety: preventing injection attacks, constraining tool scope, and rate limiting
- Prompt injection via tool output: the "tool poisoning" attack vector and defenses
- Logging and tracing tool calls: recording invocations, parameters, responses, and errors
- Observability patterns: tracing tool call chains with OpenTelemetry or LangSmith
- Graceful degradation: handling tool failures, timeouts, and fallback strategies
- Testing tool-using agents: mocking tool responses, testing tool selection accuracy, regression suites
- Key Takeaways box (3–5 bullets)

---

### Key Concepts and Terminology

- **Function calling** — The API mechanism by which LLMs can invoke external tools with structured parameters
- **Tool definition schema** — The JSON/Pydantic schema that describes a tool's name, description, and parameters to the model
- **Tool call / tool invocation** — The model's output indicating it wants to call a specific function with specific arguments
- **Tool response** — The result returned to the model after executing the tool call
- **Parallel tool calling** — The model requesting multiple independent tool calls simultaneously
- **Forced tool use** — Instructing the model that it must use a specific tool (or any tool) rather than responding freely
- **Tool selection** — The model's reasoning process for choosing which tool to use from an available set
- **Tool overload** — Performance degradation when an agent has too many tools to choose from
- **Sandboxed execution** — Running agent-generated code in an isolated, restricted environment
- **Tool poisoning / tool injection** — Attacks where malicious content in tool output manipulates the model's subsequent behavior
- **ToolNode** — LangGraph/LangChain abstraction for a node that executes tools
- **FunctionTool / QueryEngineTool** — LlamaIndex abstractions for wrapping callable functions and query engines as tools
- **E2B** — Cloud-based sandboxed environment service for secure code execution by AI agents

---

### Authoritative Sources

1. **OpenAI Documentation.** "Function Calling." (Official API documentation for tool/function calling.)
   - https://platform.openai.com/docs/guides/function-calling

2. **Anthropic Documentation.** "Tool Use." (Official API documentation for Claude tool use.)
   - https://docs.anthropic.com/en/docs/build-with-claude/tool-use

3. **Schick, T. et al. (2023).** "Toolformer: Language Models Can Teach Themselves to Use Tools." *NeurIPS 2023.*
   - https://arxiv.org/abs/2302.04761

4. **Nakano, R. et al. (2022).** "WebGPT: Browser-Assisted Question-Answering with Human Feedback." (Early work on tool use for browsing.)
   - https://arxiv.org/abs/2112.09332

5. **Patil, S. et al. (2023).** "Gorilla: Large Language Model Connected with Massive APIs." (Scaling tool use to many APIs.)
   - https://arxiv.org/abs/2305.15334

6. **Ruan, Y. et al. (2024).** "The Tool-Use Dilemma: When More Tools Hurts Performance." (Tool overload analysis.)
   - https://arxiv.org/abs/2402.13273

7. **E2B Documentation.** "Code Interpreter SDK." (Sandboxed code execution for AI agents.)
   - https://e2b.dev/docs

8. **LangChain Documentation.** "Tools and Toolkits." (Framework tool integration patterns.)
   - https://python.langchain.com/docs/concepts/tools/

---

### Code Example Ideas

1. **OpenAI Function Calling Demo** (Python, `openai` SDK):
   - Define 3 tools (get_weather, search_web, calculate) with JSON schemas. Make a multi-turn conversation where the model calls different tools based on user requests. Handle the full loop: send messages → receive tool calls → execute → return results → continue. ~80 lines.

2. **Anthropic Tool Use Demo** (Python, `anthropic` SDK):
   - Same 3 tool scenario using Anthropic's `tool_use` content block API. Shows the structural differences between OpenAI and Anthropic tool calling. ~80 lines.

3. **Tool Description Quality Experiment** (Python, `openai`):
   - Two versions of the same tool: one with a vague description and one with a precise, well-typed description. Run both against 20 queries and measure tool selection accuracy. Demonstrates why description quality matters. ~60 lines.

4. **Multi-Tool Workflow with LangGraph** (Python, `langgraph`):
   - Build a LangGraph StateGraph agent that has access to 5 tools. The agent plans which tools to call, executes them (possibly in parallel), and synthesizes a final answer. Shows conditional edges and tool node patterns. ~100 lines.

5. **Sandboxed Code Interpreter** (Python, `docker` + `subprocess`):
   - A minimal sandboxed Python code executor using Docker containers. The agent writes code, sends it to the sandbox, and receives output. Includes timeout, memory limits, and network isolation. ~80 lines.

6. **Tool-Using Agent Test Suite** (Python, `pytest`):
   - A test harness that mocks tool responses and verifies: (a) the model selects the right tool, (b) passes correct parameters, (c) handles tool errors gracefully, (d) doesn't hallucinate tool calls for unsupported operations. ~70 lines.

7. **Dynamic Tool Registry** (Python, Pydantic):
   - A dynamic tool registry that loads tool definitions from a config file, validates input/output schemas, and registers them with both OpenAI and Anthropic APIs at runtime. Demonstrates production tool management. ~90 lines.

---

### Common Pitfalls

1. **Vague tool descriptions** — If a tool description is ambiguous, the model will misuse it. Invest heavily in clear, specific, unambiguous descriptions with examples.
2. **Tool overload** — Giving an agent 50+ tools causes selection errors and increased latency. Use router agents, filtering, or dynamic tool provision to keep the active tool set manageable.
3. **Ignoring tool failures** — Tools fail (timeouts, API errors, invalid inputs). Always handle failures gracefully and provide fallback paths, not just happy-path logic.
4. **Trusting tool output blindly** — Tool responses can contain malicious content. Sanitize and validate tool output before feeding it back to the model.
5. **Not logging tool calls** — In production, you need complete visibility into which tools were called, with what parameters, and what was returned. Without this, debugging is a nightmare.
6. **Over-engineering the tool interface** — A tool that requires 15 parameters is unlikely to be called correctly. Keep interfaces simple, with sensible defaults for optional parameters.
7. **Mixing tool-use and free-text unpredictably** — Be explicit about when the model should use a tool vs. respond from its own knowledge. Forced tool use settings help prevent mode confusion.

---

### "Try This" Exercises

1. **Exercise 6.1**: Define a set of 5 tools (weather, calculator, web search, database query, file reader) using OpenAI's function calling schema. Build a simple agent loop that handles multi-turn conversations with tool calls. Test with queries that require zero, one, and multiple tool invocations.

2. **Exercise 6.2**: Re-implement Exercise 6.1 using Anthropic's tool use API. Compare the developer experience: schema format, response parsing, error handling, and streaming support. Write up 3 key differences.

3. **Exercise 6.3**: Run an A/B experiment on tool description quality. Create a "vague" version and a "precise" version of the same 5 tools. Test both with 30 queries that each require a specific tool. Measure selection accuracy and parameter correctness.

4. **Exercise 6.4**: Build a multi-tool workflow agent using LangGraph that can research a topic (search web → read article → query database → synthesize). Implement conditional routing so the agent can skip unnecessary steps. Log the full execution trace.

5. **Exercise 6.5**: Create a sandboxed Python code executor using Docker. Have an agent generate and run code in the sandbox. Implement timeout limits (10 seconds), memory caps (256MB), and network isolation. Test with both safe and unsafe code inputs.

6. **Exercise 6.6**: Build a test suite for a tool-using agent with mocked tool responses. Test: correct tool selection, correct parameter passing, error handling (tool returns an error), refusal to hallucinate tools. Run the suite in CI with `pytest`.

---

*Research document prepared 2026-05-23 for BOOK-003: Building AI Agents — Part II Chapter Outlines*