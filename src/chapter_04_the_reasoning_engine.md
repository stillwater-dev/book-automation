# Chapter 4: The Reasoning Engine

**What You'll Learn:**

- Why raw language generation is not the same as reasoning, and how explicit reasoning techniques bridge that gap
- How to implement chain-of-thought, tree-of-thought, and graph-of-thought reasoning in Python
- How self-reflection and self-consistency improve agent reliability, and when they backfire
- How to evaluate, tune, and productionize reasoning systems with structured frameworks

---

## 4.1 Why Reasoning Matters for Agents

Every capable agent needs a way to think before it acts. While large language models can generate fluent text on demand, raw generation is not the same as reasoning. The difference lies in deliberation — the ability to work through a problem step by step, consider alternatives, catch mistakes, and arrive at a justified conclusion.

Consider what happens when you ask a language model a complex question. Without reasoning, the model produces its answer in a single forward pass, essentially predicting the most likely next tokens. This works well for simple factual queries, but it breaks down on multi-step problems where the answer depends on intermediate calculations, logical deductions, or comparisons. The model can't go back and revise. It can't explore alternatives. It's answering on instinct, not on reflection.

Reasoning bridges the gap between **generation** and **deliberation**. When an agent reasons, it creates an observable trace of its thought process — a sequence of steps that can be inspected, verified, and corrected. This trace transforms the agent from a black-box predictor into something more like a colleague who shows their work.

We can draw a useful distinction between two kinds of reasoning. **Implicit reasoning** is the knowledge encoded in a model's weights — the patterns it learned during training that allow it to produce correct answers without any visible deliberation. When a model correctly answers "What is the capital of France?" it relies on implicit reasoning. **Explicit reasoning**, on the other hand, is the deliberate, visible thought process the model generates at inference time. When a model writes out "Paris is the capital because…" it is engaging in explicit reasoning. For agent systems, we care primarily about explicit reasoning because it gives us three critical capabilities.

First, explicit reasoning enables **error detection and recovery**. When an agent shows its work, we (and the agent itself) can spot mistakes in intermediate steps and correct them before they compound. Second, explicit reasoning supports **decomposition of complex tasks**. A question like "Which is larger, the population of Tokyo or London?" requires multiple steps — retrieving each population, comparing them — and reasoning makes those steps visible and manageable. Third, explicit reasoning provides **auditability**. In production systems, you need to understand why an agent made a particular decision, not just what it decided.

The history of agent reasoning tracks the evolution of language models themselves. Early prompt engineering focused on getting the right output format. Then came the realization that asking models to reason step by step dramatically improved their performance on difficult tasks. This insight spawned a family of techniques — chain-of-thought, tree-of-thought, self-reflection — that we explore in this chapter. Together, these techniques form the reasoning engine: the cognitive core that empowers agents to think, not just respond.

---

## 4.2 Chain-of-Thought (CoT) Prompting

**Chain-of-Thought (CoT)** prompting is the foundational technique for explicit reasoning. Introduced by Wei et al. (2022), CoT works on a simple but powerful principle: if you ask a model to show its work, it produces better answers. Instead of prompting "What is 247 × 13?" and hoping for a direct answer, you prompt the model to reason through the multiplication step by step. The model generates intermediate calculations that lead (more reliably) to the correct result.

There are two main flavors of CoT. **Few-shot CoT** provides the model with exemplars that demonstrate step-by-step reasoning before the target question. Each exemplar shows a question, a chain of reasoning steps, and a final answer. The model learns the pattern and applies it to new problems. **Zero-shot CoT**, introduced by Kojima et al. (2022), takes a simpler approach: you append "Let's think step by step" to your prompt, and the model spontaneously generates reasoning steps without any examples. Zero-shot CoT is remarkably effective for how little effort it requires.

CoT shines on tasks that require mathematical reasoning, logical deduction, or multi-step inference. On the GSM8K math benchmark, CoT prompting improved accuracy from roughly 18% to over 40% on large models, and the gains were even more pronounced on harder tasks. CoT also helps with symbolic reasoning, commonsense questions, and any domain where the answer depends on chaining operations together.

But CoT has real limitations. It produces a single reasoning path — one sequence of steps from problem to answer. If the model takes a wrong turn early in that path, it has no mechanism for backtracking. There's no exploration of alternatives, no verification of intermediate results, and no opportunity to say "that didn't work, let me try another approach." For problems where multiple reasoning strategies exist, or where the best path isn't obvious from the start, a single chain can lock the agent into a suboptimal trajectory.

Let's look at a practical implementation. The following code wraps an LLM call with zero-shot CoT prompting and extracts the reasoning trace and final answer:

```python
import re
from dataclasses import dataclass
from openai import OpenAI

client = OpenAI()

@dataclass
class ReasoningResult:
    reasoning: str
    answer: str

def chain_of_thought(query: str, model: str = "gpt-4") -> ReasoningResult:
    """Apply zero-shot CoT prompting and extract reasoning + answer."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful reasoner. Always show your work "
                    "step by step, then give your final answer on a line "
                    "starting with 'Answer:'."
                ),
            },
            {"role": "user", "content": f"{query}\n\nLet's think step by step."},
        ],
        temperature=0.0,
    )
    
    full_text = response.choices[0].message.content or ""
    
    # Extract the answer from the final "Answer:" line
    match = re.search(r"Answer:\s*(.+)", full_text, re.IGNORECASE)
    answer = match.group(1).strip() if match else full_text.strip()
    reasoning = full_text[: match.start()].strip() if match else fulltext
    
    return ReasoningResult(reasoning=reasoning, answer=answer)

# Example usage
result = chain_of_thought(
    "A baker makes 3 loaves of bread each costing $4 to make. "
    "She sells each for $7. How much profit does she make in total?"
)
print(f"Reasoning:\n{result.reasoning}")
print(f"\nAnswer: {result.answer}")
```

A few practical tips improve CoT quality. First, use **structured formatting** — label each step with "Step 1:", "Step 2:", and so on. This makes traces parseable and helps the model maintain organization. Second, allocate a **scratchpad** — an explicit section of the prompt where the agent can write intermediate calculations, draft partial solutions, and track state. Third, use low temperature (0.0–0.3) for deterministic reasoning tasks. High temperature adds randomness that can destabilize multi-step logic.

> **Common Pitfalls: Treating reasoning traces as truth.** A model can produce fluent, plausible reasoning that leads to wrong conclusions. A well-structured CoT trace looks authoritative even when it contains errors. Always validate the final answer against ground truth or external verification, not just the quality of the reasoning narrative.

### Try This: Exercise 4.1

Implement the `chain_of_thought` function above and test it on 10 GSM8K-style math word problems. Compare accuracy with and without the "Let's think step by step" suffix. Track token usage for both conditions. You'll likely see a 15–30% accuracy improvement on harder problems, at the cost of roughly 2–3× more tokens per query.

---

## 4.3 Advanced Reasoning: Tree-of-Thought, Graph-of-Thought, and Beyond

Chain-of-thought reasoning follows a single path. But many real problems benefit from exploring multiple possibilities, backtracking from dead ends, and combining partial solutions. **Tree-of-Thought (ToT)** reasoning, introduced by Yao et al. (2023), addresses this limitation by framing reasoning as a search problem over a tree of possible thought sequences.

In ToT, the agent generates multiple candidate thoughts at each step, evaluates them, and explores the most promising branches — similar to how a chess player considers several moves before committing. Each thought is a coherent step toward solving the problem, and the agent can explore different branches using breadth-first search (BFS) or depth-first search (DFS) strategies before selecting the best path.

The ToT framework has four key operations. **Generate** produces multiple candidate next-thoughts given the current state. **Evaluate** scores each candidate thought for promise or quality. **Search** explores the tree using BFS (explore all options at each level before going deeper) or DFS (follow one path deeply before backtracking). **Backtrack** abandons unpromising branches and tries alternatives.

Here's a simplified ToT implementation for a numbers game:

```python
from __future__ import annotations
import json
from dataclasses import dataclass, field
from openai import OpenAI

client = OpenAI()

@dataclass
class ThoughtNode:
    thought: str
    state: str
    score: float = 0.0
    children: list[ThoughtNode] = field(default_factory=list)

def generate_thoughts(
    state: str, n: int = 3, model: str = "gpt-4"
) -> list[str]:
    """Generate n candidate next thoughts given the current state."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are solving a reasoning problem. Generate "
                    f"{n} distinct possible next steps. Return a JSON "
                    "list of strings."
                ),
            },
            {"role": "user", "content": f"Current state:\n{state}"},
        ],
        temperature=0.7,
    )
    raw = response.choices[0].message.content or "[]"
    thoughts = json.loads(raw)
    return thoughts[:n]

def evaluate_thought(thought: str, state: str, model: str = "gpt-4") -> float:
    """Score a thought on a 0-1 scale for promise."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Rate how promising this next step is for solving "
                    "the problem. Return only a number between 0 and 1."
                ),
            },
            {
                "role": "user",
                "content": f"State:\n{state}\n\nProposed next step:\n{thought}",
            },
        ],
        temperature=0.0,
    )
    try:
        return float(response.choices[0].message.content.strip())
    except ValueError:
        return 0.0

def tree_of_thought_bfs(
    initial_state: str,
    max_depth: int = 3,
    branch_factor: int = 3,
    beam_width: int = 2,
    model: str = "gpt-4",
) -> str:
    """BFS Tree-of-Thought search with beam search pruning."""
    current_frontier: list[ThoughtNode] = [
        ThoughtNode(thought="", state=initial_state)
    ]
    
    for depth in range(max_depth):
        next_frontier: list[ThoughtNode] = []
        for node in current_frontier:
            candidates = generate_thoughts(
                node.state, n=branch_factor, model=model
            )
            for thought in candidates:
                new_state = f"{node.state}\nStep {depth+1}: {thought}"
                score = evaluate_thought(thought, node.state, model=model)
                child = ThoughtNode(
                    thought=thought, state=new_state, score=score
                )
                node.children.append(child)
                next_frontier.append(child)
        
        # Keep only the top beam_width nodes by score
        next_frontier.sort(key=lambda n: n.score, reverse=True)
        current_frontier = next_frontier[:beam_width]
    
    # Return the state of the highest-scoring leaf
    best = max(current_frontier, key=lambda n: n.score)
    return best.state

# Example: solve a creative reasoning task
result = tree_of_thought_bfs(
    initial_state="Plan a weekend trip to a city you've never visited.",
    max_depth=3,
    branch_factor=3,
    beam_width=2,
)
print(result)
```

**Graph-of-Thought (GoT)**, introduced by Besta et al. (2023), generalizes ToT further by allowing the reasoning structure to be a **directed acyclic graph (DAG)** rather than just a tree. In a graph, thoughts can be merged, refined, and looped back — enabling patterns like combining two partial solutions into a better one, or revising an earlier thought in light of later discoveries. GoT is most useful for tasks like document merging, where you need to combine multiple strands of reasoning and iteratively refine the output.

The trade-off across these methods is straightforward. CoT is fast and cheap — one path, one pass — but can't backtrack or explore. ToT enables exploration and pruning at the cost of significantly more LLM calls (each branch requires generation and evaluation). GoT adds merging and refinement but increases complexity further. In practice, reserve ToT and GoT for problems where the cost of a wrong single-path answer is high — complex planning, creative generation, or tasks with many valid approaches. For straightforward tasks, CoT is usually sufficient.

> **Common Pitfalls: Over-complicating simple tasks.** Not every query needs ToT or self-reflection. A single CoT pass often suffices for straightforward questions. Sophisticated reasoning methods add latency, cost, and sometimes even reduce quality by overthinking simple problems. Start with CoT and escalate only when you observe systematic failures.

### Try This: Exercise 4.2

Build a simplified Tree-of-Thought solver for the Game of 24. Given four numbers, the agent must generate, evaluate, and explore different arithmetic combinations to reach 24. Experiment with BFS vs. DFS strategies. How does the branching factor affect quality vs. cost? You'll find that BFS finds better solutions but uses more compute, while DFS is cheaper but can get stuck in dead ends.

---

## 4.4 Self-Reflection and Self-Critique

The most sophisticated reasoning systems can't just think forward — they need to evaluate and improve their own thinking. **Self-reflection** is the ability of an agent to examine its reasoning, identify flaws, and revise accordingly. This turns a single-pass reasoning process into an iterative loop of generation, critique, and refinement.

The **Reflexion** pattern, introduced by Shinn et al. (2023), embodies this idea. In Reflexion, the agent generates an initial response, receives feedback (either from itself or an external evaluator), and then revises its answer incorporating that feedback. The key insight is that verbal feedback — natural language critiques — is far more useful than a simple binary correct/incorrect signal. An agent that reads "Your calculation of the discount rate ignored the compounding effect" can target that specific error, whereas an agent that only sees "Wrong" has no guidance for improvement.

A complementary technique is **self-consistency**, introduced by Wang et al. (2022). Instead of generating one reasoning path and checking it, self-consistency samples multiple reasoning paths for the same question (using higher temperature), then selects the most consistent answer by majority vote. The intuition: if five different reasoning paths all converge on the same answer, that answer is more likely to be correct. Self-consistency works especially well for mathematical and logical reasoning, where multiple valid solution paths should lead to the same result.

Let's implement a self-reflection loop:

```python
from openai import OpenAI

client = OpenAI()

def reflect_and_revise(
    query: str,
    max_rounds: int = 3,
    model: str = "gpt-4",
) -> tuple[str, list[dict[str, str]]]:
    """Generate an answer, critique it, and revise for up to max_rounds."""
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are a careful reasoner. Think step by step, "
                "then provide your answer."
            ),
        },
        {"role": "user", "content": query},
    ]
    
    # Initial answer
    response = client.chat.completions.create(
        model=model, messages=messages, temperature=0.0
    )
    initial_answer = response.choices[0].message.content or ""
    messages.append({"role": "assistant", "content": initial_answer})
    
    critique_answers = [initial_answer]
    
    for round_num in range(max_rounds):
        # Ask the model to critique its own answer
        messages.append({
            "role": "user",
            "content": (
                "Critique your previous answer. Identify any errors, "
                "missing considerations, or improvements. Be specific. "
                "If the answer is correct and complete, say 'No improvements needed.'"
            ),
        })
        critique = client.chat.completions.create(
            model=model, messages=messages, temperature=0.0
        )
        critique_text = critique.choices[0].message.content or ""
        messages.append({"role": "assistant", "content": critique_text})
        
        if "no improvements needed" in critique_text.lower():
            break
        
        # Revise based on the critique
        messages.append({
            "role": "user",
            "content": (
                "Based on your critique, revise your original answer. "
                "Provide an improved, complete response."
            ),
        })
        revision = client.chat.completions.create(
            model=model, messages=messages, temperature=0.0
        )
        revised_answer = revision.choices[0].message.content or ""
        messages.append({"role": "assistant", "content": revised_answer})
        critique_answers.append(revised_answer)
    
    return critique_answers[-1], messages

# Example
final_answer, trace = reflect_and_revise(
    "A rectangle has a perimeter of 30 and a diagonal of length 13. "
    "What is the area of the rectangle?"
)
print(f"Final answer after reflection: {final_answer}")
```

When does self-reflection help? It shines on structured tasks — math, code, logical deduction — where correctness can be verified and specific errors can be targeted. It's less helpful on open-ended creative tasks, where "better" is subjective and the model's own critique may simply reaffirm its existing preferences. In fact, self-reflection can actively hurt performance through **confirmation bias**: the model critiques within its own blind spots, reinforcing errors rather than catching them. When the model is wrong and doesn't know why, asking it to self-critique often produces a confident (but still wrong) revision.

Self-consistency avoids this trap by collecting independent samples rather than iterating on one path. But it has its own cost: sampling five or ten completions multiplies your token usage by five or ten. Use self-consistency when correctness matters more than cost, and use self-reflection when you need targeted improvements rather than statistical validation.

> **Common Pitfalls: Confirmation bias in self-reflection.** Models tend to critique within their own blind spots. If the model made an error because it misunderstood a concept, self-critique will likely reinforce the misunderstanding. The best self-reflection systems pair model-generated critiques with external verification — unit tests for code, calculators for math, or human review for subjective tasks.

### Try This: Exercise 4.3

Create a self-reflection loop for code generation. Have the agent write a Python function, critique it, and revise. Then evaluate whether the revision cycle actually improves correctness by running the generated code against a test suite. You'll likely find that reflection catches some errors (syntax, missing edge cases) but misses others (logical errors the model "believes" are correct). This discrepancy reveals exactly where external verification becomes essential.

---

## 4.5 Structured Reasoning Frameworks for Production

Ad-hoc prompting gets you started, but production systems need repeatable, testable, and optimizable reasoning structures. Moving from "prompt engineering" to "reasoning engineering" means treating your reasoning pipeline as code — versioned, tested, and optimized.

**LangChain** provides several reasoning abstractions. The original `LLMChain` combined a prompt template with an LLM call and optional output parsing. The current approach uses **LangChain Expression Language (LCEL)**, which offers a more composable, streaming-friendly syntax. LCEL lets you chain operations with the pipe operator: `prompt | llm | output_parser`. You can add CoT reasoning by composing a CoT prompt template with an LLM and a parser that extracts the final answer. LangChain's `SequentialChain` runs multiple reasoning steps in order, passing outputs between them.

**LlamaIndex** takes a different approach, focusing on reasoning over retrieved knowledge. Its **response synthesis modes** control how the model reasons over retrieved context: `refine` iteratively improves the answer as more context arrives, while `compact` condenses context before reasoning. The **sub-question query engine** decomposes a complex question into sub-questions, reasons through each, and synthesizes the results — a built-in CoT-style decomposition over your data.

**DSPy**, developed by Stanford NLP, offers the most opinionated approach to structured reasoning. DSPy treats reasoning as a programming problem. You define **signatures** — declarative specifications of input-output behavior — and **modules** — composable building blocks for reasoning. A signature like `"question -> answer"` or `"document, question -> summary"` specifies what goes in and what comes out, but not how. A teleprompter (optimizer) then searches for the best prompting strategy for each module, using a small training set to automatically tune prompts. This is a significant shift: instead of hand-tuning "Let's think step by step," you let DSPy discover what reasoning strategy works best for your specific task.

```python
import dspy

# Define a reasoning signature
class StepByStepReasoner(dspy.Signature):
    """Reason step by step, then provide the final answer."""
    question: str = dspy.InputField()
    reasoning: str = dspy.OutputField(desc="Step-by-step reasoning")
    answer: str = dspy.OutputField()

# Define a module that uses the signature
class ReasoningModule(dspy.Module):
    def __init__(self) -> None:
        self.prog = dspy.ChainOfThought(StepByStepReasoner)
    
    def forward(self, question: str) -> dspy.Prediction:
        return self.prog(question=question)

# Compile with a teleprompter to optimize prompts
from dspy.teleprompt import BootstrapFewShot

optimizer = BootstrapFewShot(metric=dspy.evaluate.answer_exact_match)
compiled_reasoner = optimizer.compile(
    ReasoningModule(),
    trainset=[
        dspy.Example(question="What is 2+2?", answer="4").with_inputs("question"),
        dspy.Example(question="What is 10*5?", answer="50").with_inputs("question"),
        # ... more training examples
    ],
)

# Use the optimized reasoner
result = compiled_reasoner(question="If a shirt costs $25 and is on 20% sale, what's the price?")
print(result.reasoning)
print(result.answer)
```

Choosing the right level of abstraction depends on your needs. If you're prototyping, raw prompting with zero-shot CoT is the fastest path. If you need composition and orchestration, LangChain's LCEL or LlamaIndex's query engines provide structure without heavy overhead. If you want to systematically optimize reasoning performance, DSPy offers the strongest framework — but it requires a training set and more setup.

Performance tuning matters at every level. Set explicit **token budgets** for reasoning traces to prevent runaway generation. Adjust **temperature** based on your reasoning strategy: low temperature (0.0–0.2) for deterministic reasoning, higher temperature (0.7–1.0) for self-consistency sampling. **Cache thought traces** for common reasoning patterns — if your agent solves the same type of problem repeatedly, storing and reusing reasoning traces saves both tokens and latency.

### Try This: Exercise 4.4

Using DSPy, define a reasoning module for multi-step question answering. Compile it with a teleprompter on a small training set of 10–15 examples. Compare its accuracy against hand-crafted "Let's think step by step" prompts on a held-out test set. You'll likely find that DSPy-optimized prompts outperform hand-crafted ones on domain-specific tasks, because the optimizer discovers prompting strategies tailored to your data.

---

## 4.6 Evaluating Reasoning Quality

Building a reasoning system is only half the battle. You also need to know whether it actually works. Evaluating reasoning quality requires measuring accuracy, consistency, and efficiency across representative tasks.

**Accuracy** is the most straightforward metric: does the agent produce correct answers? But accuracy alone is insufficient. Two systems might both achieve 80% accuracy on a math benchmark, but if one uses 10× more tokens per question, it's not equally practical. **Efficiency** — measured as tokens per correct answer or cost per correct answer — captures this dimension. A cheap, fast system that's slightly less accurate may be preferable to an expensive, slow system with marginally higher accuracy.

**Consistency** measures whether the agent gives the same answer when asked the same question multiple times. An agent that's right 90% of the time but catastrophically wrong 10% of the time is less reliable than one that's consistently 85% correct. Self-consistency voting helps with this, but you should also measure raw consistency as a diagnostic.

Build a **reasoning test suite** that covers multiple task categories: arithmetic, logical deduction, planning, and creative reasoning. For each category, include problems at different difficulty levels. This lets you identify not just overall performance, but specific weaknesses. Your agent might excel at arithmetic but struggle with planning — a pattern you'd miss with a single aggregate accuracy number.

Human evaluation adds another dimension. Have annotators rate not just whether answers are correct, but whether the reasoning traces are sound — whether the agent is "right for the right reasons" or "right for the wrong reasons." An agent that produces correct answers via flawed reasoning will fail on slightly different problems, while an agent with sound reasoning is more likely to generalize.

> **Common Pitfalls: Token budget blowouts.** Tree-of-thought and multi-round reflection can consume enormous token budgets. A single ToT solve with branching factor 3 and depth 4 might make 50+ LLM calls. Always set explicit limits on token budgets and round counts, and monitor cost per query in production.

### Try This: Exercise 4.5

Build a reasoning evaluation harness that tests an agent across three categories: arithmetic, logical deduction, and planning. Track accuracy, token cost, and latency for each category. Run your CoT, ToT, and self-reflection implementations through the harness and compare. You'll see clear trade-offs: CoT is fast and cheap, ToT is expensive but finds better solutions on hard problems, and self-reflection helps most on structured tasks.

---

## Key Takeaways

- **Explicit reasoning is essential for agents.** Raw generation without intermediate steps cannot reliably handle complex, multi-step problems. Techniques like CoT, ToT, and self-reflection give agents the ability to deliberate, backtrack, and improve.
- **Start simple, escalate deliberately.** Begin with zero-shot CoT for most tasks. Move to tree-of-thought or graph-of-thought only when you observe systematic failures on problems that require exploration and backtracking.
- **Self-reflection is powerful but has blind spots.** Models can critique and improve their own work, but they're susceptible to confirmation bias. Pair self-reflection with external verification for the best results.
- **Treat reasoning as engineering, not art.** Production reasoning systems need structure, testing, and optimization. Frameworks like DSPy formalize this, letting you programmatically improve reasoning quality rather than relying on prompt tinkering.
- **Measure everything.** Accuracy, consistency, token cost, and latency form a multi-dimensional quality surface. Optimize for the right trade-off for your application, and build test suites that catch regressions before they reach production.