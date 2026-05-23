# Chapter 5: Memory Systems

**What You'll Learn:**

- Why memory is the foundation of agent identity and how it transforms a stateless model into a persistent, learning entity
- How to implement working memory, episodic memory, semantic memory, and procedural memory — each with distinct storage and retrieval strategies
- How to build a unified memory architecture that coordinates all four memory types in production
- How to avoid common memory design pitfalls like unbounded context, stale knowledge, and retrieval failures

---

## 5.1 Why Agents Need Memory

An agent without memory is trapped in an eternal present — every conversation starts from scratch, every task is undertaken with no recollection of what came before. Memory is what transforms a **stateless** language model into a persistent, learning entity. Without memory, an agent can't remember that it already tried an approach and failed, can't recall a user's preferences from last week, and can't build on accumulated knowledge to improve over time.

The problem runs deeper than convenience. Language models are fundamentally stateless — each API call is independent, with no carryover from the previous one unless you explicitly provide context. Every conversation, every task, every interaction begins with a blank slate. This statelessness is by design: it makes models safe and predictable. But for agents that need to operate over time, learn from experience, and maintain coherent ongoing relationships, statelessness is a fatal limitation.

The cognitive science analogy is useful and imperfect, but it maps well. Human memory researchers identify four primary memory systems. **Working memory** holds what you're actively thinking about right now — the conversation topics, the intermediate results, the current task context. **Episodic memory** stores specific past experiences — what you did last Tuesday, how that project went, what the user said about their preferences. **Semantic memory** contains general knowledge — facts about the world, concepts, and their relationships. **Procedural memory** is knowing how to do things — the learned skills and patterns for performing specific actions. Each type serves a different purpose, and together they enable the rich, context-aware behavior we expect from capable agents.

In agent systems, these memory types translate directly to architectural components. Working memory maps to the prompt's context window — the immediate information available to the model at inference time. Episodic memory maps to a store of past interactions, outcomes, and trajectories, typically implemented with vector databases. Semantic memory maps to a knowledge layer — a retrieval-augmented generation (RAG) system or knowledge graph that provides structured facts. Procedural memory maps to a repertoire of learned tool-use patterns and strategies for common task categories.

Building effective memory systems means making thoughtful choices about each type. What do you store? Where do you store it? How do you retrieve it? When do you forget? These are engineering decisions with real architectural trade-offs. In the following sections, we explore each memory type in depth, then bring them together in a unified architecture.

---

## 5.2 Working Memory and Context Management

**Working memory** is the agent's active context — the information currently available to the model during a reasoning step. If you've ever written a long prompt and watched it get cut off, you've hit the fundamental constraint of working memory: the context window. Every model has a maximum number of tokens it can process in a single call, and everything the agent needs to know right now must fit within that window.

Context windows have grown dramatically — from 4K tokens in early GPT models to 128K+ in newer releases — but they're still finite. And the practical limit is often lower than the theoretical one. Models suffer from the **"lost in the middle"** problem identified by Liu et al. (2023): information in the middle of a long context is less attended to than information at the beginning or end. This means that simply stuffing more context into a prompt doesn't linearly improve recall — there are diminishing returns, and eventually, critical information gets lost.

Managing working memory well requires three strategies. **Summarization** condenses older conversation turns into a shorter summary, freeing context space while preserving key information. **Sliding windows** keep only the most recent N turns in full, dropping older turns entirely. **Selective recall** retrieves only the most relevant information from long-term memory stores, rather than dumping everything into context. In practice, effective systems combine all three.

LangChain provides several built-in memory types for conversation management. `ConversationBufferMemory` stores the full conversation history — simple but eventually exceeds context limits. `ConversationSummaryMemory` automatically summarizes past turns, trading detail for space. `ConversationBufferWindowMemory` keeps only the last K turns, discarding older ones entirely. Each has trade-offs: buffer memory is complete but expensive, summary memory is compact but lossy, and window memory preserves recency but loses all older context.

Let's build a context manager that automatically switches between strategies:

```python
from __future__ import annotations
import tiktoken
from dataclasses import dataclass, field
from openai import OpenAI

client = OpenAI()

@dataclass
class ConversationTurn:
    role: str
    content: str

class MemoryManager:
    """Manages working memory with automatic summarization when context grows too large."""
    
    def __init__(
        self,
        model: str = "gpt-4",
        max_context_tokens: int = 6000,
        summary_threshold: int = 4000,
    ) -> None:
        self.model = model
        self.max_context_tokens = max_context_tokens
        self.summary_threshold = summary_threshold
        self.buffer: list[ConversationTurn] = []
        self.summary: str = ""
        self.encoding = tiktoken.encoding_for_model(model)
    
    def _count_tokens(self, text: str) -> int:
        return len(self.encoding.encode(text))
    
    def _total_tokens(self) -> int:
        """Count total tokens in summary + buffer."""
        tokens = self._count_tokens(self.summary) if self.summary else 0
        for turn in self.buffer:
            tokens += self._count_tokens(turn.content)
        return tokens
    
    def _summarize(self) -> None:
        """Summarize existing buffer and older summary into a new summary."""
        conversation_text = self.summary + "\n" if self.summary else ""
        conversation_text += "\n".join(
            f"{t.role}: {t.content}" for t in self.buffer
        )
        
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Summarize the following conversation, preserving "
                        "key facts, decisions, and user preferences. "
                        "Be concise."
                    ),
                },
                {"role": "user", "content": conversation_text},
            ],
            temperature=0.0,
        )
        self.summary = response.choices[0].message.content or ""
        self.buffer = []  # Clear buffer after summarization
    
    def add_turn(self, role: str, content: str) -> None:
        """Add a conversation turn, summarizing if context gets too large."""
        self.buffer.append(ConversationTurn(role=role, content=content))
        
        if self._total_tokens() > self.summary_threshold:
            self._summarize()
    
    def get_context(self) -> list[dict[str, str]]:
        """Build the context messages list for the LLM."""
        messages: list[dict[str, str]] = []
        if self.summary:
            messages.append({
                "role": "system",
                "content": f"Conversation summary so far:\n{self.summary}",
            })
        for turn in self.buffer:
            messages.append({"role": turn.role, "content": turn.content})
        return messages
    
    @property
    def token_count(self) -> int:
        return self._total_tokens()
```

The `MemoryManager` tracks token usage and automatically summarizes when the context approaches its limit. The summary preserves key information while freeing space for new turns. This pattern — buffer until full, then summarize — is a practical default that handles the most common context management challenge.

LlamaIndex offers similar capabilities through its chat memory buffers and condensing strategies. The key principle across all frameworks is the same: you can't fit infinite context into a finite window, so you must decide what to keep, what to compress, and what to discard.

> **Common Pitfalls: Throwing everything into context.** Dumping all available memory into every prompt wastes tokens and degrades performance. Models attend less effectively when context is bloated with irrelevant information. Be selective about what to retrieve and include. A focused context window with 3 highly relevant turns outperforms a cluttered one with 30 marginally relevant turns.

### Try This: Exercise 5.1

Build a conversation manager using the `MemoryManager` class above. Set `max_context_tokens=4000` and `summary_threshold=3000`. Run a 15-turn conversation and observe when summarization triggers. Compare the quality of responses with full buffer memory vs. summarized memory. You should notice that summarized responses remain coherent while fitting within context limits, though they may lose fine-grained details from early turns.

---

## 5.3 Episodic Memory — Learning from Experience

**Episodic memory** stores specific past experiences — not generalized knowledge, but records of what happened, what the agent did, and what the outcome was. When an agent encounters a task similar to one it has handled before, episodic memory allows it to recall the relevant episode and adapt its approach accordingly. This is how agents learn from experience without retraining their underlying model.

Episodic memory is most valuable for three use cases. **Similar-task recall**: when a new task arrives, retrieve episodes where the agent faced something similar and use those outcomes to guide the current approach. **Failure avoidance**: remember which approaches failed, so the agent doesn't repeat the same mistakes. **User preference persistence**: recall what a specific user liked or disliked in past interactions and tailor future responses accordingly.

The core data structure of an episodic memory store is a tuple: `(task, approach, outcome, lessons)`. The task describes the situation, the approach describes what the agent did, the outcome records whether it succeeded or failed, and the lessons capture what was learned. Embedding these tuples enables semantic similarity search — when a new task arrives, you can retrieve the most relevant past episodes by comparing embeddings.

Here's an implementation using ChromaDB for vector storage:

```python
from __future__ import annotations
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import chromadb
from chromadb.utils import embedding_functions

@dataclass
class Episode:
    task: str
    approach: str
    outcome: str  # "success" or "failure"
    lessons: str
    timestamp: datetime = field(default_factory=datetime.now)
    importance: float = 1.0  # 0.0 to 1.0
    id: str = field(default_factory=lambda: str(uuid.uuid4()))

class EpisodicMemoryStore:
    """Stores and retrieves past task episodes using vector similarity search."""
    
    def __init__(self, collection_name: str = "episodic_memory") -> None:
        self.client = chromadb.Client()
        self.embedding_fn = (
            embedding_functions.DefaultEmbeddingFunction()
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
        )
        self.decay_rate: float = 0.01  # Importance decay per day
    
    def store(self, episode: Episode) -> None:
        """Store an episode in the vector database."""
        doc = (
            f"Task: {episode.task}\n"
            f"Approach: {episode.approach}\n"
            f"Outcome: {episode.outcome}\n"
            f"Lessons: {episode.lessons}"
        )
        self.collection.add(
            ids=[episode.id],
            documents=[doc],
            metadatas=[{
                "outcome": episode.outcome,
                "importance": episode.importance,
                "timestamp": episode.timestamp.isoformat(),
            }],
        )
    
    def retrieve(
        self,
        query: str,
        n_results: int = 5,
        min_importance: float = 0.3,
    ) -> list[Episode]:
        """Retrieve relevant past episodes based on semantic similarity."""
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results * 2,  # Over-fetch to filter
        )
        
        episodes: list[Episode] = []
        if not results["ids"] or not results["ids"][0]:
            return episodes
        
        for i, doc in enumerate(results["documents"][0]):
            meta = results["metadatas"][0][i]
            # Apply time-based importance decay
            stored_time = datetime.fromisoformat(meta["timestamp"])
            days_old = (datetime.now() - stored_time).days
            decayed_importance = meta["importance"] * (
                1.0 / (1.0 + self.decay_rate * days_old)
            )
            
            if decayed_importance >= min_importance:
                # Parse the document back into an Episode
                lines = doc.split("\n")
                episode = Episode(
                    task=lines[0].replace("Task: ", ""),
                    approach=lines[1].replace("Approach: ", ""),
                    outcome=meta["outcome"],
                    lessons=lines[3].replace("Lessons: ", ""),
                    importance=decayed_importance,
                    id=results["ids"][0][i],
                )
                episodes.append(episode)
        
        # Sort by relevance-adjusted importance and return top n
        episodes.sort(key=lambda e: e.importance, reverse=True)
        return episodes[:n_results]

# Example usage
memory = EpisodicMemoryStore()

# Store a past episode
memory.store(Episode(
    task="Deploy a Python FastAPI service to AWS",
    approach="Used Docker containerization with ECS Fargate",
    outcome="success",
    lessons="Container-based deployment on Fargate is reliable "
            "for FastAPI services. Health checks are essential.",
    importance=0.9,
))

# Later, when facing a similar task
results = memory.retrieve(
    "Deploy a Python web service to cloud infrastructure"
)
for ep in results:
    print(f"Past experience: {ep.task} -> {ep.outcome}")
    print(f"Lessons: {ep.lessons}")
```

Forgetting is as important as remembering. Unbounded memory accumulation slows retrieval, increases cost, and fills the store with outdated or trivial episodes. **Importance scoring** assigns each episode a salience value based on outcome significance, user feedback, and task complexity. **Decay functions** gradually reduce the relevance of older episodes, ensuring that recent, relevant experiences surface first. The Generative Agents work by Park et al. (2023) demonstrated an elegant approach to this: agents continuously stream observations to a memory log, retrieve relevant memories based on recency, importance, and relevance, and periodically synthesize higher-level reflections that get stored in a separate semantic memory.

> **Common Pitfalls: Storing without indexing.** A memory store without good retrieval is just an expensive log. If you store thousands of episodes but can't efficiently find the relevant ones when needed, the memory is useless. Design your indexing and retrieval strategy before choosing a storage backend. Semantic similarity search with embedding-based retrieval is the most effective general approach.

### Try This: Exercise 5.2

Implement an episodic memory store using ChromaDB. Store 20 past task outcomes from different domains (coding, writing, analysis). Then test retrieval accuracy by presenting 10 similar-but-not-identical tasks and checking whether the agent recalls the most relevant past episode. Experiment with importance scoring and decay rates to see how they affect retrieval relevance over time.

---

## 5.4 Semantic Memory — Structured Knowledge

While episodic memory stores specific experiences, **semantic memory** stores generalized knowledge — facts, concepts, and their relationships. It's the difference between "I deployed a FastAPI service to AWS last week" (episodic) and "FastAPI is a Python web framework designed for building APIs" (semantic). Semantic memory gives the agent a knowledge base that doesn't depend on personal experience.

**Retrieval-Augmented Generation (RAG)** is the dominant pattern for implementing semantic memory in agent systems. RAG works in three stages. **Index**: ingest documents, chunk them, embed each chunk, and store the embeddings in a vector database. **Retrieve**: when a query arrives, embed it and find the most similar document chunks. **Generate**: pass the retrieved chunks as context to the LLM and generate a response grounded in that knowledge.

The quality of a RAG system depends heavily on decisions made at each stage. **Chunking strategy** — how documents are split into retrievable pieces — significantly affects retrieval quality. Small chunks (256–512 tokens) provide precise retrieval but may miss broader context. Large chunks (1024+ tokens) preserve context but may dilute relevance. Overlapping chunks, parent-document strategies (retrieving small chunks but returning their parent documents), and semantic chunking (splitting at topic boundaries rather than fixed sizes) all address this trade-off in different ways.

**Embedding model selection** matters too. A good embedding model captures semantic similarity — "What is the capital of France?" should be close to "Paris is the capital city of France." OpenAI's text-embedding-3-small, Cohere's embed-v3, and open-source alternatives like BGE and E5 all perform well, but they differ in cost, latency, and multilingual capability.

LlamaIndex excels at semantic memory construction. It offers multiple index types — vector indexes for similarity search, keyword indexes for exact matching, and **knowledge graph indexes** that extract entities and relationships from documents. For many applications, combining vector search with knowledge graph retrieval provides the best of both worlds: vector search finds topically relevant passages, while the knowledge graph provides structured, relational context.

```python
from llama_index.core import (
    VectorStoreIndex,
    KnowledgeGraphIndex,
    SimpleDirectoryReader,
    Settings,
)
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# Configure LlamaIndex
Settings.llm = OpenAI(model="gpt-4")
Settings.embed_model = OpenAIEmbedding()

# Load and index documents
documents = SimpleDirectoryReader("data/").load_data()

# Build vector index for semantic search
vector_index = VectorStoreIndex.from_documents(documents)

# Build knowledge graph index for relational queries
kg_index = KnowledgeGraphIndex.from_documents(
    documents,
    max_triplets_per_chunk=10,
)

# Query the vector index
query_engine = vector_index.as_query_engine(
    similarity_top_k=3,
    response_mode="tree_summarize",
)
response = query_engine.query(
    "What are the key components of an AI agent?"
)
print(response)

# Query the knowledge graph for relational questions
kg_query = kg_index.as_query_engine(
    include_text=True,
    response_mode="tree_summarize",
)
kg_response = kg_query.query(
    "How does the reasoning engine relate to memory systems?"
)
print(kg_response)
```

Beyond vanilla RAG, **structured semantic memory** uses knowledge graphs (Neo4j, NetworkX) to store entities and relationships explicitly. A knowledge graph can answer questions like "What tools are available for database access?" that would be difficult to answer from unstructured text alone. It also enables multi-hop reasoning: finding a path from one concept to another through intermediate relationships.

Keeping semantic memory fresh is an ongoing challenge. Knowledge becomes stale — APIs change, libraries update, best practices evolve. **Incremental updating** adds new documents without rebuilding the entire index. **Stale knowledge detection** identifies outdated information by tracking document age, checking for contradictions between stored and retrieved knowledge, and flagging entries for review. Build in mechanisms for periodic re-indexing and human review of high-importance knowledge.

> **Common Pitfalls: Confusing memory types.** Episodic memory (specific past events) serves different needs than semantic memory (generalized knowledge). Don't use one where the other is needed. If your agent needs to remember "what happened last time," use episodic. If it needs to know "what is true about X," use semantic. Many production systems need both.

### Try This: Exercise 5.3

Create a simple knowledge graph from a set of articles using LlamaIndex's `KnowledgeGraphIndex`. Query it alongside a vector index and compare retrieval quality for factual questions ("What is X?") vs. relational questions ("How does X relate to Y?"). You should find that the knowledge graph excels at relational queries while the vector index handles topical queries better, demonstrating why combining both yields the best results.

---

## 5.5 Procedural Memory — Learned Skills and Tool Patterns

**Procedural memory** is knowledge of how to perform actions — the agent's repertoire of "how to" skills and tool-use patterns. When you learn to ride a bicycle, you don't memorize a set of facts about cycling. You develop a procedural memory — a pattern of motor skills that you can execute without conscious deliberation. In agent systems, procedural memory works similarly: it stores successful patterns of tool use, decision sequences, and task strategies that the agent can invoke without reasoning from scratch every time.

The concept draws from **case-based reasoning**, a well-established AI paradigm where new problems are solved by recalling similar past cases and adapting their solutions. An agent that has successfully used a web search tool followed by a summarization tool to answer research questions should remember that procedure and apply it to similar tasks, rather than reasoning through the entire tool selection process again.

Procedural memory is implemented as a procedure bank — a store of `(task_type, tool_sequence, success_rate)` entries that records which tool sequences worked for which types of tasks. When a new task arrives, the agent queries the procedure bank for similar task types, retrieves the most successful procedures, and either follows them directly or adapts them to the current situation.

```python
from __future__ import annotations
import json
import sqlite3
from dataclasses import dataclass
from typing import Any

@dataclass
class Procedure:
    task_type: str
    tool_sequence: list[str]
    success_rate: float
    parameters: dict[str, Any]
    use_count: int = 0

class ProcedureBank:
    """Stores and retrieves learned tool-use procedures."""
    
    def __init__(self, db_path: str = "procedures.db") -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS procedures (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_type TEXT NOT NULL,
                tool_sequence TEXT NOT NULL,
                success_rate REAL NOT NULL,
                parameters TEXT NOT NULL,
                use_count INTEGER DEFAULT 0
            )
        """)
        self.conn.commit()
    
    def store(self, procedure: Procedure) -> int:
        """Save a procedure to the bank."""
        cursor = self.conn.execute(
            """INSERT INTO procedures 
               (task_type, tool_sequence, success_rate, parameters, use_count)
               VALUES (?, ?, ?, ?, ?)""",
            (
                procedure.task_type,
                json.dumps(procedure.tool_sequence),
                procedure.success_rate,
                json.dumps(procedure.parameters),
                procedure.use_count,
            ),
        )
        self.conn.commit()
        return cursor.lastrowid
    
    def retrieve(
        self, task_type: str, top_k: int = 3
    ) -> list[Procedure]:
        """Find the most successful procedures for a given task type."""
        cursor = self.conn.execute(
            """SELECT task_type, tool_sequence, success_rate, 
                      parameters, use_count
               FROM procedures
               WHERE task_type LIKE ?
               ORDER BY success_rate DESC, use_count DESC
               LIMIT ?""",
            (f"%{task_type}%", top_k),
        )
        results = []
        for row in cursor.fetchall():
            results.append(Procedure(
                task_type=row[0],
                tool_sequence=json.loads(row[1]),
                success_rate=row[2],
                parameters=json.loads(row[3]),
                use_count=row[4],
            ))
        return results
    
    def update_success_rate(
        self, task_type: str, tool_sequence: list[str], success: bool
    ) -> None:
        """Update the success rate of a procedure after an outcome."""
        seq_json = json.dumps(tool_sequence)
        cursor = self.conn.execute(
            "SELECT success_rate, use_count FROM procedures "
            "WHERE task_type=? AND tool_sequence=?",
            (task_type, seq_json),
        )
        row = cursor.fetchone()
        if row:
            old_rate, count = row
            new_count = count + 1
            new_rate = (
                (old_rate * count + (1.0 if success else 0.0)) 
                / new_count
            )
            self.conn.execute(
                """UPDATE procedures 
                   SET success_rate=?, use_count=?
                   WHERE task_type=? AND tool_sequence=?""",
                (new_rate, new_count, task_type, seq_json),
            )
            self.conn.commit()

# Example usage
bank = ProcedureBank()

# Store a learned procedure
bank.store(Procedure(
    task_type="research_summary",
    tool_sequence=["web_search", "filter_results", "summarize"],
    success_rate=0.85,
    parameters={"max_results": 5, "summary_length": "brief"},
))

# Later, retrieve procedures for a similar task
procedures = bank.retrieve("market_research")
for proc in procedures:
    print(f"Task type: {proc.task_type}")
    print(f"Tools: {' → '.join(proc.tool_sequence)}")
    print(f"Success rate: {proc.success_rate:.0%}")
```

Procedural memory also connects to **few-shot procedure libraries** — curated collections of exemplars for common task categories. These are like well-documented recipes: the agent doesn't need to figure out from scratch how to handle a common task type, it can follow a proven sequence. Over time, as the agent gains experience, its procedure bank grows and its success rates become more reliable, enabling increasingly effective action with less deliberation.

A note on the relationship to fine-tuning: at the extreme, the most durable form of procedural memory is **fine-tuning** the model itself — baking successful patterns directly into the model weights. Fine-tuning is powerful but expensive, requires significant data, and creates a static snapshot. Procedural memory in the form of a procedure bank is lighter, more dynamic, and easier to update. For most production systems, start with a procedure bank and reserve fine-tuning for cases where you have hundreds or thousands of consistent patterns worth encoding permanently.

### Try This: Exercise 5.4

Build a procedure bank using the `ProcedureBank` class above. Populate it with 10 procedures across different task types (research, coding, analysis). Simulate 20 task invocations where the agent retrieves and uses procedures, then updates success rates based on simulated outcomes. After the simulation, examine which procedures have the highest and lowest success rates. How does the success rate stabilize over time?

---

## 5.6 Putting It All Together — A Unified Memory Architecture

No single memory type is sufficient on its own. Working memory provides immediate context but has limited capacity. Episodic memory provides experience but not general knowledge. Semantic memory provides knowledge but not task-specific skills. Procedural memory provides skills but only for previously encountered patterns. A complete agent needs all four, coordinated by a **memory controller** that routes information to the appropriate store and retrieves it when needed.

The unified architecture works as follows. When the agent observes something new, the memory controller decides what to store and where. Conversational context goes to working memory. Task outcomes and their lessons go to episodic memory. Factual knowledge goes to semantic memory. Successful tool-use patterns go to procedural memory. This routing isn't always clean — a complex observation might span multiple stores — but the controller makes reasonable defaults.

When the agent needs to reason about a problem, the controller retrieves from all relevant stores. Working memory provides the current conversation context. Episodic memory provides relevant past experiences. Semantic memory provides relevant knowledge. Procedural memory provides suggested approaches. The controller assembles the most relevant information from each store into a focused context window that fits within token limits.

**Memory consolidation** is the process of transferring information from working memory to long-term stores. Just as human sleep consolidates short-term memories into long-term ones, an agent should periodically review working memory, extract key information, and store it in the appropriate long-term store. A conversation summary goes to episodic memory. Facts extracted from the conversation go to semantic memory. Successful task approaches go to procedural memory. Without consolidation, working memory overflows or gets summarized away, losing valuable information.

Here's a sketch of the unified architecture:

```python
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

@dataclass
class MemoryQuery:
    query: str
    context: dict[str, Any] = field(default_factory=dict)

@dataclass
class MemoryResult:
    content: str
    source: str  # "working", "episodic", "semantic", "procedural"
    relevance: float

class UnifiedMemory:
    """Coordinates working, episodic, semantic, and procedural memory."""
    
    def __init__(
        self,
        working_memory: MemoryManager,
        episodic_memory: EpisodicMemoryStore,
        procedure_bank: ProcedureBank,
        # semantic_memory would be a RAG index in practice
    ) -> None:
        self.working = working_memory
        self.episodic = episodic_memory
        self.procedures = procedure_bank
        # self.semantic = semantic_memory  # RAG index
    
    def store_observation(self, observation: str, metadata: dict[str, Any]) -> None:
        """Route an observation to the appropriate memory store."""
        # Working memory always gets the current context
        self.working.add_turn("user", observation)
        
        # Episodic memory stores significant interactions
        if metadata.get("outcome"):
            from datetime import datetime
            self.episodic.store(Episode(
                task=metadata.get("task", observation),
                approach=metadata.get("approach", ""),
                outcome=metadata["outcome"],
                lessons=metadata.get("lessons", ""),
                importance=metadata.get("importance", 0.5),
                timestamp=datetime.now(),
            ))
        
        # Procedural memory stores successful tool sequences
        if metadata.get("tool_sequence") and metadata.get("outcome") == "success":
            self.procedures.store(Procedure(
                task_type=metadata.get("task_type", "general"),
                tool_sequence=metadata["tool_sequence"],
                success_rate=1.0,
                parameters=metadata.get("params", {}),
            ))
    
    def retrieve(
        self, query: str, top_k: int = 3
    ) -> list[MemoryResult]:
        """Retrieve relevant information from all memory stores."""
        results: list[MemoryResult] = []
        
        # Working memory: recent conversation context
        # (would extract relevant turns in practice)
        results.append(MemoryResult(
            content="Recent conversation context",
            source="working",
            relevance=0.9,
        ))
        
        # Episodic memory: similar past experiences
        episodes = self.episodic.retrieve(query, n_results=top_k)
        for ep in episodes:
            results.append(MemoryResult(
                content=f"Past experience: {ep.task} → {ep.outcome}. "
                        f"Lessons: {ep.lessons}",
                source="episodic",
                relevance=ep.importance,
            ))
        
        # Procedural memory: suggested approaches
        task_type = query[:50]  # Simplified task type extraction
        procedures = self.procedures.retrieve(task_type, top_k=top_k)
        for proc in procedures:
            results.append(MemoryResult(
                content=f"Suggested approach: {' → '.join(proc.tool_sequence)} "
                        f"(success rate: {proc.success_rate:.0%})",
                source="procedural",
                relevance=proc.success_rate,
            ))
        
        # Sort by relevance and return top entries
        results.sort(key=lambda r: r.relevance, reverse=True)
        return results[:top_k * 2]
    
    def consolidate(self) -> None:
        """Transfer working memory to long-term stores."""
        # Trigger summarization in working memory
        self.working._summarize()
        # In a full implementation, extract facts for semantic memory,
        # store episodes for episodic memory, etc.
```

**Cross-memory retrieval** is where the architecture really shines. When a user asks "How should I handle this customer's complaints?", the unified memory retrieves recent conversation context from working memory, past customer interactions from episodic memory, company policies from semantic memory, and successful complaint-handling procedures from procedural memory. Each type contributes a different kind of knowledge, and together they provide rich, actionable context.

The key design decisions for a unified memory system are **what to store** (be selective — not everything is worth remembering), **where to store it** (route observations to the correct store), **how to retrieve it** (use appropriate retrieval strategies for each store), and **when to forget** (implement decay, importance scoring, and capacity limits). Getting these decisions right is far more important than choosing a particular database or framework.

### Try This: Exercise 5.5

Build the unified memory architecture outlined above. Wire up working, episodic, and procedural memory stores behind a single `retrieve(query)` method. Test with a customer support scenario: the agent receives a complaint, retrieves relevant past interactions (episodic), product knowledge (semantic), and successful resolution procedures (procedural). Observe how combining information from multiple memory types produces richer, more useful context than any single store alone.

---

## Key Takeaways

- **Agents need multiple memory types working together.** Working memory handles immediate context, episodic memory stores experiences, semantic memory provides knowledge, and procedural memory holds learned skills. No single type is sufficient on its own.
- **Context windows are finite and must be managed.** Use summarization, sliding windows, and selective retrieval to keep working memory focused. Models attend less to the middle of long contexts — don't just dump everything in.
- **Store selectively, retrieve precisely.** Not every interaction is worth remembering. Invest in good retrieval (semantic similarity search, importance scoring, recency weighting) before worrying about storage. A memory you can't find is a memory you don't have.
- **Consolidation is essential.** Transfer valuable information from working memory to long-term stores before it gets summarized away or lost. Periodic consolidation ensures that important experiences, facts, and procedures persist.
- **Forgetting is a feature, not a bug.** Unbounded memory accumulation degrades performance and increases cost. Implement importance-based decay, capacity limits, and periodic cleanup. The goal isn't to remember everything — it's to remember the right things.