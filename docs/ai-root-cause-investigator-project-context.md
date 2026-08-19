# AI Root Cause Investigation Assistant
## Project Context, Setup and Implementation Roadmap

> **Project goal:** Build an AI application that investigates application incidents using logs and stack traces. The project will start with core RAG implemented manually, then progressively evolve into a better retrieval system, LangChain-based pipeline, tool-enabled investigation system, LangGraph workflow, and a more complete application.
>
> **Important learning principle:** We will not add a technology just to put it on the project. Every new technology should solve a limitation we encounter in the previous implementation.

---

# 1. Final Project Vision

The application will help answer questions such as:

- Why did the application fail?
- What is the most likely root cause?
- What errors occurred before the failure?
- Which service or component appears responsible?
- What evidence supports the conclusion?
- What should an engineer investigate next?
- Has a similar incident happened before? *(later phase)*
- Is external information needed to investigate this issue? *(later/optional phase)*

The application must distinguish between:

1. **Observed evidence** — directly found in logs/stack traces.
2. **Likely cause / hypothesis** — an inference based on evidence.
3. **Confirmed root cause** — only when sufficient evidence or later user confirmation exists.

The AI must **not confidently invent a root cause when the evidence does not support it**.

---

# 2. Initial Scope

## Required input for the first versions

Only two data types are required:

```text
Logs
Stack traces
```

Example:

```text
incident/
├── application.log
├── error.log
└── stacktrace.txt
```

Later, the project can optionally support:

```text
Configuration files
Documentation
Past incidents
Runbooks
External web search
```

These are **not required to start**.

---

# 3. High-Level End-to-End Flow

## Data ingestion

```text
Logs + Stack Traces
        ↓
Read files
        ↓
Parse / normalize text
        ↓
Split into meaningful chunks
        ↓
Create embeddings
        ↓
Store vectors + metadata
        ↓
Vector Database
```

## Investigation / question flow

```text
User asks a question
        ↓
Convert question to embedding
        ↓
Search Vector Database
        ↓
Retrieve relevant evidence
        ↓
Build prompt with evidence
        ↓
LLM analyzes evidence
        ↓
Generate investigation result
        ↓
Return:
- Summary
- Evidence
- Likely cause
- Confidence / uncertainty
- Recommended next steps
```

Later this will evolve into more intelligent conditional workflows.

---

# 4. Proposed Technology Stack

## Core language and environment

- **Python**
- **uv** for project and dependency management
- Virtual environment managed through `uv`

## Local AI

Initially:

- **Ollama**
- Start with a suitable **Qwen** model after checking local machine capability
- Embedding model through Ollama or another local embedding model

We will keep the LLM layer configurable so we can later experiment with:

- Qwen
- Llama
- Other local Ollama models
- Optional cloud/free-tier models

The first version should preferably remain local so we can clearly understand the RAG pipeline without API pricing or rate-limit issues.

## Vector Database

We will choose one during setup:

- **ChromaDB** — easier for an initial local project
- **Qdrant** — stronger option as the project becomes more advanced

### Initial recommendation

Start with **ChromaDB** for simplicity, unless we decide Qdrant's filtering capabilities are useful from the beginning.

## Future technologies

- LangChain
- LangGraph
- FastAPI
- Optional UI: Streamlit initially, or another frontend later
- SQLite/PostgreSQL for application/incident persistence if required
- Evaluation and observability tools in later phases

---

# 5. Project Folder Direction

The exact structure may evolve, but we should aim for something similar to:

```text
ai-root-cause-investigator/
│
├── data/
│   ├── raw/
│   │   ├── logs/
│   │   └── stack_traces/
│   └── processed/
│
├── src/
│   ├── ingestion/
│   ├── parsing/
│   ├── chunking/
│   ├── embeddings/
│   ├── vector_store/
│   ├── retrieval/
│   ├── llm/
│   ├── investigation/
│   └── utils/
│
├── tests/
│
├── scripts/
│
├── docs/
│   └── project-context.md
│
├── pyproject.toml
├── README.md
└── .gitignore
```

We will keep the code modular. Even in early phases, we should avoid putting the entire application into one Python file.

---

# 6. Implementation Roadmap

We will use the following phases.

---

## Phase 0 — Setup and Understanding the Environment

### Goal

Prepare the local development environment before implementing AI logic.

### We will do

1. Install/check Python.
2. Install/check `uv`.
3. Create the project.
4. Create and understand `pyproject.toml`.
5. Set up Git and `.gitignore`.
6. Install/check Ollama.
7. Download and test the selected local LLM.
8. Download/test the selected embedding model.
9. Install and test the vector database library.
10. Create a simple project structure.
11. Make one basic Python script that successfully calls the local LLM.

### Output

By the end of Phase 0:

```text
Python application
       ↓
Successfully calls Ollama
       ↓
Gets a local LLM response
```

And separately:

```text
Text
 ↓
Embedding model
 ↓
Embedding vector
```

We should understand these independently before building RAG.

### Important learning

Understand:

- What `uv` does.
- How dependencies are managed.
- What an LLM is.
- What an embedding is.
- Difference between a generation model and an embedding model.
- What Ollama provides.
- Why the LLM and vector database are separate components.

---

## Phase 1 — Prepare Incident Data and Build the Core Pipeline

### Goal

Build the first working application with synthetic logs and stack traces.

### We will do

1. Create a small fictional incident dataset.
2. Include normal logs, warnings and errors.
3. Include one or more stack traces.
4. Read files using Python.
5. Inspect the raw text.
6. Create basic metadata where possible.

Possible metadata:

```json
{
  "source_type": "log",
  "filename": "application.log"
}
```

For logs, later we may extract:

```json
{
  "timestamp": "...",
  "level": "ERROR",
  "service": "order-service"
}
```

### Example synthetic incident

```text
10:00:01 INFO  Received order request
10:00:03 INFO  Connecting to database
10:00:08 WARN  Database connection slow
10:00:13 ERROR Failed to save order
10:00:13 ERROR ConnectionPoolTimeoutException
```

And an associated stack trace.

### Output

A Python ingestion pipeline that can load our incident files into structured Python objects.

### Important learning

Understand the raw data before involving AI.

---

## Phase 2 — Chunking and Embeddings

### Goal

Convert incident data into searchable vector representations.

### We will do

1. Decide how to split logs and stack traces.
2. Implement basic chunking ourselves.
3. Preserve useful metadata.
4. Generate embeddings for each chunk.
5. Inspect embedding dimensions and vectors.
6. Store chunk text + metadata + embedding.

### Important question

We should **not blindly use the same chunking strategy for every data type**.

For example:

- Logs may need grouping by time/event/request.
- Stack traces may need to remain together or be split carefully.

We will start simple and improve later based on results.

### Output

```text
Raw logs / stack traces
        ↓
Chunks
        ↓
Embeddings
```

### Important learning

Understand:

- Why raw LLM prompting is not enough for large files.
- What chunking does.
- Why chunk boundaries matter.
- What embeddings represent.
- Why similar meaning can produce similar vectors.

---

## Phase 3 — Vector Database and Core RAG

### Goal

Build the first complete RAG system manually.

### Flow

```text
User Question
      ↓
Embedding Model
      ↓
Question Vector
      ↓
Vector Similarity Search
      ↓
Top-K Relevant Chunks
      ↓
Prompt Construction
      ↓
Local LLM
      ↓
Answer
```

### We will implement

1. Initialize the vector database.
2. Store chunk embeddings.
3. Query the database.
4. Retrieve top-K chunks.
5. Print retrieved chunks before calling the LLM.
6. Build the prompt manually.
7. Send evidence + question to Ollama.
8. Return an answer.

### Investigation prompt behavior

The LLM should return something like:

```text
Summary:
...

Observed Evidence:
- ...

Likely Cause:
...

Confidence / Uncertainty:
...

Recommended Next Steps:
- ...
```

### Output

Our first fully working local AI Root Cause Investigation Assistant.

### Important learning

This is the key phase where we understand **RAG from scratch**:

```text
Retrieval
+
Augmented context
+
Generation
=
RAG
```

We should know exactly what every step does before introducing LangChain.

---

# Phase 4 — Better RAG and Retrieval Quality

### Goal

Identify weaknesses in basic RAG and improve them.

This phase may be considered an extension of Phase 3, but we keep it separate for learning and comparison.

### Problems we may encounter

- Irrelevant chunks are retrieved.
- Important logs are split apart.
- A query retrieves only errors but misses events leading to the error.
- Similar words are not always enough to retrieve the best evidence.
- Too much context is sent to the LLM.
- The model makes conclusions with weak evidence.

### Improvements we can experiment with

1. Better chunking.
2. Metadata extraction.
3. Metadata filtering.
4. Different chunk sizes.
5. Different overlap strategies where appropriate.
6. Top-K tuning.
7. Similarity threshold experiments.
8. Query rewriting later if needed.
9. Reranking later if useful.
10. Better prompts.
11. Explicit evidence citations.
12. Confidence/uncertainty handling.

### Example metadata-aware retrieval

Instead of only:

```text
semantic similarity search
```

we may later support:

```text
service = order-service
AND
level = ERROR
AND
time range near incident
```

plus semantic retrieval.

### Output

A measurable comparison:

```text
Basic RAG
vs
Improved RAG
```

### Important learning

We should document **what problem caused each improvement**.

Example:

> Basic fixed-size chunks separated a warning from the error that followed. We changed the strategy to preserve related events.

This project history will be valuable for explaining the project in interviews.

---

# Phase 5 — Evaluation

### Goal

Do not assume the system is good just because an answer sounds convincing.

### We will create

A small test dataset with:

- Incident data
- Questions
- Expected evidence
- Expected root cause or likely answer

Example:

```text
Question:
Why did orders fail?

Expected evidence:
ConnectionPoolTimeoutException
Slow DB connection warning

Expected conclusion:
Database connection pool exhaustion is likely.
```

### We will evaluate

1. Was relevant evidence retrieved?
2. Did the answer use actual evidence?
3. Did the model hallucinate?
4. Did it overstate confidence?
5. Did changes improve or worsen retrieval?

### Output

A small repeatable evaluation suite.

### Important learning

RAG systems require evaluation of both:

```text
Retrieval quality
+
Generation quality
```

---

# Phase 6 — Refactor Selected Components with LangChain

### Goal

Introduce LangChain only after we understand the manual implementation.

### Before

We manually handle:

```text
Load files
→ Chunk
→ Embed
→ Store
→ Retrieve
→ Build prompt
→ Call LLM
```

### Then

We evaluate which parts LangChain can simplify:

- Document abstractions
- Loaders
- Text splitters
- Embeddings integration
- Vector store integration
- Retrievers
- Prompt templates
- Model integration

### Important rule

We will **not rewrite everything blindly**.

For each LangChain component, we should understand:

> What did we do manually before?

and:

> What problem or boilerplate does LangChain remove?

### Output

A cleaner LangChain-assisted pipeline while preserving our understanding of the underlying RAG flow.

---

# Phase 7 — Tool-Based Investigation

### Goal

Move beyond one generic retrieval operation.

At this stage, the application may have separate capabilities such as:

```text
search_logs()
search_stack_traces()
search_previous_incidents()
```

Initially only the first two are required.

Later we may add:

```text
search_configuration()
search_documentation()
```

### Why tools?

Different questions may require different evidence.

Example:

> "What happened at 10:00?"

May primarily require logs.

Example:

> "Where in the application did this exception occur?"

May primarily require a stack trace.

### Output

The system can select or be routed to more appropriate investigation capabilities.

### Future connection

This phase prepares us for more agentic behavior without immediately jumping into a complex multi-agent architecture.

---

# Phase 8 — Incident Memory and Previous Incidents

### Goal

Allow the application to learn from previous investigations.

After an investigation, the AI can generate a structured **draft incident record**.

Example:

```json
{
  "incident_id": "INC-001",
  "services": ["order-service"],
  "symptoms": ["Order failures"],
  "error_patterns": ["ConnectionPoolTimeoutException"],
  "likely_root_cause": "Connection pool exhaustion",
  "evidence": ["..."],
  "status": "investigated"
}
```

### Important rule

AI-generated findings are not automatically confirmed facts.

Possible statuses:

```text
investigated
needs_confirmation
resolved
confirmed
```

### Flow

```text
Incident #1
    ↓
Investigation
    ↓
Generate incident summary
    ↓
Save structured record
    ↓
Future Incident
    ↓
Search previous incidents
    ↓
Use similarity as additional evidence
```

### Output

The application gradually builds its own incident knowledge base.

---

# Phase 9 — LangGraph Investigation Workflow

### Goal

Use LangGraph when our workflow genuinely requires state and conditional decisions.

A simple RAG chain is linear:

```text
Question
 ↓
Retrieve
 ↓
Answer
```

An investigation can become conditional:

```text
Question
   ↓
Analyze Question
   ↓
Choose Investigation Path
   ↓
Retrieve Evidence
   ↓
Enough Evidence?
   ├── No → Retrieve More / Different Evidence
   │
   └── Yes
         ↓
     Generate Hypothesis
         ↓
     Validate Against Evidence
         ↓
     Answer
```

### Possible later workflow

```text
START
  ↓
Analyze Query
  ↓
Search Logs ────────┐
  ↓                 │
Search Stack Trace ─┤
  ↓                 ↓
Combine Evidence
  ↓
Evidence Sufficient?
  ├── NO → Reformulate / Search Again
  │
  └── YES
         ↓
Generate Investigation
         ↓
Validate Evidence
         ↓
END
```

### Output

A stateful investigation graph.

### Important learning

We will understand why a graph is useful instead of saying:

> "I used LangGraph because it is popular."

---

# Phase 10 — Application Layer

### Goal

Turn the project into something usable.

Possible components:

## Backend

- FastAPI
- API endpoints for ingestion and investigation
- Persistent storage where needed

## UI

Possible initial choice:

- Streamlit for speed and simplicity

Potential screens:

```text
Upload Incident Files
↓
Select / View Incident
↓
Ask Investigation Question
↓
See:
  - Summary
  - Evidence
  - Likely Cause
  - Confidence
  - Recommended Actions
```

### Output

A usable local application.

---

# Phase 11 — Optional External Knowledge Search

> This phase is optional and should be implemented only after the local investigation flow is stable.

### Goal

Use external knowledge when local incident evidence is insufficient.

Conceptual flow:

```text
Local Investigation
        ↓
Enough evidence?
   ├── YES → Answer from local evidence
   │
   └── NO
         ↓
   External Search Tool
         ↓
Technical sources / documentation / community knowledge
         ↓
Retrieve relevant information
         ↓
Clearly separate:
- Local evidence
- External information
         ↓
Final Answer
```

Potential later targets:

- Official documentation
- Stack Overflow
- GitHub issues
- Other trusted technical sources

### Important rule

We should not blindly search the web for every question.

Local incident evidence should remain the primary source when available.

---

# 7. Recommended Development Order

The practical order is:

```text
Phase 0  Setup
    ↓
Phase 1  Synthetic incident data + ingestion
    ↓
Phase 2  Chunking + embeddings
    ↓
Phase 3  Vector DB + manual core RAG
    ↓
Phase 4  Better RAG
    ↓
Phase 5  Evaluation
    ↓
Phase 6  LangChain
    ↓
Phase 7  Investigation tools
    ↓
Phase 8  Previous incident memory
    ↓
Phase 9  LangGraph
    ↓
Phase 10 API + UI
    ↓
Phase 11 Optional external search
```

We may adjust the exact boundaries as we learn, but we should preserve the central progression.

---

# 8. What We Will Not Do Initially

To keep the project beginner-friendly, we will **not** start with:

- Multi-agent systems
- Multiple vector databases
- Kubernetes deployment
- Cloud infrastructure
- Fine-tuning LLMs
- Complex autonomous agents
- Graph databases
- Web search
- LangChain
- LangGraph

These may be explored later only when there is a clear reason.

---

# 9. First Milestone

Our first milestone is intentionally small:

```text
1. Create Python project with uv
2. Set up Ollama
3. Run a local LLM successfully
4. Run an embedding model successfully
5. Create synthetic logs
6. Create synthetic stack traces
7. Read them with Python
```

At this point, **we have not built RAG yet**.

We should verify each building block independently.

Then:

```text
Data
↓
Chunking
↓
Embeddings
↓
Vector DB
↓
Retrieval
↓
LLM
```

---

# 10. Project Story for Future Resume / Interviews

The eventual project story should be:

> I built an AI-powered root cause investigation assistant for application incidents. I started by implementing the RAG pipeline manually using Python, local Ollama models and a vector database to understand ingestion, chunking, embeddings, retrieval and context augmentation. I then improved retrieval using incident-aware chunking and metadata, evaluated retrieval quality, refactored selected components with LangChain, added specialized investigation tools and incident memory, and finally used LangGraph for conditional, stateful investigation workflows. The application distinguishes direct evidence from hypotheses and can later fall back to external technical knowledge when local evidence is insufficient.

This story is important because every technology should have a reason:

```text
Manual RAG
→ understand fundamentals

Better retrieval
→ solve retrieval problems

Evaluation
→ verify quality

LangChain
→ reduce pipeline boilerplate

Tools
→ access different investigation capabilities

Incident memory
→ learn from previous investigations

LangGraph
→ manage conditional/stateful workflows

External search
→ handle missing local knowledge
```

---

# 11. Current Decision Summary

## Project

**AI Root Cause Investigation Assistant**

## Initial inputs

```text
Required:
- Logs
- Stack traces
```

## Initial environment

```text
Python
uv
Ollama
Local LLM
Local embedding model
Vector database
```

## Initial design philosophy

```text
Start small
↓
Implement core concepts manually
↓
Test each component
↓
Measure problems
↓
Introduce better techniques/frameworks only when justified
```

---

# 12. Next Step

Start **Phase 0: Environment Setup**.

Before choosing the exact Ollama model, check:

1. Operating system
2. CPU
3. RAM
4. Available storage
5. Whether GPU acceleration is available

Then select a practical local LLM and embedding model.

After that:

```text
Create project with uv
↓
Configure dependencies
↓
Verify Ollama
↓
Test generation model
↓
Test embedding model
↓
Create first synthetic incident files
```

---

## Context Preservation Note

This document should be kept in the repository, ideally as:

```text
docs/project-context.md
```

As the project evolves, update it with:

- Architecture decisions
- Chosen models
- Chosen vector database
- Problems encountered
- Why changes were made
- Evaluation results
- Phase completion status

This will act as the project's long-term context and development history.
