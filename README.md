# 🤖 Agentic RAG — Adaptive Retrieval-Augmented Generation Pipeline

> An end-to-end **Agentic Retrieval-Augmented Generation (RAG)** system built with **LangGraph, LangChain, Groq, Pinecone, Hugging Face embeddings, and Tavily Web Search**.  
> The system dynamically decides whether to answer directly, retrieve from a private knowledge base, fall back to the web, rewrite the query, or abstain when reliable evidence is insufficient.

---

## 📌 Overview

Traditional RAG typically follows a fixed pipeline:

```text
User Query → Retrieve Documents → Generate Answer
```

This project goes a step further by introducing an **agentic decision-making layer**.

Instead of blindly retrieving and generating, the system evaluates the query and the retrieved evidence at multiple stages. It can:

- Route simple conversational queries directly to the LLM.
- Retrieve relevant information from a **Pinecone vector database**.
- Grade retrieved knowledge-base evidence before generating an answer.
- Automatically fall back to **Tavily web search** when the private knowledge base is insufficient.
- Grade web-search evidence before using it.
- Rewrite the query when web evidence is weak and retry retrieval.
- Refuse to confidently answer when both retrieval attempts fail to provide sufficient evidence.

The workflow is implemented as a **stateful LangGraph graph with conditional edges**, making the retrieval process dynamic rather than linear.

---

## ✨ Key Features

- 🧠 **Agentic Routing** — The LLM decides whether a query requires the knowledge base or a direct response.
- 🔎 **Semantic Vector Search** — Uses Hugging Face embeddings with Pinecone.
- 🗂️ **Private Knowledge Base** — Document chunks are indexed in a Pinecone vector store.
- ⚖️ **Evidence Grading** — Retrieved evidence is evaluated before answer generation.
- 🌐 **Web Search Fallback** — Tavily is used when the private knowledge base cannot sufficiently answer the question.
- 🔄 **Query Rewriting** — Weak web evidence triggers an LLM-based query rewrite and another retrieval cycle.
- 🛑 **Insufficient-Evidence Handling** — The system avoids confidently generating an answer when evidence remains inadequate.
- 📦 **Structured LLM Decisions** — Pydantic models are used for routing and evidence-grading decisions.
- 🧩 **Stateful Workflow** — LangGraph maintains the state of the query, retrieved documents, evidence grades, retries, and final answer.
- 📊 **Visual Graph** — The LangGraph workflow can be rendered directly from the notebook.

---

# 🏗️ System Architecture

## High-Level Architecture

```mermaid
flowchart TB

    A[📄 Source Documents / Web Content] --> B[📝 Recursive Character Text Splitter]
    B --> C[🔢 Hugging Face Embeddings<br/>all-MiniLM-L6-v2<br/>384 dimensions]
    C --> D[(🌲 Pinecone Vector Database)]
    D --> E[🔎 Semantic Retriever<br/>Top-K = 4]

    U[👤 User Query] --> R[🧠 LangGraph Agent Router]

    R -->|Direct / Simple Query| DA[💬 Direct Answer]
    DA --> END1((✅ Final Response))

    R -->|Knowledge Query| E
    E --> KG[⚖️ KB Evidence Grader]

    KG -->|Good Evidence| KB[📚 Generate from Private KB]
    KB --> END2((✅ Final Response))

    KG -->|Weak / Insufficient| WS[🌐 Tavily Web Search]
    WS --> WG[⚖️ Web Evidence Grader]

    WG -->|Good Evidence| WA[🌐 Generate from Web Evidence]
    WA --> END3((✅ Final Response))

    WG -->|Weak + Retry Available| QR[🔄 Query Rewriter]
    QR --> E

    WG -->|Weak + Retry Exhausted| IE[🛑 Insufficient Evidence]
    IE --> END4((⚠️ Safe / Abstained Response))
```

---

## 🔄 Agentic Decision Flow

The core runtime workflow is:

```mermaid
flowchart LR

    Q[User Query] --> R{LLM Router}

    R -->|direct| D[Direct Answer]
    R -->|kb| K[Retrieve from Pinecone]

    K --> G{Grade KB Evidence}

    G -->|good| A[Generate from KB]
    G -->|weak| W[Tavily Web Search]

    W --> WG{Grade Web Evidence}

    WG -->|good| WA[Generate from Web]
    WG -->|weak| C{Retry Available?}

    C -->|yes| RW[Rewrite Query]
    RW --> K

    C -->|no| X[Insufficient Evidence]

    D --> F[Final Answer]
    A --> F
    WA --> F
    X --> F
```

### Why this is Agentic

The system is not simply executing a predetermined retrieval chain.

The LLM makes decisions at multiple points:

1. **Should the query use the knowledge base or be answered directly?**
2. **Is the retrieved knowledge-base evidence sufficient?**
3. **If not, should the system search the web?**
4. **Is the web evidence sufficient?**
5. **If not, should the query be rewritten and retried?**
6. **If evidence is still insufficient, should the system abstain?**

This feedback loop is what makes the pipeline agentic.

---

# 🔬 End-to-End Pipeline

## 1. Document Ingestion

The current notebook demonstrates ingestion from a web-based LangGraph Agentic RAG documentation page.

```text
Source URL
    ↓
WebBaseLoader
    ↓
Raw Document
```

The document loader uses `WebBaseLoader` to fetch the source content.

---

## 2. Document Chunking

Large documents are divided into smaller chunks using:

```python
RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    add_start_index=True
)
```

This creates overlapping chunks so that important contextual information is less likely to be lost at chunk boundaries.

In the demonstrated run, the source document produced **28 chunks**.

---

## 3. Embedding Generation

Each chunk is converted into a dense vector using:

```text
sentence-transformers/all-MiniLM-L6-v2
```

Configuration:

- Embedding model: `all-MiniLM-L6-v2`
- Embedding dimension: **384**
- Normalized embeddings: **Enabled**

The embeddings transform textual information into numerical representations that can be compared semantically.

---

## 4. Vector Database

The embeddings and document chunks are stored in **Pinecone**.

Current configuration:

```text
Index: industry-agentic-rag-kb
Namespace: langgraph-agentic-rag
Metric: cosine
Top-K retrieval: 4
```

The vector database provides semantic similarity search for the Agentic RAG pipeline.

---

# 🧠 Agentic RAG Workflow

## Node 1 — Question Router

The first LangGraph node is the **router**.

It uses structured LLM output:

```python
class RouteDecision(BaseModel):
    route: Literal["kb", "direct"]
```

The router classifies the incoming message as either:

- `kb` — requires knowledge retrieval
- `direct` — simple conversational interaction

### Example

```text
"What is Agentic RAG?"
        ↓
      Router
        ↓
       "kb"
```

While:

```text
"Hello!"
   ↓
 Router
   ↓
"direct"
```

---

## Node 2 — Private Knowledge Base Retrieval

For knowledge-based queries, the system queries the Pinecone retriever.

```text
User Query
    ↓
Pinecone Retriever
    ↓
Top 4 Relevant Chunks
```

The retrieved chunks are stored in the LangGraph state as `kb_docs`.

---

## Node 3 — Knowledge Base Evidence Grading

The retrieved documents are passed to an LLM-based evidence grader.

The grader produces a structured decision:

```python
class EvidenceGrade(BaseModel):
    grade: Literal["good", "weak"]
```

### Decision

```text
Retrieved Evidence
       ↓
    KB Grader
      /    \
   good    weak
    ↓       ↓
Generate   Web Search
```

If the evidence is good enough, the system generates an answer using only the private KB context.

If the evidence is weak, it does not immediately hallucinate an answer. Instead, it moves to the web-search fallback.

---

## Node 4 — Tavily Web Search

When the private knowledge base is insufficient, the current query is sent to **Tavily**.

The search configuration uses:

- Maximum results: `5`
- Topic: `general`
- Tavily answer: enabled
- Raw content: disabled

The returned search results are converted into a readable context containing information such as:

- Search answer
- Result title
- URL
- Result content

---

## Node 5 — Web Evidence Grading

The web results are also evaluated by an LLM.

```text
Tavily Results
      ↓
 Web Grader
   /      \
good      weak
 ↓         ↓
Answer   Rewrite
          Query
```

This prevents the system from blindly trusting the first web-search result.

---

## Node 6 — Query Rewriting

If web evidence is weak, the system can rewrite the original query.

The rewriter is instructed to:

- Preserve the original intent.
- Make the query more specific.
- Make it search-friendly.
- Avoid answering the question.
- Return only the rewritten query.

Example:

```text
Original:
"What is Agentic RAG?"

          ↓

Rewritten:
"Agentic RAG LangGraph retrieval grading query rewriting workflow"
```

The rewritten query is then sent back into the retrieval workflow.

The current implementation allows **one retry**:

```python
MAX_RETRIES = 1
```

---

## Node 7 — Generate from Private Knowledge Base

When KB evidence is graded as good, the LLM generates the final answer using only the retrieved private KB context.

The generation prompt explicitly instructs the model to:

- Stay grounded in the retrieved context.
- Avoid unsupported details.
- Provide a beginner-friendly explanation.
- Identify the source as the private KB.

---

## Node 8 — Generate from Web Search

When web evidence is sufficient, the LLM generates the answer using only the Tavily search context.

The prompt also instructs the model to:

- Avoid unsupported details.
- Explain the answer clearly.
- Identify the source as web search.
- Include useful URLs when available.

---

## Node 9 — Direct Answer

Simple conversational queries bypass the RAG pipeline.

```text
User
 ↓
Router
 ↓
Direct
 ↓
LLM
 ↓
Answer
```

This avoids unnecessary vector retrieval and web searching for queries that do not need external knowledge.

---

## Node 10 — Insufficient Evidence

If the web evidence remains weak after the allowed retry, the system does not fabricate an answer.

Instead, it returns an insufficient-evidence response.

```text
KB Evidence → Weak
      ↓
Web Evidence → Weak
      ↓
Retry Exhausted
      ↓
Insufficient Evidence
```

This is an important reliability feature because an agentic RAG system should know when it does not have enough evidence.

---

# 🗺️ LangGraph State

The entire workflow is represented through a shared `AgentState`.

```python
class AgentState(TypedDict):
    question: str
    current_query: str
    kb_docs: List[Document]
    web_results: str
    kb_grade: str
    web_grade: str
    answer: str
    source_used: str
    retry_count: int
```

This state allows different nodes to communicate and progressively update the execution context.

---

# 🧩 Technology Stack

| Technology | Purpose |
|---|---|
| **Python** | Core programming language |
| **LangGraph** | Stateful agent orchestration and conditional workflow |
| **LangChain** | LLM, retriever, document and tool abstractions |
| **Groq** | LLM inference |
| **GPT-OSS 20B** | LLM used through Groq |
| **Hugging Face** | Local embedding generation |
| **Sentence Transformers** | `all-MiniLM-L6-v2` embedding model |
| **Pinecone** | Vector database |
| **Tavily** | Web search / external knowledge fallback |
| **BeautifulSoup4** | Web document parsing dependency |
| **python-dotenv** | Environment variable management |
| **Jupyter Notebook** | Development and experimentation environment |

---

# 📁 Repository Structure

The repository is intentionally lightweight and currently contains the complete implementation in a single notebook:

```text
Agentic-Rag/
│
├── Agentic-Rag.ipynb      # Complete Agentic RAG implementation
├── requirements.txt        # Python dependencies
└── .gitignore              # Git ignored files
```

The notebook contains the complete workflow:

```text
API Configuration
      ↓
Document Loading
      ↓
Chunking
      ↓
Embeddings
      ↓
Pinecone Vector Store
      ↓
Retriever Testing
      ↓
Groq LLM
      ↓
Tavily Web Search
      ↓
Structured State
      ↓
LangGraph Nodes
      ↓
Conditional Edges
      ↓
Compiled Agent
      ↓
Testing / Visualization
```

---

# ⚙️ Installation

## 1. Clone the Repository

```bash
git clone https://github.com/ratul-podder99/Agentic-Rag.git
cd Agentic-Rag
```

## 2. Create a Virtual Environment

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🔐 API Keys

The project requires three API keys:

```text
GROQ_API_KEY
TAVILY_API_KEY
PINECONE_API_KEY
```

Create a `.env` file in the project directory:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
PINECONE_API_KEY=your_pinecone_api_key
```

The notebook loads these variables using `python-dotenv`.

> **Important:** Never commit your `.env` file or expose API keys in a public repository.

---

# ▶️ Running the Project

The current implementation is provided as a Jupyter Notebook.

Start Jupyter:

```bash
jupyter notebook
```

Then open:

```text
Agentic-Rag.ipynb
```

Run the notebook cells sequentially.

The notebook performs:

1. API configuration
2. Document loading
3. Document chunking
4. Embedding generation
5. Pinecone index creation/loading
6. Retriever creation
7. Retriever testing
8. Groq LLM initialization
9. Tavily initialization
10. Agent state definition
11. LangGraph node creation
12. Conditional routing
13. Graph compilation
14. Graph visualization
15. Agent execution and testing

---

# 🧪 Example Queries

### Knowledge Base Query

```text
What happens if retrieved documents are not relevant in Agentic RAG?
```

Expected route:

```text
Query
 ↓
Router
 ↓
KB
 ↓
Pinecone Retrieval
 ↓
KB Evidence Grading
 ↓
Generate from KB
```

---

### Web Fallback Query

A question outside the knowledge base can trigger:

```text
Query
 ↓
Router
 ↓
KB Retrieval
 ↓
KB Grade = weak
 ↓
Tavily Search
 ↓
Web Grade
 ↓
Generate from Web
```

---

### Query Rewrite

If the web evidence is insufficient:

```text
Web Grade = weak
       ↓
Retry Available
       ↓
Query Rewriter
       ↓
New Query
       ↓
KB Retrieval
```

---

### Simple Conversation

```text
Hello!
```

Route:

```text
User
 ↓
Router
 ↓
Direct
 ↓
LLM
 ↓
Response
```

---

# 📊 Why This Architecture?

## Traditional RAG

```mermaid
flowchart LR
    Q[Query] --> R[Retrieve]
    R --> G[Generate]
    G --> A[Answer]
```

Traditional RAG is efficient, but it assumes that the retrieved documents are relevant enough.

---

## This Agentic RAG

```mermaid
flowchart LR
    Q[Query] --> R[Route]
    R --> K[Retrieve]
    K --> G[Grade]
    G -->|Good| A[Generate]
    G -->|Weak| W[Web Search]
    W --> WG[Grade]
    WG -->|Good| A
    WG -->|Weak| RW[Rewrite]
    RW --> K
    WG -->|Retry Exhausted| X[Abstain]
```

The system introduces **decision-making, evaluation, fallback, and retry mechanisms**.

This makes the pipeline more robust for questions where a single retrieval step may not be sufficient.

---

# 🛡️ Reliability Strategy

The project follows a simple evidence-first strategy:

```text
                    ┌──────────────────┐
                    │   User Question  │
                    └────────┬─────────┘
                             ↓
                    ┌──────────────────┐
                    │   Route Query    │
                    └────────┬─────────┘
                             ↓
                    ┌──────────────────┐
                    │ Retrieve Private │
                    │       KB         │
                    └────────┬─────────┘
                             ↓
                    ┌──────────────────┐
                    │ Grade Evidence   │
                    └───────┬───┬──────┘
                            │   │
                         Good   Weak
                            │   │
                            ↓   ↓
                         Answer Web Search
                                ↓
                         Grade Evidence
                            │   │
                         Good   Weak
                            │   │
                            ↓   ↓
                         Answer Rewrite
                                ↓
                          Retry Retrieval
                                ↓
                         Still Insufficient
                                ↓
                           Abstain
```

The important principle is:

> **Retrieve → Evaluate → Act → Retry if necessary → Abstain when evidence is insufficient**

---

# 🚀 Future Improvements

The current project provides a strong end-to-end Agentic RAG prototype. Potential production-level extensions include:

### 1. Multi-Document Ingestion

Support:

- PDF
- DOCX
- Markdown
- TXT
- Websites
- Multiple knowledge bases

### 2. Hybrid Retrieval

Combine:

```text
Dense Vector Search
        +
BM25 / Keyword Search
        ↓
Hybrid Retrieval
```

### 3. Reranking

Add a cross-encoder or dedicated reranker after Pinecone retrieval to improve relevance.

### 4. Multi-Agent Architecture

Separate responsibilities into specialized agents:

```text
Router Agent
     ↓
Retriever Agent
     ↓
Research Agent
     ↓
Verifier Agent
     ↓
Answer Agent
```

### 5. Better Evaluation

Add evaluation frameworks such as:

- RAGAS
- DeepEval
- LangSmith evaluations

Useful metrics include:

- Faithfulness
- Context relevance
- Answer relevance
- Retrieval precision
- Retrieval recall
- Hallucination rate
- Latency
- Token usage

### 6. Conversation Memory

Add persistent conversation memory so the system can handle multi-turn questions.

### 7. Production API

Expose the pipeline through:

```text
FastAPI
   ↓
Agentic RAG
   ↓
Pinecone + Tavily + LLM
```

### 8. Interactive Frontend

A production-ready UI could be built using:

- Streamlit
- React
- Next.js

The interface could display:

```text
User Question
      ↓
Current Agent Step
      ↓
Retrieved Sources
      ↓
Evidence Grade
      ↓
Final Answer
```

### 9. Observability

Add LangSmith or another tracing system to monitor:

- Agent decisions
- Retrieval quality
- LLM calls
- Latency
- Token consumption
- Failure paths

---

# 📌 Project Highlights

This project demonstrates practical understanding of:

- Retrieval-Augmented Generation
- Agentic AI
- LangGraph state machines
- Conditional graph routing
- Vector databases
- Semantic embeddings
- LLM-based evaluation
- Query rewriting
- Tool-augmented LLMs
- Web-search fallback
- Evidence-based generation
- Failure handling
- Agent workflow design

---

# 🎯 Learning Objectives

Through this project, the following concepts are demonstrated:

```text
LLM
 │
 ├── Structured Output
 │
 ├── Query Routing
 │
 ├── Retrieval
 │
 ├── Evidence Evaluation
 │
 ├── Tool Calling
 │
 ├── Web Search
 │
 ├── Query Rewriting
 │
 ├── Conditional Execution
 │
 └── Failure / Abstention Handling
```

---

# 📜 License

This project is intended for educational, experimental, and portfolio purposes.

---

# 👨‍💻 Author

**Ratul Podder**

Computer Science & Engineering  
Data Science | AI/ML | Generative AI | RAG | Agentic AI

GitHub:  
https://github.com/ratul-podder99

---

## ⭐ If you find this project useful

Consider giving the repository a ⭐ on GitHub and using it as a starting point for experimenting with Agentic RAG architectures.
