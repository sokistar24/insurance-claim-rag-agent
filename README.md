# Insurance Claims RAG Multi-Agent System

A multi-agent system that processes health-insurance claims and complaints. It
combines retrieval-augmented generation (RAG) over a vector store, rule-based
claim adjudication, and fraud detection, with a role-based access-control layer.
Built with [smolagents](https://github.com/huggingface/smolagents) and an OpenAI
model.

## Architecture

![Workflow diagram](Insurance_Claims_RAG_Multi-Agent_System.png)

An orchestrator manages four worker agents. Tools draw on two TF-IDF vector
stores (the RAG layer) and an access-controlled database.

| Agent | Responsibility |
|-------|----------------|
| Enhanced Orchestrator | Routes each case and combines results |
| Claim Processing | Adjudicates new claims |
| Customer Service | Handles inquiries and complaints |
| Medical Review | Reviews denied or complained claims |
| Fraud Detection | Assesses fraud risk on claims |

## How it works

- **RAG retrieval.** `VectorKnowledgeBase` (policy/procedure knowledge) and
  `VectorClaimSearch` (past claims) use TF-IDF + cosine similarity to return the
  most relevant entries for a query, filtered by the caller's access level.
  Agents reach these through `search_knowledge_base` and `find_similar_claims`.
- **Adjudication.** Each claim is decided from its actual characteristics:
  fraud risk first (critical → denied, high → review), then plan coverage, then
  the amount against the procedure's coverage limit; otherwise it is approved.
- **Fraud detection.** A vector-similarity score against known fraud patterns is
  combined with simple rules (high amount, repeated procedures) into a
  low/medium/high/critical risk level that feeds the adjudication decision.
- **Access control.** Every record has a privacy level (customer, agent, admin),
  and the access-control layer filters what each agent can see.

## Results

Running the batch evaluation writes `results.csv`, one row per claim. A
representative run of 55 claims:

| Metric | Value |
|--------|-------|
| Approved | 38 (69%) |
| Denied | 17 (31%) |
| Average amount, approved | $179.59 |
| Average amount, denied | $523.56 |
| Denials driven by fraud risk | 17 |

Most claims are approved; denials carry specific reasons and concentrate among
high-value claims flagged as fraud risk. (Claims are randomly generated, so each
run's numbers will differ.)

## Setup

Requires Python 3.8+.

```bash
pip install -r requirements.txt
```

Create a `.env` file with your OpenAI key:

```
OPENAI_API_KEY=your_openai_key_here
```

## Run

```bash
python fraud_detection.py
```

This populates the database, runs the fraud-detection demo on example claims,
then runs the batch evaluation across all claims and writes `results.csv`.

## Files

| File | Description |
|------|-------------|
| `claims_system.py` | Core system: database, access control, vector stores, base agents, adjudication |
| `fraud_detection.py` | Fraud-detection agent, enhanced orchestrator, batch evaluation |
| `generate_diagram.py` | Produces the workflow diagram |
| `workflow_diagram.png` | Agent architecture and data flow |
| `results.csv` | Output of the batch evaluation |
| `requirements.txt` | Dependencies |
