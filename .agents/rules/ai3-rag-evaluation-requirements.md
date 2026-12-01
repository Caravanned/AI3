---
trigger: always_on
description: Mapua University AI3 Machine Project Required RAG Evaluation Metrics and Minimum Evaluation Requirements.
---

# AI3 Machine Project – Required RAG Evaluation Metrics

Source: Mapúa University – School of Information Technology (Course Requirements).

## 1. Required Evaluation Metrics

| Category | Evaluation Metric | Purpose |
|---|---|---|
| **Retrieval Performance** | **Precision@5** | Measures the relevance of the top 5 retrieved chunks. |
| **Retrieval Performance** | **Recall@5** | Measures the proportion of relevant chunks retrieved. |
| **RAGAS Evaluation** | **Context Precision** | Measures how well relevant retrieved contexts are ranked. |
| **RAGAS Evaluation** | **Context Recall** | Measures whether the retrieved context contains the necessary information. |
| **RAGAS Evaluation** | **Faithfulness** | Measures whether generated responses are supported by retrieved documents. |
| **RAGAS Evaluation** | **Answer Relevancy** | Measures how well the generated response addresses the question. |
| **RAGAS Evaluation** | **Answer Correctness** | Measures accuracy against verified reference answers. |
| **LLM-as-a-Judge** | **Completeness** | Evaluates whether the response covers all essential information. |
| **LLM-as-a-Judge** | **Clarity and Coherence** | Evaluates readability, organization, and logical consistency. |
| **Computational Efficiency** | **Average Response Latency** | Measures average end-to-end response time in seconds. |
| **Hallucination Handling** | **Correct Abstention Rate** | Measures how often the chatbot correctly declines unanswerable questions. |

## 2. Minimum Evaluation Requirements

| Requirement | Standard |
|---|---|
| **Total unseen test questions** | **50** |
| **Answerable questions** | **40** |
| **Unanswerable questions** | **10** |
| **Retrieval Top-K** | **5** |
| **RAGAS** | **Required** |
| **LLM-as-a-Judge** | **Required** (1–5 scoring rubric) |
| **Human validation** | **At least 20% of judge evaluations** (≥ 10 questions) |
| **Reporting** | **Results tables, quantitative analysis, and discussion** |
