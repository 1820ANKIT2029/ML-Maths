# Module 14: Generative AI Engineering

**PDF reference** pp. 25–27 · **9 topics** · **97 concept entries** · [Revision guide and notation](REVISION.md)

[Independent problem · Retrieval or unsupported generation](../exercises/README.md#14-retrieval-or-unsupported-generation) · [Create a blank notebook](../tools/PRACTICE.md) · [Proof audit](../audit/14.md)

How do you build a generative application that can find evidence, explain its answer and stop when it lacks support? These original lessons follow the derivation and problem-set approach of [Stanford CS229](https://github.com/maxim5/cs229-2018-autumn).

## How to study

1. **Read the note.** Start with the question, trace the diagram and use the symbol table to predict the shape of the worked matrix product.
2. **Work through the lecture.** Reproduce the second derivation, then apply it to the engineering case. Try the review problems before expanding their solutions.
3. **Open the notebook in Google Colab.** Use a Python CPU runtime. Each notebook includes its data, calculation checks, a guided experiment, plots and a question that changes one assumption. All notebooks are saved without outputs.

The repository checklist names nine topics and gives counts for the concepts within them. The tables use representative concepts to match those counts. The RAG lesson explicitly covers GraphRAG, agentic retrieval and security. The numbered topics below each have their own note, lecture and problem set.

## Learning paths

- **Model behavior** — [Next-token probabilities](notes/01_foundations.md) → [Prompt selection](notes/03_prompt_engineering.md) → [Multimodal conditioning](notes/07_multimodal_genai.md).
- **Evidence and actions** — [Semantic retrieval](notes/04_semantic_search.md) → [RAG](notes/05_rag.md) → [Bounded agents](notes/06_agents_workflows.md).
- **Production decisions** — [API reliability](notes/02_llm_api_engineering.md) → [Evaluation](notes/08_generative_evaluation.md) → [Routing and capacity](notes/09_application_architecture.md).

## What the labs measure

The notebooks use NumPy and Matplotlib with small local examples. They need no API keys, network calls, model downloads or paid services. The API, prompt and retrieval labs use a mock service, a deterministic example matcher and a small evidence collection. Their results illustrate the mechanics of each experiment. They cannot establish the performance or pricing of a deployed language model. The multimodal notebook operates on synthetic two-dimensional features.

## Further study

- [Hugging Face Agents Course](https://huggingface.co/learn/agents-course/unit0/introduction) — Follow the agentic RAG example in Unit 3 and identify when the agent needs to retrieve more evidence.
- [LangChain Deep Agents overview](https://docs.langchain.com/oss/python/deepagents/overview#deep-agents-overview) — Compare the roles of planning, tools and subagents in a multi-step workflow.

## Syllabus Checklist

### 1–3. Foundations, APIs & Prompt Engineering

- [x] 1. Foundations (7) · [Note](notes/01_foundations.md) · [Lecture](lectures/01_foundations.md) · [Notebook](notebooks/01_foundations.ipynb)
- [x] 2. LLM API Engineering (10) · [Note](notes/02_llm_api_engineering.md) · [Lecture](lectures/02_llm_api_engineering.md) · [Notebook](notebooks/02_llm_api_engineering.ipynb)
- [x] 3. Prompt Engineering (8) · [Note](notes/03_prompt_engineering.md) · [Lecture](lectures/03_prompt_engineering.md) · [Notebook](notebooks/03_prompt_engineering.ipynb)

### 4–5. Embeddings, Semantic Search & RAG

- [x] 4. Embeddings & Semantic Search (9) · [Note](notes/04_semantic_search.md) · [Lecture](lectures/04_semantic_search.md) · [Notebook](notebooks/04_semantic_search.ipynb)
- [x] 5. RAG (17 items incl. GraphRAG, Agentic RAG, Security) · [Note](notes/05_rag.md) · [Lecture](lectures/05_rag.md) · [Notebook](notebooks/05_rag.ipynb)

### 6–9. Agents, Multimodal, Eval & App Architecture

- [x] 6. AI Agents & Workflows (13) · [Note](notes/06_agents_workflows.md) · [Lecture](lectures/06_agents_workflows.md) · [Notebook](notebooks/06_agents_workflows.ipynb)
- [x] 7. Multimodal GenAI (9) · [Note](notes/07_multimodal_genai.md) · [Lecture](lectures/07_multimodal_genai.md) · [Notebook](notebooks/07_multimodal_genai.ipynb)
- [x] 8. Generative AI Evaluation (12) · [Note](notes/08_generative_evaluation.md) · [Lecture](lectures/08_generative_evaluation.md) · [Notebook](notebooks/08_generative_evaluation.ipynb)
- [x] 9. GenAI Application Architecture (12) · [Note](notes/09_application_architecture.md) · [Lecture](lectures/09_application_architecture.md) · [Notebook](notebooks/09_application_architecture.ipynb)
