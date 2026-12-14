# Enterprise RAG & Tool-Calling AI Agent

A lightweight Retrieval-Augmented Generation (RAG) search engine and autonomous tool-calling AI Agent built with Python and PyTorch.

## Key Features
- **Vector Retrieval (RAG):** Converts documents and user queries into vector embeddings and retrieves the most relevant context using PyTorch `cosine_similarity`.
- **Autonomous AI Agent:** Dynamically analyzes user prompts to route tasks between an internal knowledge base, a mathematical `Calculator Tool`, and a `Database Lookup Tool`.

## How to Run
1. Execute the RAG and AI Agent script:
   `python rag_agent.py`
