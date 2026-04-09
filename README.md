
RAG-based system for querying healthcare documents using LLMs
# Healthcare RAG Intelligence System

## Overview
This project is an end-to-end Retrieval-Augmented Generation (RAG) system built to query unstructured healthcare documents.

The goal was to create a system that can take raw medical text (articles, reports, etc.), retrieve the most relevant information, and generate accurate, context-aware answers using an LLM. A key focus was reducing hallucinations and making responses more grounded in real data.

---

## Why I Built This
While working with LLMs, I noticed that they often generate confident but incorrect answers when used on domain-specific data like healthcare.

I built this project to better understand how retrieval can improve answer quality and how system design (not just the model) impacts performance.

---

## Tech Stack
- **LangChain** – to orchestrate the pipeline  
- **ChromaDB** – vector database for storing embeddings  
- **LLM API (OpenAI / Gemini)** – for response generation  
- **Python** – core implementation  
- **NumPy / Pandas** – for preprocessing  

---

## System Architecture

The pipeline works in the following steps:

1. **Document Ingestion**
   - Input: medical articles / text files
   - Cleaned and preprocessed before further steps

2. **Chunking**
   - Documents split into smaller chunks
   - Experimented with chunk size and overlap to improve retrieval quality

3. **Embedding Generation**
   - Each chunk converted into vector embeddings using an embedding model

4. **Vector Storage**
   - Stored embeddings in ChromaDB for efficient similarity search

5. **Retrieval**
   - For a given query, the most relevant chunks are retrieved based on semantic similarity

6. **Response Generation**
   - Retrieved context is passed to the LLM
   - Prompt designed to ensure answers are grounded in retrieved data

---

## Key Challenges

### 1. Hallucinations
Initially, the model produced answers that sounded correct but were not fully grounded in the retrieved context.

### 2. Poor Retrieval Quality
Large chunk sizes caused important details to be missed during retrieval.

---

## How I Solved Them

- Reduced chunk size and introduced overlap between chunks  
- Improved prompt design to force the model to rely on retrieved context  
- Tuned retrieval strategy to improve relevance of selected documents  

These changes significantly improved the consistency and accuracy of responses.

---

## Example Workflow

**User Query:**  
"What are the common symptoms of a specific condition?"

**System Flow:**
- Retrieves relevant document chunks from the vector database  
- Passes them to the LLM  
- Generates a context-aware, grounded answer  

---

## Key Learnings

- Good results with LLMs depend heavily on system design, not just the model  
- Retrieval quality directly impacts output quality  
- Prompt engineering and data preprocessing play a critical role in reducing hallucinations  

---

## Future Improvements

- Add support for larger datasets and streaming data  
- Experiment with different embedding models  
- Improve evaluation metrics for response accuracy  
- Deploy as an API-based service  

---

## Repository Status
This is an ongoing project focused on exploring practical applications of RAG systems in real-world domains like healthcare.
