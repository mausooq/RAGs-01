# Retrieval Augmented Generation (RAGs)

![Retrieval Augmented Generation Banner](./images/RAGs.png)

# Definition

**Retrieval Augmented Generation (RAGs)** is a method where we combine **Large Language Models (LLMs)** with a **retrieval system**.

The retrieval system searches through vast sources of **external information**—such as documents, databases, or knowledge bases—whenever the LLM needs additional knowledge to generate more **accurate, relevant, and reliable answers**.

-At same time , it also make sure that Your LLM is not overloaded with bigger prompts

# Real-World Example

Imagine you are working at a company that has **hundreds of internal documents**, such as policy guidelines, technical specifications, and customer support manuals.

Now, if you have a question that could be answered using one of these documents, it would be **unrealistic to provide all 100+ documents to an LLM at once** and expect an accurate answer.

This is because **LLMs have a context window**, which means they can process only a limited amount of information at a given time.

With **LLMs combined with RAG**, this problem is solved.

When you ask a question in simple natural language, the **RAG system first retrieves the most relevant information** from the document set and then passes only that relevant content to the LLM. The LLM uses this focused context to generate a **precise, accurate, and context-aware answer**.

---
# Knowledge-Base Construction (Ingestion Pipeline)
A knowledge-base construction pipeline is the process of transforming raw data into structured, embedded chunks stored in a vector database for retrieval in RAG systems.

**Context window:** is the maximum amount of text an LLM can process at once while generating a response.
Context Window Examples:

**Tokens:** The basic unit of text for an LLM. It can be a single character or a full word

**Chunking:** is the process of breaking large documents into smaller pieces so they can be efficiently retrieved and used within an LLM’s context window.
**Embedding Model:** Converts these text chunks into Vector Embeddings (mathematical representations)
**vector database** stores embeddings and enables fast similarity search based on semantic meaning rather than exact text.

# Retrieval Pipeline
User Query: The user's question is converted into a vector using the same embedding model.

Similarity Search: The system compares the query vector against all vectors in the database to find the top "most similar" chunks .

Context Injection: The original text from those top chunks is sent to the LLM along with the user’s question.

Final Answer: The LLM uses this specific context to generate an accurate response
![ingestion](./images/RAG-system.png)
