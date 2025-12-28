from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from google import genai
import os
from dotenv import load_dotenv

load_dotenv()
genai.api_key = os.getenv("GOOGLE_API_KEY")

persist_directory="db/chroma_db"

embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

db = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": "cosine"}
    )

query = "Why did Apple users with legacy Mac Pro machines have to replace their Nvidia graphics cards with AMD Radeon GPUs?"


retriever = db.as_retriever(search_type="similarity", search_kwargs={"k":3})

relevant_docs = retriever.invoke(query)

# print(f"User Query: {query}\n")
# print("_______context retrieved from vector store: _______\n")
# for i, doc in enumerate(relevant_docs):
#     print(f"Document {i+1} \n {doc.metadata} \n {doc.page_content}\n")
    


client = genai.Client()  

def format_context(docs):
    context = ""
    for i, doc in enumerate(docs):
        context += f"Source {i+1}:\n{doc.page_content}\n\n"
    return context

def generate_answer_with_gemini(question, docs):
    context = format_context(docs)

    prompt = f"""
You are a helpful assistant.
Answer the question using the context below.
You may infer the answer if it is clearly implied by the context.
Do not use external knowledge.
If the answer truly cannot be inferred, say "I don't know".

Context:
{context}

Question:
{question}

Answer:
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text

# ---------------------------
# Generate Final Answer
# ---------------------------

answer = generate_answer_with_gemini(query, relevant_docs)

print("_______LLM ANSWER (Gemini):_______\n")
print(answer)