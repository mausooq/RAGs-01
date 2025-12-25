from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

persist_directory="db/chroma_db"

embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

db = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": "cosine"}
    )

query = "In which year did tesla begin production of its Roadster?"


retriever = db.as_retriever(search_type="similarity", search_kwargs={"k":3})

relevant_docs = retriever.invoke(query)

print(f"User Query: {query}\n")
print("_______context retrieved from vector store: _______\n")
for i, doc in enumerate(relevant_docs):
    print(f"Document {i+1} \n {doc.metadata} \n {doc.page_content}\n")