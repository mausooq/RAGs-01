import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

def load_documents(docs_path = "docs"):
    print(f"Loading documents from: {docs_path}")

    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The specified path does not exist: {docs_path}")

    loader = DirectoryLoader(
        path= docs_path,
       glob="**/*.txt",
        loader_cls=TextLoader,
          loader_kwargs={"encoding": "utf-8"}
    )

    documents = loader.load()

    if len(documents) == 0:
        raise ValueError(f"No documents found in the specified path: {docs_path}")
    
    # for i, doc in enumerate(documents):
    #     print(f"Document {i+1}: {doc.metadata['source']} (Length: {len(doc.page_content)} characters)")
    #     print(f"Content Preview: {doc.page_content[:100]}...\n")
    #     print(f"metadata: {doc.metadata}\n")

    return documents

def split_documents(documents, chunk_size=800, chunk_overlap=0):
    print("Splitting documents into chunks...")

    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separator="\n"
    )

    chunks = text_splitter.split_documents(documents)

    # if chunks:
    #     for i, chunk in enumerate(chunks[:5]):
    #         print(f"---------------Chunk {i+1}-------------")
    #         print(f"Source: {chunk.metadata['source']}")
    #         print(f"Content Preview: {len(chunk.page_content)} chars...\n")
    #         print(f"content: {chunk.page_content}\n")

    #     if len(chunks) > 5:
    #         print(f"...and {len(chunks) - 5} more chunks.")

    return chunks

def create_vector_store(chunks, persist_directory="db/chroma_db"):
    print("embedding and storing vector")

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("creating vectore store")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )

    print(f"Vector store persisted at: {persist_directory}")

    return vector_store

def main():
    print("main function")

    #loading documents
    documents = load_documents(docs_path="docs")

    #chunking documents
    chunks = split_documents(documents)

    #embedding and storing chunks
    vector_store = create_vector_store(chunks)

if __name__ == "__main__":
    main()