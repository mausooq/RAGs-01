from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage,SystemMessage,AIMessage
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

chat_history = []

def ask_question(query):
    


def main():
   print("Welcome to the History-Aware Q&A System. Type 'exit' to quit.")

   while True:
        query = input("\nPlease enter your question: ")
        if query.lower() == 'exit':
            print("Exiting the system. Goodbye!")
            break
        ask_question(query)

if __name__ == "__main__":
    main()