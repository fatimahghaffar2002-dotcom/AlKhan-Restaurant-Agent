
import os
import json
import math
from pathlib import Path

from dotenv import load_dotenv
from pydantic import SecretStr

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ENVIRONMENT VARIABLES

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GOOGLE_API_KEY or not GROQ_API_KEY:
    raise ValueError("Gemini or Groq API key is missing in .env")


# PATHS

BASE_DIR = Path(__file__).resolve().parent

PDF_FOLDER = BASE_DIR / "knowledge_base"

VECTOR_FILE = BASE_DIR / "alkhan_vectors.json"


# LOAD PDF DOCUMENTS

def load_documents():

    documents = []

    pdf_files = sorted(PDF_FOLDER.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {PDF_FOLDER}"
        )

    for pdf_file in pdf_files:

        loader = PyPDFLoader(str(pdf_file))

        pdf_documents = loader.load()

        documents.extend(pdf_documents)

        print(f"Loaded: {pdf_file.name}")

    print(f"Total PDF pages loaded: {len(documents)}")

    return documents


# SPLIT DOCUMENTS

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    print(f"Total chunks created: {len(chunks)}")

    return chunks


# GEMINI EMBEDDINGS

def create_embeddings():

    assert GOOGLE_API_KEY is not None

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        api_key=SecretStr(GOOGLE_API_KEY)
    )

    return embeddings


# CREATE JSON VECTOR DATABASE

def create_vector_database(chunks, embeddings):

    if VECTOR_FILE.exists():

        with open(VECTOR_FILE, "r", encoding="utf-8") as file:

            vector_db = json.load(file)

        print(
            f"Existing JSON database loaded: "
            f"{len(vector_db['documents'])} chunks"
        )

        return vector_db

    texts = [chunk.page_content for chunk in chunks]

    vectors = embeddings.embed_documents(texts)

    vector_db = {
        "documents": texts,
        "vectors": vectors
    }

    with open(VECTOR_FILE, "w", encoding="utf-8") as file:

        json.dump(vector_db, file)

    print("JSON vector database created successfully!")

    return vector_db


# COSINE SIMILARITY

def cosine_similarity(vector1, vector2):

    dot_product = sum(
        a * b for a, b in zip(vector1, vector2)
    )

    magnitude1 = math.sqrt(
        sum(a * a for a in vector1)
    )

    magnitude2 = math.sqrt(
        sum(b * b for b in vector2)
    )

    if magnitude1 == 0 or magnitude2 == 0:
        return 0

    return dot_product / (magnitude1 * magnitude2)



# RETRIEVE RELEVANT DOCUMENTS

def retrieve_documents(question, vector_db, embeddings):

    question_vector = embeddings.embed_query(question)

    scores = []

    for index, document_vector in enumerate(
        vector_db["vectors"]
    ):

        score = cosine_similarity(
            question_vector,
            document_vector
        )

        scores.append((score, index))

    scores.sort(reverse=True)

    print("\n--- RETRIEVAL DEBUG ---")

    top_documents = []

    for rank, (score, index) in enumerate(scores[:4], start=1):

        document = vector_db["documents"][index]

        print(f"\nRank: {rank}")
        print(f"Similarity Score: {score:.4f}")
        print(f"Document Preview: {document[:500]}")

        top_documents.append(document)

    print("\n--- END DEBUG ---")

    return top_documents


# GROQ LLM

def create_llm():

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0
    )

    return llm


# RAG QUESTION ANSWERING

def ask_question(question, vector_db, llm, embeddings):

    relevant_docs = retrieve_documents(
        question,
        vector_db,
        embeddings
    )

    context = "\n\n".join(relevant_docs)

    prompt = ChatPromptTemplate.from_template("""
You are AlKhan Restaurant's AI assistant.

Answer the customer's question using ONLY the
restaurant information provided in the context.

Rules:
- Be polite and helpful.
- Keep answers simple and clear.
- Do not invent menu prices, ingredients, or policies.
- If information is missing, say that you do not
  have confirmed information and suggest contacting
  the restaurant.
- Do not claim that a real order or reservation
  has been placed.

Restaurant Context:
{context}

Customer Question:
{question}

Answer:
""")

    chain = prompt | llm | StrOutputParser()

    response = chain.invoke({
        "context": context,
        "question": question
    })

    return response


# MAIN FUNCTION

def main():

    print("\nInitializing AlKhan RAG System...\n")

    documents = load_documents()

    chunks = split_documents(documents)

    embeddings = create_embeddings()

    vector_db = create_vector_database(
        chunks,
        embeddings
    )

    llm = create_llm()

    print("\nAlKhan RAG Assistant is ready!")

    while True:

        question = input(
            "\nAsk a question (type exit to stop): "
        )

        if question.lower().strip() == "exit":

            print("Assistant stopped.")

            break

        if not question.strip():

            print("Please enter a question.")

            continue

        try:

            answer = ask_question(
                question,
                vector_db,
                llm,
                embeddings
            )

            print("\nAssistant:", answer)

        except Exception as error:

            print("Error:", error)
            
def initialize_rag():

    print("Initializing RAG for LangGraph...")

    documents = load_documents()

    chunks = split_documents(documents)

    embeddings = create_embeddings()

    vector_db = create_vector_database(
        chunks,
        embeddings
    )

    return vector_db, embeddings



if __name__ == "__main__":

    main()
