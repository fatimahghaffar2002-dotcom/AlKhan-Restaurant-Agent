# AlKhan Restaurant AI Agent

An AI-powered restaurant assistant built using Retrieval-Augmented Generation (RAG), LangGraph, LangSmith, FastAPI, and a Lovable frontend.

The assistant answers restaurant-related questions using a PDF-based knowledge base and maintains conversation context for individual visitors.

## Project Overview

The AlKhan Restaurant AI Agent is designed to:

- Answer questions about restaurant branches and services.
- Retrieve restaurant information from PDF documents.
- Provide menu-related information when available.
- Handle frequently asked questions and restaurant policies.
- Maintain conversation context using LangGraph.
- Apply input and output guardrails.
- Track and monitor execution using LangSmith.

**Note:** This is a demonstration project. It does not place real restaurant orders or confirm actual reservations.

## Tech Stack

- Python
- LangChain
- LangGraph
- Google Gemini Embeddings
- Groq LLM
- Retrieval-Augmented Generation (RAG)
- JSON-based Vector Storage
- FastAPI
- LangSmith
- Render
- Lovable

## Project Structure

```text
AlKhan-Restaurant-Agent/
│
├── Agent.py
├── Rag.py
├── api.py
├── guardrails.py
├── requirements.txt
├── alkhan_vectors.json
├── .gitignore
│
└── knowledge_base/
    ├── 01_restaurant_profile_and_branches.pdf
    ├── 02_full_menu_item_names.pdf
    ├── 03_hi_tea_and_breakfast.pdf
    ├── 04_faqs_and_policies.pdf
    └── 05_ordering_reservations_and_agent_rules.pdf
```

## How It Works

1. Restaurant information is stored in PDF documents.
2. The RAG pipeline loads and processes the documents.
3. Gemini embeddings convert text into vector representations.
4. Relevant information is retrieved from the JSON-based vector store.
5. Groq LLM generates responses using the retrieved context.
6. LangGraph manages the agent workflow and conversation memory.
7. Guardrails validate user inputs and generated outputs.
8. FastAPI exposes the chatbot through an API endpoint.
9. Lovable provides the frontend chatbot interface.
10. LangSmith provides tracing and monitoring.

## Environment Variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key

LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=AlKhan-Restaurant-Agent
```

Never upload your `.env` file or API keys to GitHub.

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AlKhan-Restaurant-Agent
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Locally

Start the FastAPI server:

```bash
uvicorn api:api --reload
```

Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

## API Endpoint

**POST /chat**

Example request:

```json
{
  "question": "What cuisines does AlKhan offer?",
  "thread_id": "test123"
}
```

Example response:

```json
{
  "response": "AlKhan Restaurant specifically offers Pakistani, Chinese, and Continental cuisines."
}
```

## Deployment

- Backend: Render
- Frontend: Lovable
- API: FastAPI
- Monitoring: LangSmith

## Key Features

- PDF-based knowledge retrieval
- Context-aware AI conversations
- Visitor-specific conversation IDs
- Input and output validation
- Restaurant policy awareness
- API integration
- Cloud deployment
- AI tracing and monitoring

## Future Improvements

- Improved retrieval accuracy
- Expanded restaurant knowledge base
- More comprehensive evaluation datasets
- Enhanced error handling
- Additional agent capabilities

## Author

**Fatima Ghaffar**

ADP Artificial Intelligence Student | Agentic AI Learner

---

*Built as an AI Agent development and deployment project.*
