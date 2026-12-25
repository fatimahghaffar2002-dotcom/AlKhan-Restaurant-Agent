
import os

from dotenv import load_dotenv
from typing import Annotated
from guardrails import check_input, check_output

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

from Rag import initialize_rag, retrieve_documents


# ENVIRONMENT VARIABLES

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY missing in .env")


# INITIALIZE RAG

vector_db, embeddings = initialize_rag()


# CREATE RAG TOOL

@tool
def restaurant_knowledge_search(question: str) -> str:
    """
    Search AlKhan Restaurant's official knowledge base.
    Use this tool for questions about branches, menu,
    timings, contact details, policies and ordering.
    """

    documents = retrieve_documents(
        question,
        vector_db,
        embeddings
    )

    if not documents:
        return "No relevant information found."

    context = "\n\n".join(documents)

    return context


# REGISTER TOOLS

tools = [restaurant_knowledge_search]


# CREATE GROQ LLM

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

llm_with_tools = llm.bind_tools(tools)



# ASSISTANT NODE

def assistant_node(state: MessagesState):

    # Get the latest customer question
    question = state["messages"][-1].content

    # ALWAYS RETRIEVE KNOWLEDGE
    documents = retrieve_documents(
        question,
        vector_db,
        embeddings
    )

    if documents:
        context = "\n\n".join(documents)
    else:
        context = "NO RELEVANT INFORMATION FOUND."

    system_message = SystemMessage(content=f"""
You are AlKhan Restaurant's AI assistant.

OFFICIAL KNOWLEDGE BASE:
{context}

STRICT RULES:

1. Answer restaurant questions using ONLY the knowledge
   provided above.

2. If the exact requested information is unavailable,
   but related information exists in the knowledge base,
   provide the available information and clearly mention
   what is not confirmed.

   For example:
   If asked how many cuisines AlKhan offers, mention
   Pakistani, Chinese and Continental cuisines, but
   clarify that the exact total is not confirmed.

   Use the fallback response only when no relevant
   information is available.
   "Sorry, this information is not available in my
   knowledge base. Please contact AlKhan Restaurant
   for confirmation."

3. Never treat menu item names as ingredient information.

4. Never combine unrelated menu items to create an
   ingredient list.

5. Never invent prices, ingredients, categories,
   timings, branches or policies.

6. Never invent website links or ordering URLs.

7. You cannot place real orders or reservations.

8. Never claim an order or reservation has been placed.

9. Do not use previous assistant answers as evidence.

10. Be polite, concise and conversational.
11. A menu listing does not guarantee current availability.
    Never promise that an item is currently in stock.
    Clearly distinguish listed menu items from confirmed availability.
""")

    response = llm_with_tools.invoke(
        [system_message] + state["messages"]
    )

    return {
        "messages": [response]
    }


graph = StateGraph(MessagesState)
graph.add_node("assistant", assistant_node)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "assistant")
graph.add_conditional_edges("assistant", tools_condition)
graph.add_edge("tools", "assistant")


# CONVERSATION MEMORY
memory = MemorySaver()

# COMPILE GRAPH
app = graph.compile(checkpointer=memory)


# RUN AGENT

if __name__ == "__main__":

    print("\nAlKhan Tool Calling Agent Started!")

    while True:

        question = input(
            "\nAsk something (exit to stop): "
        )

        if question.lower().strip() == "exit":
            print("Agent stopped.")
            break

        if not question.strip():
            print("Please enter a question.")
            continue
                # INPUT GUARDRAIL
        is_valid, message = check_input(question)

        if not is_valid:
            print("\nGuardrail:", message)
            print("Assistant: Sorry, I cannot process this request.")
            continue

        try:

            result = app.invoke(
                {"messages": [HumanMessage(content=question)]},
                config={
                    "configurable": {
                        "thread_id": "alkhan_customer_1"
                    }
                }
            )
            answer = result["messages"][-1].content

            # OUTPUT GUARDRAIL
            is_safe, message = check_output(answer)

            if not is_safe:
                print("\nGuardrail:", message)
                print("Assistant: Sorry, I cannot provide this response.")
            else:
                print("\nAssistant:", answer)

        except Exception as error:
            print("\nError:", error)