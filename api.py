
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage
from Agent import app, check_input, check_output

api = FastAPI(
    title="AlKhan Restaurant AI API",
    description="Backend API for AlKhan Restaurant Agent",
    version="1.0.0"
)

# Local frontend testing only
api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    thread_id: str = Field(
        default="alkhan_web_demo",
        min_length=1,
        max_length=100
    )


@api.get("/")
def home():
    return {
        "message": "AlKhan Restaurant AI API is running!"
    }


@api.get("/health")
def health():
    return {"status": "healthy"}


@api.post("/chat")
def chat(request: ChatRequest):

    is_valid, message = check_input(request.question)

    if not is_valid:
        raise HTTPException(
            status_code=400,
            detail="Sorry, I cannot process this request."
        )

    try:
        result = app.invoke(
            {
                "messages": [
                    HumanMessage(content=request.question)
                ]
            },
            config={
                "configurable": {
                    "thread_id": request.thread_id
                }
            }
        )

        answer = result["messages"][-1].content

        is_safe, message = check_output(answer)

        if not is_safe:
            return {
                "response": "Sorry, I cannot provide this response."
            }

        return {"response": answer}

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Something went wrong. Please try again."
        )
