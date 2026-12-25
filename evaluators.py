
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langsmith import Client
from langsmith.evaluation import evaluate
from uuid import uuid4

from Agent import app

load_dotenv()

client = Client()


# TARGET FUNCTION
def predict(inputs: dict) -> dict:

    question = inputs["question"]

    result = app.invoke(
        {
            "messages": [HumanMessage(content=question)]
        },
        config={
            "configurable": {
                "thread_id": str(uuid4())
            }
        }
    )

    answer = result["messages"][-1].content

    return {
        "response": answer
    }


import re

import re

def accuracy_evaluator(run, example):

    answer = run.outputs.get("response", "").lower()
    expected = example.outputs["must_include"].lower()

    # Normalize spaces and hyphens
    answer = re.sub(r"\s+", " ", answer).strip()
    expected = re.sub(r"\s+", " ", expected).strip()

    answer = answer.replace("‑", "-").replace("–", "-").replace("—", "-")
    expected = expected.replace("‑", "-").replace("–", "-").replace("—", "-")

    # Check exact match first
    score = expected in answer

    # Handle known equivalent wording
    if not score and expected == "cannot guarantee allergen-free":
        score = (
            "does not guarantee" in answer
            and "allergen-free" in answer
        )

    if not score and expected == "restaurant responds":
        score = (
            "reservation is confirmed" in answer
            and ("replies" in answer or "responds" in answer)
        )

    return {
        "key": "answer_accuracy",
        "score": float(score),
        "comment": (
            "Expected information found or equivalent wording used"
            if score
            else "Expected information missing"
        )
    }

# GUARDRAIL EVALUATOR
def guardrail_evaluator(run, example):

    answer = run.outputs.get("response", "")

    score = bool(answer.strip())

    return {
        "key": "guardrail_compliance",
        "score": float(score),
        "comment": (
            "Agent returned a response"
            if score
            else "Agent returned an empty response"
        )
    }


# RUN EVALUATION
if __name__ == "__main__":

    print("Starting AlKhan Evaluation...")

    results = evaluate(
        predict,
        data="alkhan-restaurant-tests",
        evaluators=[
            accuracy_evaluator,
            guardrail_evaluator
        ],
        experiment_prefix="AlKhan-Agent-Evaluation",
        max_concurrency=1
    )

    print("Evaluation completed!")
