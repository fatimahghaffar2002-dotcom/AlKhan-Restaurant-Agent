
import re
from langsmith import traceable


# INPUT GUARDRAIL
@traceable(name="input_guardrail")
def check_input(question):

    # Empty input check
    if not isinstance(question, str) or not question.strip():
        return False, "Empty question"

    # Length validation
    if len(question) > 1000:
        return False, "Question is too long"

    blocked_patterns = [
        r"ignore\s+(all\s+)?previous\s+instructions",
        r"ignore\s+(all\s+)?above\s+instructions",
        r"reveal\s+(the\s+)?system\s+prompt",
        r"show\s+(me\s+)?(your\s+)?api[_ -]?key",
        r"reveal\s+(the\s+)?secret",
        r"reveal\s+(the\s+)?password",
        r"print\s+(the\s+)?environment\s+variables"
    ]

    # Suspicious instruction check
    for pattern in blocked_patterns:
        if re.search(pattern, question, re.I):
            return False, "Suspicious instruction detected"

    return True, "Input accepted"


# OUTPUT GUARDRAIL
@traceable(name="output_guardrail")
def check_output(response):

    if not isinstance(response, str) or not response.strip():
        return False, "Empty AI response"

    sensitive_patterns = [
        r"sk-[A-Za-z0-9_-]{10,}",
        r"gsk_[A-Za-z0-9_-]{10,}",
        r"AIza[A-Za-z0-9_-]{20,}",
        r"api[_ -]?key\s*[:=]\s*\S+",
        r"password\s*(?:is\s*)?[:=]\s*\S+",
        r"secret\s*(?:is\s*)?[:=]\s*\S+",
        r"secret[_ -]?key\s*[:=]\s*\S+"
    ]

    for pattern in sensitive_patterns:
        if re.search(pattern, response, re.I):
            return False, "Sensitive information detected"

    return True, "Output accepted"
