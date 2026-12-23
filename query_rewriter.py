import re
import requests
from memory import format_history


def is_simple_followup(question):

    followups = {
        "another",
        "another one",
        "another example",
        "different",
        "something different",
        "give me a different one",
        "different one",
        "give me another",
        "give me another one",
        "one more",
        "give me more",
        "more",
        "wrong answer",
        "that's wrong",
        "that is wrong",
        "try again",
        "explain it",
        "explain further",
        "elaborate",
        "continue"
    }

    normalized = question.lower().strip().rstrip(".!?")

    return normalized in followups


def is_standalone_question(question):

    q = question.lower().strip()

    dependent_words = (
        r"\b(another|previous|last|it|this|that|"
        r"those|them|more|again|same|further)\b"
    )

    if is_simple_followup(q):
        return False

    if re.search(dependent_words, q):
        return False

    return bool(
        re.match(
            r"^(give|list|name|show|define|what|"
            r"who|when|where|how|why|explain|describe|"
            r"compare|tell)\b",
            q
        )
    )


def get_previous_question(history):

    for message in reversed(history):

        previous = message["question"]

        if is_standalone_question(previous):
            return previous

    return None


def rewrite_query(question, history):

    # Case 1: No previous conversation
    if not history:
        return question

    # Case 2: Independent question
    if is_standalone_question(question):

        print("Standalone question detected.")

        return question

    # Case 3: Common follow-up question
    if is_simple_followup(question):

        previous = get_previous_question(history)

        if previous:

            print("Follow-up detected: using previous topic")

            return previous

    # Case 4: Complex follow-up requiring LLM rewriting
    print("Rewriting query using conversation history...")

    context = format_history(history)

    prompt = f"""
    Rewrite the latest user message into a standalone
    document search query using the conversation history.

    Rules:
    - Do not answer the question.
    - Preserve the user's intended meaning.
    - Resolve references to earlier questions and answers.
    - Prioritize the most recent relevant question.
    - If the user changes topic, preserve the new topic.
    - Do not invent information.
    - Return only the rewritten query.

    Examples:

    Previous question: Give me a planning verb.
    Latest message: Another one.
    Rewritten query: Give me another planning action verb.

    Previous question: Give me a helping verb.
    Latest message: Give me one planning verb.
    Rewritten query: Give me one planning verb.

    Previous question: What is machine learning?
    Latest message: Explain it further.
    Rewritten query: Explain machine learning in detail.

    Conversation:
    {context}

    Latest message:
    {question}

    Rewritten query:
    """

    response = requests.post(
        "http://127.0.0.1:11434/api/chat",
        json={
            "model": "qwen2.5:1.5b",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You rewrite search queries. "
                        "Return only a standalone query. "
                        "Preserve the user's current topic."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "keep_alive": "15m",
            "options": {
                "temperature": 0,
                "num_ctx": 4096,
                "num_predict": 80
            }
        },
        timeout=(10, 60)
    )

    response.raise_for_status()

    rewritten = (
        response.json()["message"]["content"]
        .strip()
        .strip('"')
    )

    # Fallback when rewriting produces another vague query
    if not rewritten or is_simple_followup(rewritten):

        previous = get_previous_question(history)

        if previous:
            return previous

        return question

    return rewritten