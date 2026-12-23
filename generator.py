import re
import requests

from query_rewriter import is_standalone_question


SYSTEM_PROMPT = """
You are NotesRAG, a document question-answering assistant.

Answer the user's question using the supplied document context.

If the answer is available, answer directly.

Do not use information outside the document context.

If the answer cannot be found, respond:
"The retrieved document context does not contain enough
information to answer this question."

Keep answers concise.
"""


FALLBACK_ANSWER = (
    "The retrieved document context does not contain "
    "enough information to answer this question."
)


def normalize_question(question):

    return question.lower().strip().rstrip(".!?")


def normalize_answer(answer):

    return " ".join(
        re.findall(r"\w+", answer.lower())
    )


def is_more_request(question):

    return normalize_question(question) in {
        "another",
        "another one",
        "another example",
        "give me another",
        "give me another one",
        "one more",
        "more",
        "give me more",
        "different",
        "different one",
        "something different",
        "give me a different one"
    }


def is_explanation_request(question):

    return normalize_question(question) in {
        "explain it",
        "explain that",
        "explain the previous one",
        "explain the last one",
        "explain further",
        "elaborate"
    }


def get_topic_history(history):

    topic_history = []

    for message in reversed(history or []):

        topic_history.append(message)

        previous_question = message["question"]

        if (
            not is_more_request(previous_question)
            and not is_explanation_request(previous_question)
            and is_standalone_question(previous_question)
        ):
            break

    return list(reversed(topic_history))


def build_context(results):

    context_parts = []

    for result in results:

        source = result.get("source", "Unknown")
        page = result.get("page", "Unknown")
        section = result.get("section", "General")
        text = result.get("text", "")

        context_parts.append(
            f"[Source: {source}, Page: {page}, "
            f"Section: {section}]\n{text}"
        )

    return "\n\n".join(context_parts)


def clean_answer(answer):

    answer = answer.strip()

    answer = re.split(
        r"\n\s*(?:User|Assistant|Human):",
        answer,
        maxsplit=1,
        flags=re.IGNORECASE
    )[0]

    return answer.strip()


def is_duplicate(answer, history):

    normalized = normalize_answer(answer)

    for message in history:

        previous = normalize_answer(
            message["answer"]
        )

        if previous and normalized == previous:
            return True

    return False


def request_model(messages):

    response = requests.post(
        "http://127.0.0.1:11434/api/chat",
        json={
            "model": "qwen2.5:1.5b",
            "messages": messages,
            "stream": False,
            "keep_alive": "15m",
            "options": {
                "temperature": 0,
                "num_ctx": 4096,
                "num_predict": 256
            }
        },
        timeout=(10, 180)
    )

    response.raise_for_status()

    answer = response.json()["message"]["content"]

    return clean_answer(answer)


def generate_answer(
    question,
    results,
    history=None,
    search_query=None
):

    # Reject irrelevant or empty retrieval results
    if not results:
        return FALLBACK_ANSWER

    history = history or []

    more_request = is_more_request(question)

    explanation_request = is_explanation_request(question)

    followup = (
        more_request
        or explanation_request
        or not is_standalone_question(question)
    )

    # Retrieve only the current conversation topic
    topic_history = (
        get_topic_history(history)
        if followup
        else []
    )

    # Reduce irrelevant context for simple follow-ups
    if more_request and results:

        top_section = results[0].get("section")

        if top_section and top_section != "General":

            results = [
                result
                for result in results
                if result.get("section") == top_section
            ]

    context = build_context(results)

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    # Add relevant conversation history
    for message in topic_history:

        messages.append({
            "role": "user",
            "content": message["question"]
        })

        messages.append({
            "role": "assistant",
            "content": message["answer"]
        })

    extra_instruction = ""

    # Handle requests for another example
    if more_request and topic_history:

        previous_answers = "\n".join(
            message["answer"]
            for message in topic_history
        )

        extra_instruction = f"""
Previous answers on this topic:

{previous_answers}

Give a different example from the same document section.

Do not repeat any previous answer.

Return only one new example.
"""

    # Handle requests to explain the previous answer
    elif explanation_request and history:

        previous_answer = history[-1]["answer"]

        extra_instruction = f"""
The immediately previous answer was:

{previous_answer}

Explain only this answer using the document context.

Do not list unrelated examples.
"""

    prompt = f"""
Document context:

{context}

Search topic:
{search_query or question}

Latest user question:
{question}

{extra_instruction}

Answer using the document context:
"""

    messages.append({
        "role": "user",
        "content": prompt
    })

    # Generate initial answer
    answer = request_model(messages)

    # Validate follow-up answers
    if more_request and topic_history:

        previous_answers = [
            message["answer"]
            for message in topic_history
        ]

        # Maximum two retries
        for attempt in range(2):

            if answer and not is_duplicate(
                answer,
                topic_history
            ):
                break

            print(
                f"Duplicate or empty answer detected. "
                f"Retry {attempt + 1}/2..."
            )

            retry_prompt = f"""
Document context:

{context}

Topic:
{search_query or question}

Previously used answers:

{", ".join(previous_answers)}

Choose ONE different example from the document.

Do not return any previously used answer.

Return only the new example.
"""

            retry_messages = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": retry_prompt
                }
            ]

            answer = request_model(retry_messages)

        # Prevent repeated answers after all retries
        if not answer or is_duplicate(
            answer,
            topic_history
        ):

            return (
                "I couldn't generate a different answer "
                "from the available document context."
            )

    return answer or FALLBACK_ANSWER