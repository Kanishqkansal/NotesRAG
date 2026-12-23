import redis
import json

r = redis.Redis(
    host="127.0.0.1",
    port=6379,
    decode_responses=True,
    socket_connect_timeout=5,
    socket_timeout=5
)


def save_message(session_id, question, answer):

    message = {
        "question": question,
        "answer": answer
    }

    r.rpush(
        f"chat:{session_id}",
        json.dumps(message)
    )


def get_history(session_id, limit=3):

    messages = r.lrange(
        f"chat:{session_id}",
        -limit,
        -1
    )

    return [json.loads(msg) for msg in messages]


def format_history(history):

    conversation = []

    for msg in history:
        conversation.append(
            f"User: {msg['question'][:500]}\n"
            f"Assistant: {msg['answer'][:600]}"
        )

    return "\n\n".join(conversation)