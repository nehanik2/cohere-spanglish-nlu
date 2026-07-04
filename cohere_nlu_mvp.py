"""Minimal MVP: Spanglish intent classification using Cohere's Command model.

First step toward integrating Cohere into the MCP Server NLU Tool,
comparing Command against existing mBERT/XLM-R baselines.

Setup:
    pip install cohere
    export CO_API_KEY=blah blah   (free trial key: https://dashboard.cohere.com/api-keys)

Run:
    python cohere_nlu_mvp.py
"""

import os
import cohere

INTENTS = [
    "find_place",
    "get_directions",
    "ask_hours",
    "ask_price",
    "make_reservation",
    "general_chat",
]

PROMPT_TEMPLATE = """You are an intent classifier for Spanish-English code-switched (Spanglish) queries.

Classify the user query into exactly one of these intents:
{intents}

Respond with only the intent label, nothing else.

Query: {query}
Intent:"""


def classify_intent(client: cohere.ClientV2, query: str) -> str:
    response = client.chat(
        model="command-r-plus-08-2024",
        messages=[
            {
                "role": "user",
                "content": PROMPT_TEMPLATE.format(
                    intents="\n".join(f"- {i}" for i in INTENTS),
                    query=query,
                ),
            }
        ],
        temperature=0.0,
    )
    return response.message.content[0].text.strip()


def main():
    api_key = os.environ.get("CO_API_KEY")
    if not api_key:
        raise SystemExit("Set CO_API_KEY environment variable first.")

    client = cohere.ClientV2(api_key=api_key)

    test_queries = [
        "Donde esta el best coffee shop cerca de aqui?",
        "Necesito directions to the airport",
        "Cuanto cuesta el ticket para el museum?",
        "Book me una mesa para dos tonight",
        "Que hora abren the library manana?",
    ]

    print(f"{'QUERY':<55} INTENT")
    print("-" * 75)
    for q in test_queries:
        intent = classify_intent(client, q)
        print(f"{q:<55} {intent}")


if __name__ == "__main__":
    main()