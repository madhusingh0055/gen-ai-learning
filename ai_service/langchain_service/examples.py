"""Independently executable examples of LangChain fundamentals.

Run offline concept demos (messages, prompt templates, schema instructions):
    python -m langchain_service.examples

Run live NVIDIA NIM examples as well:
    python -m langchain_service.examples --live
"""

from __future__ import annotations

import asyncio
import sys

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser

from langchain_service.chains import (
    build_classification_chain,
    build_summarization_chain,
    build_support_chain,
    pydantic_classifier_parser,
    run_structured_classification,
)
from langchain_service.model import (
    ainvoke_model,
    batch_model,
    invoke_model,
    stream_model,
)
from langchain_service.prompts import (
    basic_prompt_template,
    customer_support_prompt,
    customer_support_with_history_prompt,
)


def demo_message_types() -> None:
    """Compare typed LangChain message objects with OpenAI SDK message dicts."""
    print("\n=== 1. LangChain Message Types ===")
    messages = [
        SystemMessage(content="You are a helpful CloudDesk assistant."),
        HumanMessage(content="My name is Rahul."),
        AIMessage(content="Hello Rahul! How can I help you today?"),
        ToolMessage(content='{"subscription_plan": "pro"}', tool_call_id="call_1"),
    ]
    for msg in messages:
        print(f"{type(msg).__name__}: role={msg.type}, content={msg.content!r}")

    # OpenAI SDK equivalent uses plain dictionaries:
    # {"role": "system", "content": "..."}, {"role": "user", "content": "..."},
    # {"role": "assistant", "content": "..."}, {"role": "tool", "tool_call_id": "call_1", "content": "..."}


def demo_prompt_templates() -> None:
    """Show PromptTemplate, ChatPromptTemplate, and MessagesPlaceholder."""
    print("\n=== 2. Prompt Templates ===")
    print("PromptTemplate:", basic_prompt_template.format(company="CloudDesk", message="Reset password"))

    formatted = customer_support_prompt.invoke(
        {"company": "CloudDesk", "message": "How can you help me?"}
    )
    print("ChatPromptTemplate:", formatted.to_messages())

    with_history = customer_support_with_history_prompt.invoke(
        {
            "company": "CloudDesk",
            "history": [
                HumanMessage(content="My name is Rahul."),
                AIMessage(content="Hello Rahul!"),
            ],
            "message": "What is my name?",
        }
    )
    print("MessagesPlaceholder count:", len(with_history.to_messages()))


def demo_output_parsers_offline() -> None:
    """Demonstrate StrOutputParser, JsonOutputParser, and PydanticOutputParser."""
    print("\n=== 3. Output Parsers (Offline) ===")
    sample_ai = AIMessage(content="Hello from LangChain!")
    print("StrOutputParser:", StrOutputParser().invoke(sample_ai))

    sample_json = AIMessage(
        content=(
            '{"intent": "billing", "sub_intent": "duplicate_payment", '
            '"priority": "high", "sentiment": "negative", '
            '"summary": "Customer was charged twice.", "requires_action": true}'
        )
    )
    print("JsonOutputParser:", JsonOutputParser().invoke(sample_json))
    print("PydanticOutputParser:", repr(pydantic_classifier_parser.invoke(sample_json)))


def demo_live_calls() -> None:
    """Demonstrate invoke(), ainvoke(), batch(), stream(), LCEL, and structured output."""
    print("\n=== 4. Live ChatNVIDIA Calls ===")
    messages = [
        SystemMessage(content="You are a concise CloudDesk assistant."),
        HumanMessage(content="Say hello in one short sentence."),
    ]

    print("invoke():", invoke_model(messages).content)
    print("ainvoke():", asyncio.run(ainvoke_model(messages)).content)
    print(
        "batch():",
        [m.content for m in batch_model(["Hi!", "What do you do?"])],
    )

    print("stream(): ", end="", flush=True)
    for chunk in stream_model(messages):
        print(chunk.content, end="", flush=True)
    print()

    print("\n=== 5. LCEL Chains ===")
    print(
        "Support chain:",
        build_support_chain().invoke({"company": "CloudDesk", "message": "How can you help me?"}),
    )
    print(
        "Classification chain:",
        build_classification_chain().invoke({"message": "I was charged twice."}),
    )
    print(
        "Summarization chain:",
        build_summarization_chain().invoke(
            {"message": "I paid yesterday, my card was charged, but my account is still inactive."}
        ),
    )

    print("\n=== 6. with_structured_output() ===")
    try:
        print(run_structured_classification("I want a refund."))
    except Exception as exc:
        print(f"Structured output not supported or failed: {exc}")


if __name__ == "__main__":
    demo_message_types()
    demo_prompt_templates()
    demo_output_parsers_offline()
    if "--live" in sys.argv:
        demo_live_calls()
    else:
        print("\nTip: Run with --live to execute live NVIDIA NIM calls.")
