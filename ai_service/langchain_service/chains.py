"""Composable LCEL chains using LangChain Expression Language (pipe operator `|`).

Key concepts for learning:
- Runnable interface:
  - Prompt templates, chat models, and output parsers all implement Runnable,
    so they share `.invoke()`, `.ainvoke()`, `.batch()`, and `.stream()`.
- LCEL & pipe operator (`|`):
  - `prompt | llm | parser` wires components together left-to-right:
    dict -> PromptTemplate -> ChatPromptValue -> ChatNVIDIA -> AIMessage -> Parser -> output.
- Chain composition:
  - Each step stays small, reusable, and testable without deprecated LLMChain
    or ConversationChain classes.
- Output parsers vs. native structured outputs:
  - StrOutputParser: extracts plain string text from AIMessage.content.
  - JsonOutputParser: parses JSON text into a Python dict (no schema checks).
  - PydanticOutputParser: injects schema instructions into the prompt and
    parses + validates the model's text reply into a Pydantic model.
  - with_structured_output(): uses the model/API's native structured output or
    tool-calling mode when supported (not every NVIDIA NIM model supports it).
"""

from __future__ import annotations

from typing import Any

from langchain_core.output_parsers import (
    JsonOutputParser,
    PydanticOutputParser,
    StrOutputParser,
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from langchain_service.model import get_chat_model
from langchain_service.prompts import (
    classification_prompt,
    customer_support_prompt,
    summarization_prompt,
)
from schemas import ClassificationResult

# Reusable parsers
str_parser = StrOutputParser()
json_parser = JsonOutputParser()
pydantic_classifier_parser = PydanticOutputParser(pydantic_object=ClassificationResult)


def build_support_chain(llm: Any | None = None) -> Runnable:
    """Customer support chain: dict -> ChatPromptTemplate -> ChatNVIDIA -> str."""
    model = llm or get_chat_model(temperature=0.3, max_tokens=512)
    return customer_support_prompt | model | str_parser


def build_classification_chain(llm: Any | None = None) -> Runnable:
    """Classification chain returning a validated ClassificationResult."""
    model = llm or get_chat_model(temperature=0, max_tokens=256)
    prompt = classification_prompt.partial(
        format_instructions=pydantic_classifier_parser.get_format_instructions()
    )
    return prompt | model | pydantic_classifier_parser


def build_json_classification_chain(llm: Any | None = None) -> Runnable:
    """Alternative classification chain using JsonOutputParser (returns dict)."""
    model = llm or get_chat_model(temperature=0, max_tokens=256)
    prompt = classification_prompt.partial(
        format_instructions=pydantic_classifier_parser.get_format_instructions()
    )
    return prompt | model | json_parser


def build_summarization_chain(llm: Any | None = None) -> Runnable:
    """Summarization chain: complaint text -> concise summary string."""
    model = llm or get_chat_model(temperature=0.2, max_tokens=200)
    return summarization_prompt | model | str_parser


def run_support_chat(message: str, company: str = "CloudDesk") -> str:
    """Run the customer support LCEL chain synchronously."""
    chain = build_support_chain()
    return chain.invoke({"company": company, "message": message.strip()})


def run_support_batch(messages: list[str], company: str = "CloudDesk") -> list[str]:
    """Run multiple messages through the support chain using .batch()."""
    chain = build_support_chain()
    inputs = [{"company": company, "message": msg.strip()} for msg in messages]
    return chain.batch(inputs)


def run_classification(message: str) -> ClassificationResult:
    """Run the Pydantic-validated intent classification LCEL chain."""
    chain = build_classification_chain()
    return chain.invoke({"message": message.strip()})


def run_summarization(message: str) -> str:
    """Run the complaint summarization LCEL chain."""
    chain = build_summarization_chain()
    return chain.invoke({"message": message.strip()})


def run_structured_classification(message: str) -> ClassificationResult:
    """Demonstrate native llm.with_structured_output() when model supports it."""
    llm = get_chat_model(temperature=0, max_tokens=256)
    try:
        structured_llm = llm.with_structured_output(ClassificationResult)
    except NotImplementedError as exc:
        raise RuntimeError(
            "Configured NVIDIA model does not support with_structured_output()."
        ) from exc

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Classify the customer support message according to the schema. "
                "Do not invent customer information.",
            ),
            ("human", "{message}"),
        ]
    )
    chain = prompt | structured_llm
    return chain.invoke({"message": message.strip()})
