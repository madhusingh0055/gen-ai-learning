"""Independently executable examples of LangChain & advanced LCEL Runnables.

Run offline concept demos (no network needed):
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
from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnableSequence,
)

from langchain_service.agent import run_langchain_agent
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
from langchain_service.runnables import (
    attach_retry_and_fallback,
    make_runnable_config,
    normalize_lambda,
)
from langchain_service.tools import (
    LANGCHAIN_TOOLS,
    customer_details_base_tool,
    customer_details_structured_tool,
)
from langchain_service.workflows import (
    build_complaint_analysis_workflow,
    get_workflow_graph_text,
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


def demo_prompt_templates() -> None:
    """Show PromptTemplate, ChatPromptTemplate, and MessagesPlaceholder."""
    print("\n=== 2. Prompt Templates ===")
    print("PromptTemplate:", basic_prompt_template.format(company="CloudDesk", message="Reset password"))
    formatted = customer_support_prompt.invoke({"company": "CloudDesk", "message": "How can you help me?"})
    print("ChatPromptTemplate:", len(formatted.to_messages()), "messages")
    with_history = customer_support_with_history_prompt.invoke(
        {
            "company": "CloudDesk",
            "history": [HumanMessage(content="My name is Rahul."), AIMessage(content="Hello Rahul!")],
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


async def demo_advanced_runnables_offline() -> None:
    """Demonstrate RunnableSequence, Lambda, Parallel, Passthrough, Branch, Config,
    invoke/ainvoke/batch/abatch/stream/astream, with_retry, with_fallbacks, and get_graph().
    """
    print("\n=== 4. Advanced LCEL Runnables (Offline) ===")

    # RunnableSequence + RunnableLambda
    seq = RunnableSequence(
        normalize_lambda,
        RunnableLambda(lambda s: f"preprocessed: {s}"),
    )
    print("RunnableSequence.invoke():", seq.invoke("  I Was CHARGED Twice!  "))
    print("RunnableSequence.ainvoke():", await seq.ainvoke("  REFUND please "))
    print("RunnableSequence.batch():", seq.batch([" One ", " TWO "]))
    print("RunnableSequence.abatch():", await seq.abatch([" Alpha ", " Beta "]))
    print("RunnableSequence.stream():", list(seq.stream(" Stream Me ")))
    astream_chunks = [chunk async for chunk in seq.astream(" AStream Me ")]
    print("RunnableSequence.astream():", astream_chunks)

    # RunnableParallel + RunnablePassthrough.assign()
    parallel = RunnableParallel(
        intent=RunnableLambda(lambda x: "billing"),
        summary=RunnableLambda(lambda x: f"Summary of: {x['message']}"),
    )
    passthrough_chain = RunnablePassthrough.assign(analysis=parallel)
    config = make_runnable_config(
        "demo_passthrough_parallel",
        tags=["demo", "offline"],
        metadata={"session": "runnables"},
        max_concurrency=2,
    )
    print(
        "RunnablePassthrough.assign() + Parallel:",
        passthrough_chain.invoke({"message": "I was charged twice."}, config=config),
    )

    # RunnableBranch (deterministic routing)
    router = RunnableBranch(
        (lambda x: x["intent"] == "billing", RunnableLambda(lambda _: "-> Billing specialist")),
        (lambda x: x["intent"] == "refund", RunnableLambda(lambda _: "-> Refund specialist")),
        RunnableLambda(lambda _: "-> General support"),
    )
    print("RunnableBranch (billing):", router.invoke({"intent": "billing"}))
    print("RunnableBranch (other):", router.invoke({"intent": "general"}))

    # with_retry() recovering from a transient TimeoutError
    state = {"calls": 0}

    def _flaky(_x: str) -> str:
        state["calls"] += 1
        if state["calls"] == 1:
            raise TimeoutError("Simulated transient timeout")
        return "Recovered on retry!"

    retrying = attach_retry_and_fallback(RunnableLambda(_flaky), label="flaky_demo", retry_attempts=2)
    print("with_retry() recovery:", retrying.invoke("test"))

    # with_fallbacks() returning deterministic unavailability message
    always_down = RunnableLambda(lambda _x: (_ for _ in ()).throw(ConnectionError("Simulated outage")))
    with_fb = attach_retry_and_fallback(always_down, label="outage_demo", retry_attempts=2)
    print("with_fallbacks() message:", with_fb.invoke("test"))

    # get_graph() workflow visualization
    demo_workflow = build_complaint_analysis_workflow(
        classification_chain=RunnableLambda(
            lambda _x: {
                "intent": "billing",
                "priority": "high",
                "summary": "Duplicate charge",
            }
        ),
        sentiment_chain=RunnableLambda(lambda _x: "negative"),
        summary_chain=RunnableLambda(lambda _x: "Customer charged twice."),
        route_chains={
            r: RunnableLambda(lambda _x, name=r: f"Handled by {name}")
            for r in ("billing", "refund", "account", "technical", "general")
        },
    )
    print("\n=== 5. Workflow Graph (get_graph) ===")
    print(get_workflow_graph_text(demo_workflow))


def demo_langchain_tools_offline() -> None:
    """Compare @tool, StructuredTool.from_function(), and BaseTool schemas."""
    print("\n=== 5b. LangChain Tools & Auto-Generated JSON Schemas ===")
    for t in (
        LANGCHAIN_TOOLS[0],
        customer_details_structured_tool,
        customer_details_base_tool,
    ):
        schema = t.args_schema.model_json_schema()
        print(f"{t.name} ({type(t).__name__}): required={schema.get('required')}, props={list(schema.get('properties', {}).keys())}")


def demo_agent_comparison(message: str = "Investigate whether cust_001 was charged twice and whether a refund exists.") -> None:
    """Compare native Python agent (agent.py) vs. LangChain create_agent()."""
    from pathlib import Path
    import agent as native_agent

    native_loc = len(Path(r"d:\Gen AI\ai_service\agent.py").read_text(encoding="utf-8").splitlines())
    lc_loc = len(Path(r"d:\Gen AI\ai_service\langchain_service\agent.py").read_text(encoding="utf-8").splitlines())
    mw_loc = len(Path(r"d:\Gen AI\ai_service\langchain_service\middleware.py").read_text(encoding="utf-8").splitlines())

    print("\n=== Agent Comparison (Native vs. LangChain create_agent) ===")
    print(f"Lines of code: native agent.py={native_loc}, langchain agent.py={lc_loc} (+ middleware.py={mw_loc})")
    print("Native loop: explicit Python for-loop with manual message/tool_call tracking")
    print("LangChain loop: create_agent() (internally built on LangGraph) + composable middleware")

    if "--live" in sys.argv:
        native_res = native_agent.run_agent(message)
        lc_res = run_langchain_agent(message)
        print("Native result:", {k: native_res[k] for k in ("status", "iterations", "tools_used")})
        print("LangChain result:", {k: lc_res[k] for k in ("status", "model_calls", "tools_used", "execution_time_ms", "total_tokens")})


def demo_live_calls() -> None:
    """Demonstrate live ChatNVIDIA calls and LCEL chains."""
    print("\n=== 6. Live ChatNVIDIA Calls ===")
    messages = [
        SystemMessage(content="You are a concise CloudDesk assistant."),
        HumanMessage(content="Say hello in one short sentence."),
    ]
    print("invoke():", invoke_model(messages).content)
    print("ainvoke():", asyncio.run(ainvoke_model(messages)).content)
    print("batch():", [m.content for m in batch_model(["Hi!", "What do you do?"])])
    print("stream(): ", end="", flush=True)
    for chunk in stream_model(messages):
        print(chunk.content, end="", flush=True)
    print()

    print("\n=== 7. Live LCEL Chains ===")
    print("Support chain:", build_support_chain().invoke({"company": "CloudDesk", "message": "How can you help me?"}))
    print("Classification chain:", build_classification_chain().invoke({"message": "I was charged twice."}))
    print(
        "Summarization chain:",
        build_summarization_chain().invoke(
            {"message": "I paid yesterday, my card was charged, but my account is still inactive."}
        ),
    )

    print("\n=== 8. with_structured_output() ===")
    try:
        print(run_structured_classification("I want a refund."))
    except Exception as exc:
        print(f"Structured output not supported or failed: {exc}")


if __name__ == "__main__":
    demo_message_types()
    demo_prompt_templates()
    demo_output_parsers_offline()
    asyncio.run(demo_advanced_runnables_offline())
    demo_langchain_tools_offline()
    demo_agent_comparison()
    if "--live" in sys.argv:
        demo_live_calls()
    else:
        print("\nTip: Run with --live to execute live NVIDIA NIM calls.")
