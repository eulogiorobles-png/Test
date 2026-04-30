"""
LangChain + Anthropic integration demo.

Install dependencies:
    pip install -r requirements.txt

Set your API key:
    export ANTHROPIC_API_KEY="your-key-here"
"""

import os
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate


def basic_chat() -> None:
    """Simple single-turn chat."""
    llm = ChatAnthropic(
        model="claude-opus-4-7",
        api_key=os.environ["ANTHROPIC_API_KEY"],
        max_tokens=1024,
    )

    response = llm.invoke([HumanMessage(content="What is the capital of France?")])
    print("=== Basic Chat ===")
    print(response.content)
    print()


def system_prompt_chat() -> None:
    """Chat with a system prompt."""
    llm = ChatAnthropic(
        model="claude-opus-4-7",
        max_tokens=1024,
    )

    messages = [
        SystemMessage(content="You are a concise assistant. Reply in one sentence."),
        HumanMessage(content="Explain what LangChain is."),
    ]

    response = llm.invoke(messages)
    print("=== System Prompt Chat ===")
    print(response.content)
    print()


def prompt_template_chain() -> None:
    """Chain a prompt template with the model."""
    llm = ChatAnthropic(
        model="claude-opus-4-7",
        max_tokens=512,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are an expert in {domain}. Be brief and precise."),
            ("human", "{question}"),
        ]
    )

    chain = prompt | llm

    response = chain.invoke(
        {
            "domain": "Python programming",
            "question": "What is a list comprehension?",
        }
    )
    print("=== Prompt Template Chain ===")
    print(response.content)
    print()


def streaming_chat() -> None:
    """Stream tokens as they are generated."""
    llm = ChatAnthropic(
        model="claude-opus-4-7",
        max_tokens=256,
        streaming=True,
    )

    print("=== Streaming Chat ===")
    for chunk in llm.stream([HumanMessage(content="Count from 1 to 5.")]):
        print(chunk.content, end="", flush=True)
    print("\n")


def multi_turn_conversation() -> None:
    """Simulate a multi-turn conversation."""
    from langchain_core.messages import AIMessage

    llm = ChatAnthropic(
        model="claude-opus-4-7",
        max_tokens=512,
    )

    history = [HumanMessage(content="My name is Alice.")]
    response = llm.invoke(history)
    history.append(AIMessage(content=response.content))

    history.append(HumanMessage(content="What is my name?"))
    response = llm.invoke(history)

    print("=== Multi-Turn Conversation ===")
    print(response.content)
    print()


if __name__ == "__main__":
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY environment variable is not set.\n"
            "Run: export ANTHROPIC_API_KEY='your-key-here'"
        )

    basic_chat()
    system_prompt_chat()
    prompt_template_chain()
    streaming_chat()
    multi_turn_conversation()
