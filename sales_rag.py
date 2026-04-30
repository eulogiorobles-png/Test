"""
Sales RAG system: reads CSV from stdin, embeds records into Chroma,
then answers questions using Anthropic Claude via LangChain.

CSV format (semicolon-separated, no header required):
    product-name;client-id;date;quantity

Usage:
    cat sales.csv | python sales_rag.py
    echo "Widget A;C001;2024-01-15;50" | python sales_rag.py

Environment:
    ANTHROPIC_API_KEY  — required
    CHROMA_DIR         — optional, default: ./chroma_sales_db
    EMBED_MODEL        — optional, default: all-MiniLM-L6-v2
"""

import os
import sys

from langchain_anthropic import ChatAnthropic
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings

CHROMA_DIR = os.environ.get("CHROMA_DIR", "./chroma_sales_db")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2")
RETRIEVAL_K = 6


# ---------------------------------------------------------------------------
# CSV parsing
# ---------------------------------------------------------------------------

def _parse_line(line: str, lineno: int) -> dict | None:
    """Return a dict for a valid sales line, or None on bad format."""
    line = line.strip()
    if not line or line.startswith("#"):
        return None

    parts = line.split(";")
    if len(parts) != 4:
        print(
            f"  [warning] line {lineno}: expected 4 fields, got {len(parts)} — skipped",
            file=sys.stderr,
        )
        return None

    product, client_id, date, quantity = (p.strip() for p in parts)
    if not all([product, client_id, date, quantity]):
        print(
            f"  [warning] line {lineno}: empty field(s) — skipped",
            file=sys.stderr,
        )
        return None

    return {
        "product": product,
        "client_id": client_id,
        "date": date,
        "quantity": quantity,
    }


def _row_to_document(row: dict) -> Document:
    """Convert a parsed sales row to a LangChain Document."""
    text = (
        f"Product: {row['product']}. "
        f"Client ID: {row['client_id']}. "
        f"Date: {row['date']}. "
        f"Quantity sold: {row['quantity']}."
    )
    return Document(page_content=text, metadata=row)


def read_csv_from_stdin() -> tuple[list[Document], int]:
    """Read all CSV lines from stdin; return (documents, skipped_count)."""
    docs: list[Document] = []
    skipped = 0

    for lineno, raw in enumerate(sys.stdin, start=1):
        row = _parse_line(raw, lineno)
        if row is None:
            if raw.strip() and not raw.strip().startswith("#"):
                skipped += 1
            continue
        docs.append(_row_to_document(row))

    return docs, skipped


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------

def build_vectorstore(docs: list[Document]) -> Chroma:
    """Embed documents with HuggingFace and persist to Chroma."""
    print(f"Loading embedding model '{EMBED_MODEL}'…", flush=True)
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    print(f"Embedding {len(docs)} records and writing to '{CHROMA_DIR}'…", flush=True)
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    return vectorstore


# ---------------------------------------------------------------------------
# RAG chain (LCEL)
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a sales data analyst. Use only the sales records provided below "
    "to answer the user's question. Be specific: include product names, "
    "client IDs, dates, and quantities when relevant. "
    "If the answer cannot be determined from the records, say so clearly.\n\n"
    "Sales records:\n{context}"
)


def build_rag_chain(vectorstore: Chroma):
    """Return an LCEL chain: question → retrieved context → Anthropic answer."""
    llm = ChatAnthropic(model="claude-opus-4-7", max_tokens=1024)

    retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVAL_K})

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", _SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )

    def format_docs(docs: list[Document]) -> str:
        return "\n\n".join(
            f"[{i + 1}] {doc.page_content}" for i, doc in enumerate(docs)
        )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


# ---------------------------------------------------------------------------
# Interactive Q&A loop
# ---------------------------------------------------------------------------

def interactive_qa(chain) -> None:
    """Stream answers to user questions until EOF or 'quit'."""
    print("\n" + "=" * 60)
    print("Sales Q&A ready. Ask anything about the loaded records.")
    print("Type 'quit' or press Ctrl-D to exit.")
    print("=" * 60 + "\n")

    while True:
        try:
            question = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            print("Goodbye.")
            break

        print("Answer: ", end="", flush=True)
        for chunk in chain.stream(question):
            print(chunk, end="", flush=True)
        print("\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        sys.exit(
            "Error: ANTHROPIC_API_KEY is not set.\n"
            "Run: export ANTHROPIC_API_KEY='your-key-here'"
        )

    if sys.stdin.isatty():
        sys.exit(
            "No CSV data detected on stdin.\n"
            "Usage: cat sales.csv | python sales_rag.py"
        )

    print("Reading sales CSV from stdin…")
    docs, skipped = read_csv_from_stdin()

    if not docs:
        sys.exit("Error: no valid records found in the input.")

    print(f"Parsed {len(docs)} record(s) ({skipped} skipped).")

    vectorstore = build_vectorstore(docs)
    print(f"Vector store ready ({len(docs)} documents in '{CHROMA_DIR}').")

    chain = build_rag_chain(vectorstore)
    interactive_qa(chain)


if __name__ == "__main__":
    main()
