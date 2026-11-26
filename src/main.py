import os
from pathlib import Path

from dotenv import load_dotenv

from src.evaluator import run_deepeval
from src.graph_store import (
    build_cypher_qa_chain,
    connect_aura_graph,
    create_llm,
    ingest_schemes,
)
from src.guardrails_rag import GuardrailedGraphRAG
from src.scraper import sanitize_url

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = str(PROJECT_ROOT / "config" / "config.yml")
DEFAULT_URL = "[https://www.tn.gov.in/scheme_list.php?dep_id=Mg==](https://www.tn.gov.in/scheme_list.php?dep_id=Mg==)"


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")

    source_url = sanitize_url(os.environ.get("TN_SCHEMES_URL", DEFAULT_URL))
    force_reingest = os.environ.get("FORCE_REINGEST", "false").strip().lower() == "true"

    llm = create_llm(model_name="gpt-4o-mini")
    graph = connect_aura_graph()
    ingest_schemes(
        graph=graph,
        llm=llm,
        source_url=source_url,
        force_reingest=force_reingest,
    )
    cypher_chain = build_cypher_qa_chain(graph=graph, llm=llm, top_k=100)

    def reconnect():
        fresh_graph = connect_aura_graph()
        fresh_chain = build_cypher_qa_chain(graph=fresh_graph, llm=llm, top_k=100)
        return fresh_graph, fresh_chain

    bot = GuardrailedGraphRAG(
        config_path=CONFIG_FILE,
        cypher_chain=cypher_chain,
        reconnect_fn=reconnect,
    )

    eval_questions = [
        "List all schemes stored in the database.",
        "Which schemes target small and marginal farmers or SC/ST farmers?",
    ]
    run_deepeval(bot=bot, questions=eval_questions)

    print("\n=== Tamil Nadu Schemes KG-RAG Chatbot Ready (type 'exit' to quit) ===")
    while True:
        user_q = input("You: ").strip()
        if not user_q or user_q.lower() in {"exit", "quit"}:
            break
        ans, _, blocked = bot.ask(user_q)
        print(f"\nBot [blocked={blocked}]:\n{ans}\n")


if __name__ == "__main__":
    main()