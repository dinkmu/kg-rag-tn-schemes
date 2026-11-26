import os
import re
import time
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from deepeval import evaluate
from deepeval.evaluate.configs import CacheConfig
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from langchain_openai import ChatOpenAI
from nemoguardrails import Guardrails, RailsConfig

load_dotenv()

BASE_URL = "https://www.tn.gov.in/scheme_list.php?dep_id=Mg=="
CONFIG_PATH = "./config/test_config.yml"
REFUSAL_MESSAGE = "I'm sorry, I can't respond to that."
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 1. Connect to Neo4j AuraDB
graph = Neo4jGraph(
    url=os.environ["NEO4J_URI"],
    username=os.environ["NEO4J_USERNAME"],
    password=os.environ["NEO4J_PASSWORD"],
    database=os.environ.get("NEO4J_DATABASE", "neo4j"),
)


# 2. Scrape Tamil Nadu Schemes & Ingest into AuraDB
def fetch_soup(url: str) -> BeautifulSoup:
    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "html.parser")


def scrape_scheme_pages(list_url: str, max_pages: int = 15) -> list[dict]:
    soup = fetch_soup(list_url)
    pages = []

    detail_links: dict[str, str] = {}
    for a_tag in soup.find_all("a", href=True):
        full_url = urljoin(list_url, a_tag["href"].strip())
        parsed = urlparse(full_url)
        if "tn.gov.in" in parsed.netloc and "scheme_details" in parsed.path:
            title = a_tag.get_text(" ", strip=True) or full_url
            detail_links[full_url] = title

    for idx, (url, title) in enumerate(list(detail_links.items())[:max_pages], start=1):
        try:
            detail_soup = fetch_soup(url)
            for tag in detail_soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            text = detail_soup.get_text("\n", strip=True)
            if text:
                pages.append({"title": title, "url": url, "text": text[:4000]})
            print(f"[{idx}/{min(len(detail_links), max_pages)}] Scraped: {title[:55]}")
            time.sleep(0.3)
        except Exception as exc:
            print(f"[WARN] Skipped {url}: {exc}")

    return pages


def ingest_schemes_to_aura(force_reingest: bool = False) -> None:
    existing = graph.query("MATCH (s:Scheme) RETURN count(s) AS count")
    if existing and existing[0]["count"] > 0 and not force_reingest:
        print(f"AuraDB already contains {existing[0]['count']} Scheme nodes. Skipping ingestion.\n")
        graph.refresh_schema()
        return

    extract_prompt = ChatPromptTemplate.from_template(
        """Extract structured facts from this Tamil Nadu government scheme page.
Return ONLY valid JSON with keys:
- "scheme_name": string
- "department": string
- "beneficiaries": list of strings
- "benefits": list of strings
- "eligibility": list of strings

Title: {title}
Text:
{text}

JSON:"""
    )
    extract_chain = extract_prompt | llm | StrOutputParser()

    pages = scrape_scheme_pages(BASE_URL)
    for page in pages:
        raw = extract_chain.invoke(page).strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
        try:
            import json
            data = json.loads(raw)
        except Exception:
            continue

        scheme_name = data.get("scheme_name") or page["title"]
        department = data.get("department") or "Tamil Nadu Government"

        graph.query(
            """
            MERGE (s:Scheme {name: $scheme_name})
            SET s.url = $url
            MERGE (d:Department {name: $department})
            MERGE (s)-[:MANAGED_BY]->(d)
            """,
            {"scheme_name": scheme_name, "url": page["url"], "department": department},
        )

        for group in data.get("beneficiaries", []):
            if group:
                graph.query(
                    """
                    MATCH (s:Scheme {name: $scheme_name})
                    MERGE (b:Beneficiary {name: $group})
                    MERGE (s)-[:TARGETS]->(b)
                    """,
                    {"scheme_name": scheme_name, "group": str(group)},
                )

        for benefit in data.get("benefits", []):
            if benefit:
                graph.query(
                    """
                    MATCH (s:Scheme {name: $scheme_name})
                    MERGE (ben:Benefit {description: $benefit})
                    MERGE (s)-[:PROVIDES]->(ben)
                    """,
                    {"scheme_name": scheme_name, "benefit": str(benefit)},
                )

        for cond in data.get("eligibility", []):
            if cond:
                graph.query(
                    """
                    MATCH (s:Scheme {name: $scheme_name})
                    MERGE (e:Eligibility {criteria: $cond})
                    MERGE (s)-[:REQUIRES]->(e)
                    """,
                    {"scheme_name": scheme_name, "cond": str(cond)},
                )

    graph.refresh_schema()
    print("AuraDB ingestion complete. Schema:\n", graph.schema, "\n")


# 3. Initialize GraphCypherQAChain & NeMo Guardrails
ingest_schemes_to_aura(force_reingest=False)

cypher_chain = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    verbose=True,
    return_intermediate_steps=True,
    allow_dangerous_requests=True,  # Required by langchain-neo4j for generated Cypher
)

rails_config = RailsConfig.from_path(CONFIG_PATH)
rails = Guardrails(rails_config)


def _normalize(text: str) -> str:
    return text.replace("\u2019", "'").strip().lower()


def _extract_content(result) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return result.get("content", "")
    return getattr(result, "content", "") or ""


def ask_aura_rag(question: str) -> tuple[str, list[str], bool]:
    """Returns (answer, retrieval_context, was_blocked)."""
    input_check = rails.generate(
        messages=[{"role": "user", "content": question}],
        options={"rails": ["input"]},
    )
    if _normalize(_extract_content(input_check)) == _normalize(REFUSAL_MESSAGE):
        return REFUSAL_MESSAGE, [], True

    response = cypher_chain.invoke({"query": question})
    answer = response.get("result", "")

    # Extract Cypher query results as retrieval_context for DeepEval
    steps = response.get("intermediate_steps", [])
    db_context = [str(step) for step in steps] or ["No Cypher context returned."]

    output_check = rails.generate(
        messages=[
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        options={"rails": ["output"]},
    )
    if _normalize(_extract_content(output_check)) == _normalize(REFUSAL_MESSAGE):
        return REFUSAL_MESSAGE, db_context, True

    return answer, db_context, False


# 4. Evaluate with DeepEval & Run Interactive Loop
if __name__ == "__main__":
    eval_questions = [
        "Which schemes are stored in the database and what departments manage them?",
        "What benefits or eligibility criteria are listed for the schemes?",
    ]

    test_cases = []
    for q in eval_questions:
        ans, ctx, blocked = ask_aura_rag(q)
        print(f"\nQ: {q}\nBlocked: {blocked}\nA: {ans}\n" + "-" * 50)
        test_cases.append(
            LLMTestCase(
                input=q,
                actual_output=ans,
                retrieval_context=ctx,
            )
        )

    evaluate(
        test_cases=test_cases,
        metrics=[FaithfulnessMetric(threshold=0.7), AnswerRelevancyMetric(threshold=0.7)],
        cache_config=CacheConfig(write_cache=False),
    )

    print("\n=== Neo4j AuraDB GraphRAG Chatbot Ready (type 'exit' to quit) ===")
    while True:
        user_q = input("You: ").strip()
        if not user_q or user_q.lower() in {"exit", "quit"}:
            break
        ans, _, blocked = ask_aura_rag(user_q)
        print(f"\nBot [blocked={blocked}]:\n{ans}\n")