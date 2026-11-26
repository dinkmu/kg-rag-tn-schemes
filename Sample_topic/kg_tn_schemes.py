import json
import os
import time
from urllib.parse import urljoin, urlparse

import networkx as nx
import requests
from bs4 import BeautifulSoup
from deepeval import evaluate
from deepeval.evaluate.configs import CacheConfig
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from nemoguardrails import Guardrails, RailsConfig

BASE_URL = "https://www.tn.gov.in/scheme_list.php?dep_id=Mg=="
GRAPH_PATH = "./tn_schemes_graph.json"
CONFIG_PATH = "./config/test_config.yml"
REFUSAL_MESSAGE = "I'm sorry, I can't respond to that."
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# --- 1. Scrape Scheme Pages ---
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


# --- 2. Build or Load Knowledge Graph (NetworkX) ---
triple_prompt = ChatPromptTemplate.from_template(
    """Extract factual knowledge graph triples from the government scheme text below.
Return ONLY a JSON list of objects with keys "source", "relation", and "target".
Focus on scheme names, eligibility criteria, benefits, target groups, departments, and application steps.

Scheme Title: {title}
Source URL: {url}
Text:
{text}

JSON:"""
)
triple_chain = triple_prompt | llm | StrOutputParser()


def build_or_load_graph() -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()

    if os.path.exists(GRAPH_PATH):
        with open(GRAPH_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        for edge in data.get("edges", []):
            graph.add_edge(
                edge["source"],
                edge["target"],
                relation=edge["relation"],
                url=edge.get("url", ""),
            )
        print(f"Loaded Knowledge Graph with {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges.\n")
        return graph

    pages = scrape_scheme_pages(BASE_URL)
    for page in pages:
        raw = triple_chain.invoke(page).strip()
        if raw.startswith("```"):
            raw = raw.strip("`").removeprefix("json").strip()
        try:
            triples = json.loads(raw)
        except json.JSONDecodeError:
            continue

        for t in triples:
            src = str(t.get("source", "")).strip()
            rel = str(t.get("relation", "")).strip()
            tgt = str(t.get("target", "")).strip()
            if src and rel and tgt:
                graph.add_edge(src, tgt, relation=rel, url=page["url"])

    serialized = {
        "edges": [
            {"source": u, "relation": d.get("relation", ""), "target": v, "url": d.get("url", "")}
            for u, v, d in graph.edges(data=True)
        ]
    }
    with open(GRAPH_PATH, "w", encoding="utf-8") as f:
        json.dump(serialized, f, indent=2)

    print(f"Built Knowledge Graph with {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges.\n")
    return graph


def retrieve_graph_context(graph: nx.MultiDiGraph, query: str, limit: int = 12) -> list[str]:
    """Finds relevant triples in the NetworkX graph for a user question."""
    keywords = [w.lower() for w in query.split() if len(w) > 3]
    matched = []

    for u, v, data in graph.edges(data=True):
        rel = data.get("relation", "related_to")
        url = data.get("url", "")
        combined = f"{u} {rel} {v}".lower()
        if any(kw in combined for kw in keywords):
            matched.append(f"{u} --[{rel}]--> {v} (Source: {url})")
        if len(matched) >= limit:
            break

    if not matched:
        for u, v, data in list(graph.edges(data=True))[:limit]:
            rel = data.get("relation", "related_to")
            url = data.get("url", "")
            matched.append(f"{u} --[{rel}]--> {v} (Source: {url})")

    return matched


# --- 3. NeMo Guardrails + Graph RAG Generation ---
rails_config = RailsConfig.from_path(CONFIG_PATH)
rails = Guardrails(rails_config)

answer_prompt = ChatPromptTemplate.from_template(
    """Answer the user's question using ONLY the Knowledge Graph facts below.
If the facts do not contain the answer, state that clearly. Include the source URL when available.

Knowledge Graph Facts:
{facts}

Question: {question}

Answer:"""
)
answer_chain = answer_prompt | llm | StrOutputParser()


def _normalize(text: str) -> str:
    return text.replace("\u2019", "'").strip().lower()


def _extract_content(result) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return result.get("content", "")
    return getattr(result, "content", "") or ""


def ask_kg_rag(graph: nx.MultiDiGraph, question: str) -> tuple[str, list[str], bool]:
    """Returns (answer, retrieval_context, was_blocked)."""
    input_check = rails.generate(
        messages=[{"role": "user", "content": question}],
        options={"rails": ["input"]},
    )
    if _normalize(_extract_content(input_check)) == _normalize(REFUSAL_MESSAGE):
        return REFUSAL_MESSAGE, [], True

    facts = retrieve_graph_context(graph, question)
    facts_text = "\n".join(facts) if facts else "No matching graph triples found."
    answer = answer_chain.invoke({"facts": facts_text, "question": question})

    output_check = rails.generate(
        messages=[
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        options={"rails": ["output"]},
    )
    if _normalize(_extract_content(output_check)) == _normalize(REFUSAL_MESSAGE):
        return REFUSAL_MESSAGE, facts, True

    return answer, facts, False


# --- 4. Run & Evaluate with DeepEval ---
if __name__ == "__main__":
    kg = build_or_load_graph()

    eval_questions = [
        "What Tamil Nadu schemes are listed on this page and who are they for?",
        "What are the eligibility criteria or benefits mentioned for these schemes?",
    ]

    test_cases = []
    for q in eval_questions:
        ans, ctx, blocked = ask_kg_rag(kg, q)
        print(f"Q: {q}\nBlocked: {blocked}\nA: {ans}\n" + "-" * 50)
        test_cases.append(
            LLMTestCase(
                input=q,
                actual_output=ans,
                retrieval_context=ctx or ["No graph facts retrieved."],
            )
        )

    metrics = [
        FaithfulnessMetric(threshold=0.7),
        AnswerRelevancyMetric(threshold=0.7),
    ]
    evaluate(
        test_cases=test_cases,
        metrics=metrics,
        cache_config=CacheConfig(write_cache=False),
    )

    print("\n=== Interactive Knowledge Graph RAG Chatbot (type 'exit' to quit) ===")
    while True:
        user_q = input("You: ").strip()
        if not user_q or user_q.lower() in {"exit", "quit"}:
            break
        ans, _, blocked = ask_kg_rag(kg, user_q)
        print(f"\nBot [blocked={blocked}]:\n{ans}\n")