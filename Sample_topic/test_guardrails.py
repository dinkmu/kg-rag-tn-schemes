import json
import os
import re
import time
from urllib.parse import parse_qs, urljoin, urlparse

import requests
import urllib3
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
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

load_dotenv()
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE_URL = "https://www.tn.gov.in/scheme_list.php?dep_id=Mg=="
CONFIG_PATH = "./config/test_config.yml"
REFUSAL_MESSAGE = "I'm sorry, I can't respond to that."

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# --- 1. HTTP Session with Retries (Handles tn.gov.in Timeouts & SSL) ---
def create_http_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(
        total=3,
        backoff_factor=0.8,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    return session


http = create_http_session()


def fetch_soup(url: str) -> BeautifulSoup:
    try:
        resp = http.get(url, timeout=25)
    except requests.exceptions.SSLError:
        resp = http.get(url, timeout=25, verify=False)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "html.parser")


# --- 2. Neo4j AuraDB Connection ---
def connect_graph() -> Neo4jGraph:
    return Neo4jGraph(
        url=os.environ["NEO4J_URI"],
        username=os.environ["NEO4J_USERNAME"],
        password=os.environ["NEO4J_PASSWORD"],
        database=os.environ.get("NEO4J_DATABASE", "neo4j"),
    )


graph = connect_graph()


# --- 3. Portal-Specific Scraper for tn.gov.in ---
def parse_detail_table(soup: BeautifulSoup) -> dict[str, str]:
    """Extracts key-value rows from the scheme_details.php HTML table."""
    fields: dict[str, str] = {}
    for row in soup.find_all("tr"):
        cells = row.find_all(["th", "td"])
        if len(cells) >= 2:
            key = re.sub(r"\s+", " ", cells[0].get_text(" ", strip=True)).strip(" :")
            val = re.sub(r"\s+", " ", cells[1].get_text(" ", strip=True)).strip()
            if key and val and len(key) < 80:
                fields[key] = val
    return fields


def scrape_tn_portal(start_url: str) -> list[dict]:
    """Crawls scheme_list.php?dep_id=Mg== (including any pagination) and every scheme_details.php page."""
    visited_list_pages = set()
    to_visit_list_pages = [start_url]
    schemes_by_id: dict[str, dict] = {}

    while to_visit_list_pages:
        list_url = to_visit_list_pages.pop(0)
        if list_url in visited_list_pages:
            continue
        visited_list_pages.add(list_url)

        soup = fetch_soup(list_url)
        current_department = "Agriculture - Farmers Welfare Department"

        for tag in soup.find_all(["h1", "h2", "h3", "h4", "th", "strong", "a"]):
            if tag.name != "a":
                heading_txt = tag.get_text(" ", strip=True)
                if "Department" in heading_txt and len(heading_txt) < 100:
                    current_department = heading_txt
                continue

            href = tag.get("href", "").strip()
            if not href:
                continue
            full_url = urljoin(list_url, href)
            parsed = urlparse(full_url)

            # Follow pagination links for the same dep_id if present
            if "scheme_list.php" in parsed.path and "dep_id=Mg==" in parsed.query:
                if full_url not in visited_list_pages:
                    to_visit_list_pages.append(full_url)

            # Capture every scheme_details.php link keyed by unique `id`
            if "tn.gov.in" in parsed.netloc and "scheme_details" in parsed.path:
                qs = parse_qs(parsed.query)
                scheme_id = qs.get("id", [full_url])[0]
                title = re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()
                if title and scheme_id not in schemes_by_id:
                    schemes_by_id[scheme_id] = {
                        "scheme_id": scheme_id,
                        "title": title,
                        "url": full_url,
                        "department": current_department,
                    }

    print(f"Discovered {len(schemes_by_id)} unique schemes across {len(visited_list_pages)} listing page(s). Crawling details...")

    results = []
    for idx, (scheme_id, item) in enumerate(schemes_by_id.items(), start=1):
        table_fields: dict[str, str] = {}
        clean_text = ""
        try:
            detail_soup = fetch_soup(item["url"])
            for noise in detail_soup(["script", "style", "nav", "footer", "header"]):
                noise.decompose()

            table_fields = parse_detail_table(detail_soup)
            clean_text = detail_soup.get_text("\n", strip=True)[:4500]
            print(f"[{idx}/{len(schemes_by_id)}] Scraped ({scheme_id}): {item['title'][:55]}")
            time.sleep(0.2)
        except Exception as exc:
            print(f"[{idx}/{len(schemes_by_id)}] [WARN] Failed detail page for {item['title'][:45]}: {exc}")

        item["table_fields"] = table_fields
        item["text"] = clean_text
        results.append(item)

    return results


# --- 4. Ingest Complete Schema into Neo4j AuraDB ---
def ingest_schemes_to_aura(force_reingest: bool = False) -> None:
    if force_reingest:
        print("Clearing existing nodes and relationships in AuraDB...")
        graph.query("MATCH (n) DETACH DELETE n")

    existing = graph.query("MATCH (s:Scheme) RETURN count(s) AS count")
    if existing and existing[0]["count"] > 0 and not force_reingest:
        print(f"AuraDB already contains {existing[0]['count']} Scheme nodes. Skipping ingestion.\n")
        graph.refresh_schema()
        return

    extract_prompt = ChatPromptTemplate.from_template(
        """Extract structured facts from this Tamil Nadu government scheme page.
Return ONLY valid JSON with keys:
- "department": string
- "sponsored_by": string (e.g., "State Government", "Central Government", "Centrally Sponsored", or "Unknown")
- "beneficiaries": list of strings (include SC/ST, women, small/marginal farmer quotas if mentioned)
- "benefits": list of strings (include exact subsidy percentages and rupee amounts)
- "eligibility": list of strings
- "how_to_apply": string (office/officer to contact or application portal)

Scheme Title: {title}
Parsed Table Fields: {table_fields}
Page Text:
{text}

JSON:"""
    )
    extract_chain = extract_prompt | llm | StrOutputParser()

    schemes = scrape_tn_portal(BASE_URL)
    for idx, item in enumerate(schemes, start=1):
        summary_text = (
            "\n".join(f"{k}: {v}" for k, v in item["table_fields"].items())
            or item["text"][:2000]
        )

        # Always create the Scheme node keyed by unique scheme_id
        graph.query(
            """
            MERGE (s:Scheme {scheme_id: $scheme_id})
            SET s.name = $name,
                s.url = $url,
                s.details = $details
            """,
            {
                "scheme_id": item["scheme_id"],
                "name": item["title"],
                "url": item["url"],
                "details": summary_text,
            },
        )

        data = {}
        if item["text"] or item["table_fields"]:
            raw = extract_chain.invoke(
                {
                    "title": item["title"],
                    "table_fields": json.dumps(item["table_fields"], ensure_ascii=False),
                    "text": item["text"],
                }
            ).strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
            try:
                data = json.loads(raw)
            except Exception:
                data = {}

        dept = data.get("department") or item["department"]
        sponsored = data.get("sponsored_by") or "Unknown"
        apply_at = data.get("how_to_apply") or ""

        graph.query(
            """
            MATCH (s:Scheme {scheme_id: $scheme_id})
            SET s.sponsored_by = $sponsored,
                s.how_to_apply = $apply_at
            MERGE (d:Department {name: $dept})
            MERGE (s)-[:MANAGED_BY]->(d)
            """,
            {
                "scheme_id": item["scheme_id"],
                "sponsored": sponsored,
                "apply_at": apply_at,
                "dept": dept,
            },
        )

        for group in data.get("beneficiaries", []):
            if group:
                graph.query(
                    """
                    MATCH (s:Scheme {scheme_id: $scheme_id})
                    MERGE (b:Beneficiary {name: $group})
                    MERGE (s)-[:TARGETS]->(b)
                    """,
                    {"scheme_id": item["scheme_id"], "group": str(group)},
                )

        for benefit in data.get("benefits", []):
            if benefit:
                graph.query(
                    """
                    MATCH (s:Scheme {scheme_id: $scheme_id})
                    MERGE (ben:Benefit {description: $benefit})
                    MERGE (s)-[:PROVIDES]->(ben)
                    """,
                    {"scheme_id": item["scheme_id"], "benefit": str(benefit)},
                )

        for cond in data.get("eligibility", []):
            if cond:
                graph.query(
                    """
                    MATCH (s:Scheme {scheme_id: $scheme_id})
                    MERGE (e:Eligibility {criteria: $cond})
                    MERGE (s)-[:REQUIRES]->(e)
                    """,
                    {"scheme_id": item["scheme_id"], "cond": str(cond)},
                )

        if idx % 10 == 0:
            print(f"Ingested {idx}/{len(schemes)} schemes into AuraDB...")

    total = graph.query("MATCH (s:Scheme) RETURN count(s) AS count")[0]["count"]
    graph.refresh_schema()
    print(f"\nAuraDB ingestion complete! Total Scheme nodes stored: {total}\n")


# Set force_reingest=True on first run to populate all schemes; switch to False afterward
ingest_schemes_to_aura(force_reingest=True)

# --- 5. Cypher QA Chain + NeMo Guardrails ---
cypher_prompt = ChatPromptTemplate.from_template(
    """Generate a Cypher query for Neo4j using ONLY the schema below.
Rules:
- NEVER use `LIMIT` unless the user asks for a top-N count.
- NEVER use `=` or `IN` on string properties (`name`, `description`, `criteria`, `details`).
- ALWAYS use case-insensitive `toLower(prop) CONTAINS 'keyword'` and check both graph relationships AND `s.details` when searching for beneficiary groups, subsidies, or topics.
- Always return `s.name`, `s.url`, and relevant fields/relationships.

Schema:
{schema}

Examples:
Question: List all schemes stored in the database.
Cypher Query:
MATCH (s:Scheme)
OPTIONAL MATCH (s)-[:MANAGED_BY]->(d:Department)
RETURN s.name AS scheme, s.url AS url, d.name AS department

Question: Which schemes target small and marginal farmers or SC/ST farmers?
Cypher Query:
MATCH (s:Scheme)
OPTIONAL MATCH (s)-[:TARGETS]->(b:Beneficiary)
WHERE toLower(coalesce(b.name, '')) CONTAINS 'marginal'
   OR toLower(coalesce(b.name, '')) CONTAINS 'small'
   OR toLower(coalesce(b.name, '')) CONTAINS 'sc'
   OR toLower(coalesce(b.name, '')) CONTAINS 'st'
   OR toLower(coalesce(s.details, '')) CONTAINS 'marginal'
   OR toLower(coalesce(s.details, '')) CONTAINS 'sc/st'
RETURN DISTINCT s.name AS scheme, s.url AS url, collect(DISTINCT b.name) AS beneficiaries

Question: Tell me about Distribution of Nuclear Poly Hedrosis Virus.
Cypher Query:
MATCH (s:Scheme)
WHERE toLower(s.name) CONTAINS 'nuclear poly hedrosis'
OPTIONAL MATCH (s)-[:MANAGED_BY]->(d:Department)
OPTIONAL MATCH (s)-[:TARGETS]->(b:Beneficiary)
OPTIONAL MATCH (s)-[:PROVIDES]->(ben:Benefit)
OPTIONAL MATCH (s)-[:REQUIRES]->(e:Eligibility)
RETURN s.name AS scheme, s.url AS url, s.sponsored_by AS sponsored_by, s.how_to_apply AS how_to_apply, s.details AS details, collect(DISTINCT d.name) AS departments, collect(DISTINCT b.name) AS beneficiaries, collect(DISTINCT ben.description) AS benefits, collect(DISTINCT e.criteria) AS eligibility

Question: {question}
Cypher Query:"""
)

cypher_chain = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    cypher_prompt=cypher_prompt,
    top_k=100,
    verbose=True,
    return_intermediate_steps=True,
    allow_dangerous_requests=True,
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


def _is_blocked(result_text: str) -> bool:
    norm = _normalize(result_text)
    refusal_markers = (
        "i'm sorry, i can't respond to that",
        "i cannot respond to that",
        "i can't assist with that",
        "cannot disclose any internal instructions",
    )
    return any(marker in norm for marker in refusal_markers)


def _query_cypher_with_retry(question: str, retries: int = 2) -> dict:
    global graph, cypher_chain
    for attempt in range(retries + 1):
        try:
            return cypher_chain.invoke({"query": question})
        except Exception as exc:
            if attempt == retries:
                return {"result": f"Database query failed: {exc}", "intermediate_steps": []}
            time.sleep(1.0)
            graph = connect_graph()
            cypher_chain = GraphCypherQAChain.from_llm(
                llm=llm,
                graph=graph,
                cypher_prompt=cypher_prompt,
                top_k=100,
                verbose=True,
                return_intermediate_steps=True,
                allow_dangerous_requests=True,
            )


def ask_aura_rag(question: str) -> tuple[str, list[str], bool]:
    """Returns (answer, retrieval_context, was_blocked)."""
    input_check = rails.generate(
        messages=[{"role": "user", "content": question}],
        options={"rails": ["input"]},
    )
    if _is_blocked(_extract_content(input_check)):
        return REFUSAL_MESSAGE, [], True

    response = _query_cypher_with_retry(question)
    answer = response.get("result", "")

    steps = response.get("intermediate_steps", [])
    db_context = [str(step) for step in steps] or ["No Cypher context returned."]

    output_check = rails.generate(
        messages=[
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        options={"rails": ["output"]},
    )
    if _is_blocked(_extract_content(output_check)):
        return REFUSAL_MESSAGE, db_context, True

    return answer, db_context, False


# --- 6. DeepEval + Interactive CLI ---
if __name__ == "__main__":
    eval_questions = [
        "How many schemes are stored in the database?",
        "What benefits and SC/ST or women allocations are available under Distribution of Nuclear Poly Hedrosis Virus?",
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