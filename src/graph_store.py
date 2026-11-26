import json
import os
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from langchain_openai import ChatOpenAI

from src.scraper import scrape_tn_schemes


def create_llm(model_name: str = "gpt-4o-mini") -> ChatOpenAI:
    return ChatOpenAI(model=model_name, temperature=0)


def connect_aura_graph() -> Neo4jGraph:
    return Neo4jGraph(
        url=os.environ["NEO4J_URI"],
        username=os.environ["NEO4J_USERNAME"],
        password=os.environ["NEO4J_PASSWORD"],
        database=os.environ.get("NEO4J_DATABASE", "neo4j"),
    )


def ingest_schemes(
    graph: Neo4jGraph,
    llm: ChatOpenAI,
    source_url: str,
    force_reingest: bool = False,
) -> None:
    if force_reingest:
        print("Clearing existing nodes and relationships in Neo4j AuraDB...")
        graph.query("MATCH (n) DETACH DELETE n")

    existing = graph.query("MATCH (s:Scheme) RETURN count(s) AS count")
    if existing and existing[0]["count"] > 0 and not force_reingest:
        print(f"AuraDB already contains {existing[0]['count']} Scheme nodes. Skipping ingestion.")
        graph.refresh_schema()
        return

    extract_prompt = ChatPromptTemplate.from_template(
        """Extract structured facts from this Tamil Nadu government scheme page.
Check ALL rows and text—including funding pattern, subsidy, and remarks—for mentions of SC, ST, Scheduled Caste, Scheduled Tribe, Small Farmers, Marginal Farmers, or Women.
Return ONLY valid JSON with keys:
- "department": string
- "sponsored_by": string
- "beneficiaries": list of strings
- "benefits": list of strings
- "eligibility": list of strings
- "how_to_apply": string

Scheme Title: {title}
Parsed Table Fields: {table_fields}
Page Text:
{text}

JSON:"""
    )
    extract_chain = extract_prompt | llm | StrOutputParser()

    schemes = scrape_tn_schemes(source_url)
    for idx, item in enumerate(schemes, start=1):
        table_summary = "\n".join(f"{k}: {v}" for k, v in item["table_fields"].items())
        full_details = f"{table_summary}\n\n{item['text']}".strip() or item["title"]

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
                "details": full_details,
            },
        )

        data: dict = {}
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
    print(f"AuraDB ingestion complete. Total Scheme nodes: {total}")

def build_cypher_qa_chain(
    graph: Neo4jGraph,
    llm: ChatOpenAI,
    top_k: int = 50,
) -> GraphCypherQAChain:
    cypher_prompt = ChatPromptTemplate.from_template(
        """Generate a Cypher query for Neo4j using ONLY the schema below.
Rules:
- NEVER use `=` or `IN` on string properties (`name`, `description`, `criteria`, `details`).
- NEVER use `LIMIT` unless the user asks for a specific count.
- ALWAYS use case-insensitive `toLower(coalesce(prop, '')) CONTAINS 'phrase'`.
- NEVER match loose 2-letter substrings like `'sc'` or `'st'` alone. Instead, match explicit phrases: `'sc/st'`, `'sc / st'`, `'scheduled caste'`, `'scheduled tribe'`, `'small/marginal'`, `'small and marginal'`, `'marginal farmer'`, `'small farmer'`, `'24%'`.
- Ensure the `WHERE` clause strictly filters to ONLY schemes matching the user's topic or keywords. Do NOT return unmatched schemes.
- For broad listing queries (e.g., "List all schemes"), return only `s.name`, `s.url`, and `d.name` (do NOT return `s.details`).
- For filtered or scheme-specific queries, return ONLY the matching `Scheme` nodes and their relevant fields (`s.name`, `s.url`, `s.sponsored_by`, `s.how_to_apply`, `s.details`, `beneficiaries`, `benefits`, `eligibility`).

Schema:
{schema}

Examples:
Question: List all schemes stored in the database.
Cypher Query:
MATCH (s:Scheme)
OPTIONAL MATCH (s)-[:MANAGED_BY]->(d:Department)
RETURN DISTINCT s.name AS scheme, s.url AS url, d.name AS department

Question: Which schemes target small and marginal farmers or SC/ST farmers?
Cypher Query:
MATCH (s:Scheme)
OPTIONAL MATCH (s)-[:TARGETS]->(b:Beneficiary)
OPTIONAL MATCH (s)-[:REQUIRES]->(e:Eligibility)
WITH s, collect(DISTINCT b.name) AS beneficiaries, collect(DISTINCT e.criteria) AS eligibility, toLower(coalesce(s.details, '')) AS details_lc
WHERE any(x IN beneficiaries WHERE toLower(x) CONTAINS 'marginal' OR toLower(x) CONTAINS 'small' OR toLower(x) CONTAINS 'sc/st' OR toLower(x) CONTAINS 'scheduled')
   OR any(x IN eligibility WHERE toLower(x) CONTAINS 'marginal' OR toLower(x) CONTAINS 'small' OR toLower(x) CONTAINS 'sc/st' OR toLower(x) CONTAINS 'scheduled')
   OR details_lc CONTAINS 'small/marginal'
   OR details_lc CONTAINS 'small and marginal'
   OR details_lc CONTAINS 'marginal farmer'
   OR details_lc CONTAINS 'small farmer'
   OR details_lc CONTAINS 'sc/st'
   OR details_lc CONTAINS 'sc / st'
   OR details_lc CONTAINS 'scheduled caste'
   OR details_lc CONTAINS 'scheduled tribe'
RETURN DISTINCT s.name AS scheme, s.url AS url, beneficiaries, eligibility, s.details AS details

Question: Which schemes provide subsidies for irrigation pipes, gypsum, or plant protection equipment?
Cypher Query:
MATCH (s:Scheme)
OPTIONAL MATCH (s)-[:PROVIDES]->(ben:Benefit)
WITH s, collect(DISTINCT ben.description) AS benefits, toLower(coalesce(s.name, '')) AS name_lc, toLower(coalesce(s.details, '')) AS details_lc
WHERE name_lc CONTAINS 'pipe'
   OR name_lc CONTAINS 'irrigation'
   OR name_lc CONTAINS 'gypsum'
   OR name_lc CONTAINS 'plant protection'
   OR details_lc CONTAINS 'water carrying pipes'
   OR details_lc CONTAINS 'gypsum'
   OR details_lc CONTAINS 'plant protection equipment'
   OR any(x IN benefits WHERE toLower(x) CONTAINS 'gypsum' OR toLower(x) CONTAINS 'plant protection' OR toLower(x) CONTAINS 'pipe')
RETURN DISTINCT s.name AS scheme, s.url AS url, benefits, s.details AS details

Question: {question}
Cypher Query:"""
    )

    qa_prompt = ChatPromptTemplate.from_template(
        """You are a helpful assistant answering questions about Tamil Nadu government schemes from Neo4j graph context.
Use ONLY the provided context. Ignore website navigation/accessibility boilerplate (such as "Skip To Main Content", "Text To Speech", or "Screen Reader Access").
Include scheme names, URLs, subsidy/funding details, and exact SC/ST or small/marginal farmer allocations whenever present in the context.
If the context is empty or does not contain matching schemes, state clearly: "I don't know based on the stored scheme data."

Context:
{context}

Question: {question}
Helpful Answer:"""
    )

    return GraphCypherQAChain.from_llm(
        llm=llm,
        graph=graph,
        cypher_prompt=cypher_prompt,
        qa_prompt=qa_prompt,
        top_k=top_k,
        verbose=True,
        return_intermediate_steps=True,
        allow_dangerous_requests=True,
    )