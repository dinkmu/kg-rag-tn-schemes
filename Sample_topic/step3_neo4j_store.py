from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_neo4j import Neo4jGraph
from langchain_neo4j.graph_transformers.llm import LLMGraphTransformer

# 1. Load OPENAI_API_KEY, NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD
load_dotenv()

# --- Step 1: Load & Chunk ---
raw_text = """
M. K. Stalin is the President of the Dravida Munnetra Kazhagam (DMK), a major political party headquartered in Chennai, Tamil Nadu. 
The DMK was founded by C. N. Annadurai in 1949. 
Edappadi K. Palaniswami serves as the General Secretary of the All India Anna Dravida Munnetra Kazhagam (AIADMK), which was founded by M. G. Ramachandran in 1972.
C. Joseph Vijay founded the Tamilaga Vettri Kazhagam (TVK) in 2024 and became the Chief Minister of Tamil Nadu in May 2026.
Thol. Thirumavalavan leads the Viduthalai Chiruthaigal Katchi (VCK), while Anbumani Ramadoss leads the Pattali Makkal Katchi (PMK).
"""

documents = [Document(page_content=raw_text, metadata={"source": "tn_politics.txt"})]
text_splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=30)
chunks = text_splitter.split_documents(documents)

# --- Step 2: Extract Graph Documents ---
llm = ChatOpenAI(temperature=0, model_name="gpt-4o-mini")

llm_transformer = LLMGraphTransformer(
    llm=llm,
    allowed_nodes=["Person", "PoliticalParty", "Location", "Role"],
    allowed_relationships=[
        "FOUNDED", 
        "LEADS", 
        "PRESIDENT_OF", 
        "GENERAL_SECRETARY_OF", 
        "HEADQUARTERED_IN", 
        "CHIEF_MINISTER_OF"
    ],
    additional_instructions="Ensure a Person is always the source of FOUNDED, never the target."
)

graph_documents = llm_transformer.convert_to_graph_documents(chunks)

# --- Step 3: Store in Neo4j AuraDB ---
# Automatically reads NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD from .env
graph = Neo4jGraph()

# Clear existing data if you re-run this script multiple times
graph.query("MATCH (n) DETACH DELETE n")

# Push extracted nodes and relationships into AuraDB
graph.add_graph_documents(
    graph_documents,
    baseEntityLabel=True,
    include_source=True
)

# Refresh and print the database schema to verify
graph.refresh_schema()
print("Successfully stored graph in Neo4j AuraDB!\n")
print("=== Neo4j Graph Schema ===")
print(graph.schema)