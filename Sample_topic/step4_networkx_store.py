from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_neo4j.graph_transformers.llm import LLMGraphTransformer
from langchain_community.graphs.networkx_graph import NetworkxEntityGraph, KnowledgeTriple

# Load OPENAI_API_KEY from .env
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

# --- Step 4: Store in NetworkX ---
nx_graph = NetworkxEntityGraph()

# Convert each extracted relationship into a KnowledgeTriple and add to NetworkX
for graph_doc in graph_documents:
    for rel in graph_doc.relationships:
        triple = KnowledgeTriple(
            subject=rel.source.id,
            predicate=rel.type,
            object_=rel.target.id
        )
        nx_graph.add_triple(triple)

# Optional: Save the graph locally to disk so you can reload it anytime without re-running the LLM
nx_graph.write_to_gml("tn_politics.gml")

# Inspect the stored triples and entity neighborhood
print(f"Total nodes in NetworkX graph: {nx_graph.get_number_of_nodes()}\n")

print("=== All Stored Triples ===")
for subj, obj, pred in nx_graph.get_triples():
    print(f"  ({subj}) -[{pred}]-> ({obj})")

print("\n=== Knowledge Lookup for 'Dravida Munnetra Kazhagam' ===")
print(nx_graph.get_entity_knowledge("Dravida Munnetra Kazhagam"))