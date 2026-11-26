from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_experimental.graph_transformers import LLMGraphTransformer

# Load environment variables from the .env file
load_dotenv()

# --- From Step 1 ---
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

# --- Step 2: Entity & Relationship Extraction ---

# 1. Initialize the LLM (automatically reads OPENAI_API_KEY from the environment)
llm = ChatOpenAI(temperature=0, model_name="gpt-4o-mini")

# 2. Configure the Graph Transformer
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
    ]
)

# 3. Convert the text chunks into Graph Documents
graph_documents = llm_transformer.convert_to_graph_documents(chunks)

# 4. Inspect the extracted Nodes and Relationships
for i, graph_doc in enumerate(graph_documents):
    print(f"=== Graph Document {i+1} ===")
    print("Nodes:")
    for node in graph_doc.nodes:
        print(f"  - {node.id} ({node.type})")
    
    print("Relationships:")
    for rel in graph_doc.relationships:
        print(f"  - ({rel.source.id}) -[{rel.type}]-> ({rel.target.id})")
    print()