from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Sample raw text featuring Tamil Nadu political parties and leaders
raw_text = """
M. K. Stalin is the President of the Dravida Munnetra Kazhagam (DMK), a major political party headquartered in Chennai, Tamil Nadu. 
The DMK was founded by C. N. Annadurai in 1949. 
Edappadi K. Palaniswami serves as the General Secretary of the All India Anna Dravida Munnetra Kazhagam (AIADMK), which was founded by M. G. Ramachandran in 1972.
C. Joseph Vijay founded the Tamilaga Vettri Kazhagam (TVK) in 2024 and became the Chief Minister of Tamil Nadu in May 2026.
Thol. Thirumavalavan leads the Viduthalai Chiruthaigal Katchi (VCK), while Anbumani Ramadoss leads the Pattali Makkal Katchi (PMK).
"""

# 2. Wrap the text in a LangChain Document object
documents = [
    Document(
        page_content=raw_text, 
        metadata={"source": "tn_politics.txt"}
    )
]

# 3. Split the document into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=250,
    chunk_overlap=30
)

chunks = text_splitter.split_documents(documents)

# 4. Inspect the output
print(f"Total chunks created: {len(chunks)}\n")
for i, chunk in enumerate(chunks):
    print(f"--- Chunk {i+1} ---")
    print(chunk.page_content.strip())
    print()