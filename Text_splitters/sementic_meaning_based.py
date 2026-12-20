from dotenv import load_dotenv
from langchain_experimental.text_splitter import SemanticChunker
from langchain_google_genai import GoogleGenerativeAIEmbeddings
# from langchain_openai import OpenAIEmbeddings

load_dotenv()

sample_text = """
Farmers were working hard in the fields, preparing the soil and planting seeds for the next season.
The sun was bright, and the air smelled of earth and fresh grass.
The Indian Premier League (IPL) is the biggest cricket league in the world.
People all over the world watch the matches and cheer for their favourite teams.

Terrorism is a big danger to peace and security.
It causes harm to innocent people and creates fear in society.
Efforts are being made to stop terrorism and keep everyone safe.
"""

embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
# embeddings = OpenAIEmbeddings()

text_splitter = SemanticChunker(
    embeddings,
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1,
)

docs = text_splitter.create_documents([sample_text])

print(f"Total chunks: {len(docs)}")
for i, doc in enumerate(docs, start=1):
    print(f"\n--- Chunk {i} ---")
    print(doc.page_content)
