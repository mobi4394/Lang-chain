from filetype.types import document
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model="text-embedding-3-large",dimensions=32)

document = [
    "Islamabad is the capital of pakistan",
    "Paris is the capital of France",
    "Tokyo is the capital of Japan"

]



result = embedding.embed_documents("What is the capital of Pakistan?")

print(str(result))





