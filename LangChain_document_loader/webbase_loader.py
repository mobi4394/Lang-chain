import os
from langchain_community.document_loaders import WebBaseLoader
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import  load_dotenv

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
if not api_key or api_key == "your_gemini_api_key_here":
    raise ValueError(
        "Missing Gemini API key. Add GOOGLE_API_KEY=<your-key> to .env "
        "(get one from https://aistudio.google.com/apikey)."
    )


model = GoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=api_key)

prompt = PromptTemplate(
    template='Answer the following question:\n{question}\nfrom the following text:\n{text}',
    input_variables=['question', 'text']
)

parser = StrOutputParser()

url = 'https://en.wikipedia.org/wiki/Main_Page'

loader = WebBaseLoader(url)

docs = loader.load()

chain = prompt | model | parser 

print(chain.invoke({'question': 'describe the bird in this page', 'text': docs[0].page_content}))

