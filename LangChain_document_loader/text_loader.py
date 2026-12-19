import os
from langchain_community.document_loaders import TextLoader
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


model = GoogleGenerativeAI()

prompt = PromptTemplate(
    template = 'write a summary for the following poem - \n {poem}',
    input_variables = ['poem']
)

parser = StrOutputParser()


loader = TextLoader('cricket.txt',encoding='utf-8')

docs = loader.load()

print(type(docs))

print(docs[0])

print(docs[0].pagecontent)
print(docs[0].metadata)

chain = prompt | model | parser

print(chain.invoke({'poem':docs[0].page_content}))



