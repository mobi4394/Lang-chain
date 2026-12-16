from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

llm = GoogleGenerativeAI(model="gemini-2.0-flash",max_completion_tokens=10)
result = llm.invoke("Write a 5 line poem on cricket")
print(result)

