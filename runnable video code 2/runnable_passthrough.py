import os
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence,RunnableParallel,RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

passathrough = RunnablePassthrough()

print(passthrough.invoke({'name':'mobeen'}))

