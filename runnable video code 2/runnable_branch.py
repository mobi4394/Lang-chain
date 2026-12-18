from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence,RunnableLambda,RunnablePassthrough,RunnableParallel,RunnableBranch
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

prompt1 = PromptTemplate(
    
)