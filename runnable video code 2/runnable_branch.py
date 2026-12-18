import os
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence,RunnableLambda,RunnablePassthrough,RunnableParallel,RunnableBranch
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser


load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
if not api_key or api_key == "your_gemini_api_key_here":
    raise ValueError(
        "Missing Gemini API key. Add GOOGLE_API_KEY=<your-key> to .env "
        "(get one from https://aistudio.google.com/apikey)."
    )

prompt1 = PromptTemplate(
    template = "write a detailed report on {topic}",
    input_variables=['topic']
)
prompt2 = PromptTemplate(
    template = "Summarize the following text \n {text}",
    input_variables=['text']
)



model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", api_key=api_key)

parser = StrOutputParser()

report_gen_chain = RunnableSequence =  prompt1 | model |parser

branch_chain = RunnableBranch(
    (lambda x: len(x.split()>500), RunnableSequence(prompt2,model,parser)),
    RunnablePassthrough()
)

final_chain = RunnableSequence(report_gen_chain, branch_chain)

print(final_chain.invoke({'topic':'Russia vs ukraine'}))

