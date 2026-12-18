import os
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence,RunnableLambda,RunnablePassthrough,RunnableParallel
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

def word_count(text):
    return len(text.split())

api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
if not api_key or api_key == "your_gemini_api_key_here":
    raise ValueError(
        "Missing Gemini API key. Add GOOGLE_API_KEY=<your-key> to .env "
        "(get one from https://aistudio.google.com/apikey)."
    )

prompt = PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=["topic"],
)

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", api_key=api_key)

parser = StrOutputParser()

joke_gen_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'word_count': RunnableLambda(word_count)
})

final_chain = RunnableSequence(joke_gen_chain)

result = final_chain.invoke({'topic':'AI'})

final_result = """{} \n word count""".format(result['joke'],result['word_count'])

print(final_result)

