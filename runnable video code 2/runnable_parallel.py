from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain.schema.runnable import RunnableSequence, RunnableParallel


load_dotenv()

prompt1 = PromptTemplate(
    template = 'generate a twet about {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='generate a linkedin post about {topic}',
    input_variables=['topic']
)

model = ChatOpenAi()

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'tweet': RunnableParallel(prompt1,model,parser),
    'linkedin' : RunnableParallel(prompt2,model,parser)
})

result = parallel_chain.invoke({'topic':'AI'})

print(result['tweet'])
print(result['linkedin'])