from ast import Lambda
from regex import template
from langchain_core.output_parsers import PydanticOutputParser
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel , RunnableBranch,RunnableLambda
from pydantic import BaseModel , Field
from typing import Literal


load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

parser = StrOutputParser()

class FeedBack(BaseModel):
    sentiment: Literal['positive' , 'negative'] = Field(
        ... , description="Give the sentiment of feedback"
    )

parser2 = PydanticOutputParser(pydantic_object=FeedBack)    


prompt1 = PromptTemplate(
    template="classify the sentiment of the following feedback text into positive or negative \n {feedback} \n {format_instruction}",
    input_variables=['feedback'],
    partial_variables={'format_instruction' : parser2.get_format_instructions()}
)

classifier_chain = prompt1 | model | parser2

prompt2 = PromptTemplate(
    template = "write a appropriate response to this positive feedback \n {feedback}",
    input_variables=['feedback']
)

prompt3 = PromptTemplate(
    template = "write a appropriate response to this negative feedback \n {feedback}",
    input_variables=['feedback']
)



branch_chain = RunnableBranch(
    (lambda x: x.sentiment == 'positive' , prompt2 | model | parser),
    (lambda x: x.sentiment == 'negative' , prompt3 | model | parser),
    RunnableLambda(lambda x: "could not find sentiment") 
)

chain = classifier_chain | branch_chain

print(chain.invoke({'feedback' : 'This is a beautiful phone'}))

chain.get_graph().print_ascii()






