from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

chat = ChatAnthropic(model="claude-sonnet-4.5",max_output_tokens=20)

result = chat.invoke([("human", "Hello, how are you?")])
print(result)
