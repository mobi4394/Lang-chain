from langchain.text_splitter import RecursiveCharacterTextSplitter,language

text = """AI is transforming the world.
It has applications in healthcare, finance, and education.
With the rise of large language models, AI is becoming more powerful and accessible.
"""


spliter = RecursiveCharacterTextSplitter(
    chunk_size=50,
    chunk_overlap=10,
)

chunks = spliter.split_text(text)
print(chunks)
