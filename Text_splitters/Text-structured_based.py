from langchain_community.document_loaders.base_o365 import CHUNK_SIZE
from torch import chunk
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

# loader = PyPDFLoader('MAD_Solved_Paper.pdf')

# docs = loader.load()

# splitter = RecursiveCharacterTextSplitter(
#     separators = ['\n\n', '\n', '. '],
#     chunk_size = 10000,
#     chunk_overlap = 200
# )

# result = splitter.split_documents(docs)
# # print(result)
# print(result[0].page_content)

text = """ Education plays an important role in shaping a person's future. It provides knowledge, develops critical thinking, and helps individuals become responsible members of society. In today's modern world, technology has made learning easier and more accessible than ever before. Students can use the internet, online courses, and artificial intelligence tools to improve their skills and gain knowledge. However, success does not depend only on education; hard work, consistency, discipline, and a willingness to learn are equally important. A person who continues learning and improving can overcome challenges and achieve their goals. """

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 300,
    chunk_overlap = 0,
)

chunks = splitter.split_text(text)

print(chunks)
print(len(chunks))