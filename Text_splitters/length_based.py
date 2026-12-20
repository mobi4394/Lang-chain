from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('MAD_Solved_Paper.pdf')

docs = loader.load()

splitter = CharacterTextSplitter(
    chunk_size = 100,
    chunk_overlap = 0,
    seperator=''
)

result = splitter.split_documents(docs)
# print(result)
print(result[0].page_content)


