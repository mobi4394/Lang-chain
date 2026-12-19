from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("MAD_Solved_Papee.pdf")
docs = loader.load()

print(docs)
print(len(docs))
print(docs[0].page_content)
print(docs[1].metadata)