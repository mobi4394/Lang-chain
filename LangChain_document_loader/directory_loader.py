from langchain_community.document_loaders import DirectoryLoader

loader = DirectoryLoader(
    path='books',
    glob = '*.pdf',
    loader_cls = 
)


