from langchain_community.retrievers import WikipediaRetriever

Retriever = WikipediaRetriever(top_k_results=2, lang='en')

query = "Geopolitical history of india and pakistan from the perspective of chin"

docs = Retriever.invoke(query)
