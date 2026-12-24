from langchain_community.retrievers import WikipediaRetriever

Retriever = WikipediaRetriever(top_k_results=2, lang='en')

query = "Geopolitical history of india and pakistan from the perspective of chin"

docs = Retriever.invoke(query)


# Print retrieved content
for i, doc in enumerate(docs):
    print(f"\n--- Result {i+1} ---")
    print(f"Content:\n{doc.page_content}...")  # truncate for display


    