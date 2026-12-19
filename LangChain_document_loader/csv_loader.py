from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path='student_project_data.csv')

docs = loader.load()

print(len(docs[1]))

