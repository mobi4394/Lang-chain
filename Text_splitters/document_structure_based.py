from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

text = """# Simple Python Program

name = input("Enter your name: ")
age = int(input("Enter your age: "))

print("\n--- User Information ---")
print("Name:", name)
print("Age:", age)

if age >= 18:
    print("You are an adult.")
else:
    print("You are under 18.")

print("Keep learning and keep growing!")
"""


spliter = RecursiveCharacterTextSplitter.from_language(
    language=Language.python,
    chunk_size=50,
    chunk_overlap=10,
)

chunks = spliter.split_text(text)
print(chunks)
print(len(chunks))
print(chunks[0])
