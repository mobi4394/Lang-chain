from typing import TypedDict

class Person(TypedDict):
    name: str
    age: int
    email: str

new_person = Person(name='John', age=30, email='[EMAIL_ADDRESS]')
print(new_person)
    