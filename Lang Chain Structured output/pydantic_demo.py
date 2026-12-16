

from langchain_opemai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict,Annotated,Optional,Literal
from pydantic import BaseModel, Field , Optio
from typing import Optional
from pydantic import BaseModel , EmailStr , Field

class Student(BaseModel):

    name: str = "Mobeen"
    age: Optional[int] = None
    email: EmailStr
    cgpa : float = Field(gt = 0 , lt = 4.0, default=5 , description='A decimal value representing the CGPA of the student.')


new_student = {'age' : '22' ,'email' : 'abc@gmail.com' , 'cgpa' : '3.9' }   

student = Student(**new_student) 

student_dict = dict(student)

print(student_dict['age'])

student_json = student.model_dump_json()





