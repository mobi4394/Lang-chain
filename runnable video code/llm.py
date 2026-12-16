import random

class naklillm:

    def __init__(self):
        print('llm created')

    def predict(self, prompt):
        response_list = [
            'delhi is the capital of India',
            'PSL is a cricket league',
            'AI stands for Artificial Intelligence'
        ]

        return {'response': random.choice(response_list)}

llm = naklillm()
llm.predict('what is the capital of india')

class nakliprompttemplate:

  def __init__(self,template,input_variables):
    self.template = template
    self.input_variables = input_variables

  def format (self , input_dict):
    return self.template.format(**input_dict)  

template = nakliprompttemplate(
    template="write a {length} poem about {topic}",
    input_variables=['length', 'topic']
)

prompt = template.format({'length': 'short', 'topic': 'india'})
print(prompt)

llm = naklillm()
print(llm.predict(prompt))

class naklillmchain:

  def __init__(self,llm,prompt):
    self.llm = llm
    self.prompt = prompt

  def run(self, input_dict)

    self.prompt.format(input_dict)
    result = self.llm.predict(final_prompt)
    return result['response']

template = nakliprompttemplate(
    template="write a {length} poem about {topic}",
    input_variables=['length', 'topic']
)

llm = naklillm()

chain = naklillmchain(llm,template)

chain.run('length','short','topic','pakistan')




  
