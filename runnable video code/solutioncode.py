import random
from abc import ABC, abstractmethod


class Runnable(ABC):

    @abstractmethod
    def invoke(self, input_data):
        pass


class naklillm(Runnable):

    def __init__(self):
        print('llm created')

    def invoke(self, prompt):
        response_list = [
            'delhi is the capital of India',
            'PSL is a cricket league',
            'AI stands for Artificial Intelligence'
        ]

        return {'response': random.choice(response_list)}

    def predict(self, prompt):
        response_list = [
            'delhi is the capital of India',
            'PSL is a cricket league',
            'AI stands for Artificial Intelligence'
        ]

        return {'response': random.choice(response_list)}


llm = naklillm()


class nakliprompttemplate(Runnable):

    def __init__(self, template, input_variables):
        self.template = template
        self.input_variables = input_variables

    def invoke(self, input_dict):
        return self.template.format(**input_dict)

    def format(self, input_dict):
        return self.template.format(**input_dict)


class naklistroutputparser(Runnable):

    def __init__(self):
        pass

    def invoke(self, input_data):
        return input_data['response']


class RunnableConnector(Runnable):

    def __init__(self, runnable_list):
        self.runnable_list = runnable_list

    def invoke(self, input_data):
        for runnable in self.runnable_list:
            input_data = runnable.invoke(input_data)

        return input_data


template = nakliprompttemplate(
    template="write a {length} poem about {topic}",
    input_variables=['length', 'topic']
)

llm = naklillm()
parser = naklistroutputparser()

chain = RunnableConnector([template, llm, parser])
print(chain.invoke({'length': 'long', 'topic': 'india'}))

# {'response': 'Ai stands for Artificial Intelligence'}

template1 = nakliprompttemplate(
    template='write a joke about {topic}',
    input_variables=['topic']
)

template2 = nakliprompttemplate(
    template='Explaina the following joke {response}',
    input_variables=['response']
)

llm = naklillm()
parser = naklistroutputparser()

chain1 = RunnableConnector([template1, llm])
chain1.invoke({'topic': 'AI'})

chain2 = RunnableConnector([template2,llm,parser])
chain2.invoke({'response':'This is a joke'})

final_chain = RunnableConnector([chain1,chain2])

print(final_chain.invoke({'topic':'cricket'}))

