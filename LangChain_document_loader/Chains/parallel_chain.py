import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel


load_dotenv()

# Model 1: GPT OSS 20B via Groq (notes generation + merging)
model1 = ChatGroq(model="openai/gpt-oss-20b")

# Model 2: GPT OSS 120B via Groq (Q&A generation)
model2 = ChatGroq(model="openai/gpt-oss-120b")

prompt1 = PromptTemplate(
    template='generate short and simple notes from the following text \n {text}',
    input_variables=['text']
)

prompt2 = PromptTemplate(
    template='generate five question answers from the following {text}',
    input_variables=['text']
)

prompt3 = PromptTemplate(
    template='Merge the provided notes and quiz into a single document \n notes ->{notes} and quiz ->{quiz}\n',
    input_variables=['notes', 'quiz']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes': prompt1 | model1 | parser,
    'quiz': prompt2 | model2 | parser
})

merge_chain = prompt3 | model1 | parser

chain = parallel_chain | merge_chain

text = """
A Support Vector Machine (SVM) is a powerful, supervised machine learning algorithm mainly used for classification and regression tasks, as well as outlier detection.

Core Concepts

• Hyperplane: A decision boundary that separates data points into different classes. In a 2D space, it is a straight line; in 3D, it is a flat plane; in higher dimensions, it is an n-1 dimensional hyperplane.
• Support Vectors: The data points closest to the hyperplane. They dictate the position, orientation, and margin of the hyperplane. If you remove them, the hyperplane changes.
• Margin: The distance between the hyperplane and the nearest support vectors from either class. SVM tries to find the maximum margin because a wider margin leads to better generalization on unseen data.

Types of SVM

• Linear SVM: Used when data can be cleanly separated by a straight line or flat hyperplane.
• Non-Linear SVM: Used when data cannot be separated by a straight line. It uses kernel functions (like Polynomial or Radial Basis Function - RBF) to map lower-dimensional data into higher-dimensional space where a linear boundary can separate it (known as the kernel trick).
• Support Vector Regression (SVR): Adapts the SVM principle to predict continuous numeric values instead of discrete classes.
• One-Class SVM: Used for anomaly and novelty detection by drawing a boundary around "normal" data and flagging anything outside it as an outlier.

Key Parameters & Trade-offs

• C (Regularization Parameter): Controls the trade-off between having a smooth decision boundary (large margin) and classifying all training points correctly.
	• A large C penalizes misclassifications strictly, creating a tighter/harder margin (risk of overfitting).
	• A small C allows more misclassifications for a wider margin (risk of underfitting).
• Hard Margin vs. Soft Margin:
	• Hard margin assumes data is 100% linearly separable without errors.
	• Soft margin introduces slack variables to handle noise or overlapping classes.
• Gamma: Defines how far the influence of a single training example reaches (used in RBF kernels). High gamma means close reach (complex curves), while low gamma means a broader, generalized influence.
Learn more about implementation details on the Scikit-Learn SVM Documentation or read the GeeksforGeeks SVM Guide.
If you'd like, let me know:
• Are you working on a classification or regression problem?
• Do you need help with code (e.g., Python/Scikit-learn) to implement an SVM?
"""


result = chain.invoke({'text': text})

print(result)

chain.get_graph().print_ascii()








