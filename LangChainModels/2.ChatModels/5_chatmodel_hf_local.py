import os
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

cache_dir = "D:/huggingface_cache" if os.path.exists("D:/") else os.path.expanduser("~/.cache/huggingface")
os.makedirs(cache_dir, exist_ok=True)
os.environ['HF_HOME'] = cache_dir

token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
if token:
    os.environ["HF_TOKEN"] = token

from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="HuggingFaceTB/SmolLM2-135M-Instruct",
    task="text-generation",
    pipeline_kwargs={
        "temperature": 0.5,
        "max_new_tokens": 100,
    }
)

model = ChatHuggingFace(llm=llm)

result = model.invoke([("human", "What is the capital of Pakistan?")])

print(result.content, flush=True)
