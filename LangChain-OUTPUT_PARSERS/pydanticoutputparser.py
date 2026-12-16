import re
import json
from langchain_core.output_parsers import PydanticOutputParser
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field

load_dotenv()

# ── Local model ──────────────────────────────────────────────────────────────

pipe = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    max_new_tokens=150,
    return_full_text=False,
    do_sample=False,          # greedy — more predictable output
)
model = HuggingFacePipeline(pipeline=pipe)

# ── Pydantic schema ──────────────────────────────────────────────────────────

class Person(BaseModel):
    name: str = Field(description='Name of the person')
    age:  int  = Field(gt=18, description='Age of the person')
    city: str  = Field(description='City the person lives in')

parser = PydanticOutputParser(pydantic_object=Person)

# ── Prompt — concrete example is critical for small models ───────────────────

PROMPT_TEMPLATE = """\
<|system|>
You are a JSON generator. You ONLY output valid JSON, nothing else.</s>
<|user|>
Generate a fictional {place} person. Reply with ONLY this JSON (fill in real values):
{{"name": "Ahmad Ali", "age": 28, "city": "Karachi"}}

Now generate a NEW fictional {place} person in the same JSON format:</s>
<|assistant|>
{{"""

template = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=['place'],
)

# ── Robust JSON extractor ────────────────────────────────────────────────────

def extract_json(raw: str) -> dict:
    """Pull the first valid JSON object out of raw model output."""
    # Re-attach the opening brace we used in the prompt trick
    text = "{" + raw if not raw.lstrip().startswith("{") else raw

    # Try to find a {...} block
    match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if match:
        candidate = match.group(0)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Last resort: fix common issues (single quotes, trailing commas)
    fixed = re.sub(r"'", '"', text)
    fixed = re.sub(r',\s*}', '}', fixed)
    match2 = re.search(r'\{[^{}]*\}', fixed, re.DOTALL)
    if match2:
        return json.loads(match2.group(0))

    raise ValueError(f"No valid JSON found in model output:\n{raw}")

# ── Run ──────────────────────────────────────────────────────────────────────

prompt   = template.invoke({'place': 'Pakistani'})
raw_out  = model.invoke(prompt)
raw_text = raw_out.content if hasattr(raw_out, 'content') else raw_out

print("Raw model output:", repr(raw_text))

try:
    data         = extract_json(raw_text)
    final_result = Person(**data)
    print("\nParsed result:", final_result)
except Exception as e:
    print(f"\nCould not parse output: {e}")