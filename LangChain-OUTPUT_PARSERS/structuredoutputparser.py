from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import BaseOutputParser
import json
import re

load_dotenv()

# ── Minimal StructuredOutputParser (langchain.output_parsers removed in v1.3) ──

class ResponseSchema:
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

class StructuredOutputParser(BaseOutputParser):
    schemas: list = []

    @classmethod
    def from_response_schemas(cls, schemas):
        obj = cls()
        obj.schemas = schemas
        return obj

    def get_format_instructions(self) -> str:
        """Returns a concrete JSON example — critical for small models."""
        example = ", ".join(f'"{s.name}": "..."' for s in self.schemas)
        return f'Reply with ONLY this JSON format, no extra text:\n{{{example}}}'

    def parse(self, text: str) -> dict:
        # Reattach opening brace if prompt-primed
        if not text.lstrip().startswith("{"):
            text = "{" + text

        # Try markdown code block first
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # Try first {...} block (non-greedy)
        match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

        # Last resort: fix single quotes and trailing commas
        fixed = re.sub(r"'", '"', text)
        fixed = re.sub(r",\s*}", "}", fixed)
        match = re.search(r"\{[^{}]*\}", fixed, re.DOTALL)
        if match:
            return json.loads(match.group(0))

        raise ValueError(f"No valid JSON found in model output:\n{text}")

# ── Load local TinyLlama model ──────────────────────────────────────────────

pipe = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    max_new_tokens=150,
    return_full_text=False,
    do_sample=False,          # greedy — more predictable JSON output
)
llm = HuggingFacePipeline(pipeline=pipe)

# ── Schema & parser ──────────────────────────────────────────────────────────

schema = [
    ResponseSchema(name='fact_1', description='first fact about the topic'),
    ResponseSchema(name='fact_2', description='second fact about the topic'),
    ResponseSchema(name='fact_3', description='third fact about the topic'),
]

parser = StructuredOutputParser.from_response_schemas(schema)

# Concrete few-shot example prompt — small models need to SEE the exact format
PROMPT_TEMPLATE = """\
<|system|>
You are a JSON generator. You ONLY output valid JSON, nothing else.</s>
<|user|>
Give three facts about black holes in this exact JSON format:
{{"fact_1": "Black holes have extremely strong gravity.", "fact_2": "Nothing can escape a black hole, not even light.", "fact_3": "Black holes are formed from collapsed massive stars."}}

Now give three facts about {topic} in the same JSON format:</s>
<|assistant|>
{{"""

template = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=['topic'],
)

# ── Run ──────────────────────────────────────────────────────────────────────

raw_out  = llm.invoke(template.invoke({'topic': 'black hole'}))
raw_text = raw_out.content if hasattr(raw_out, 'content') else raw_out

print("Raw model output:", repr(raw_text))

try:
    result = parser.parse(raw_text)
    print("\nParsed result:")
    for key, val in result.items():
        print(f"  {key}: {val}")
except Exception as e:
    print(f"\nCould not parse output: {e}")
