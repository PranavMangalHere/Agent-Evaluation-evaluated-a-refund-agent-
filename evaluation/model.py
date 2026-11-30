import os
from dotenv import load_dotenv
from deepeval.models import OpenAIModel

load_dotenv()

eval_model = OpenAIModel(
    model="global.openai.gpt-6-luna",
    api_key=os.environ["OPENAI_API_KEY"],
    base_url="https://next.elitea.ai/llm/v1",
    default_headers={
            "OpenAI-Project": "1",
        },
    temperature=0,
)