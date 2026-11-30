from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import os

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("API key not found. Check your .env file")

model = ChatOpenAI(
    model="global.openai.gpt-6-luna",
    api_key=api_key,
    base_url="https://next.elitea.ai/llm/v1",
    default_headers={
        "OpenAI-Project": "1",
    },
    temperature=0,
)

try:
    response = model.invoke("Tell me something about the sun in 2 sentences")
    print(response.content)

except Exception as e:
    print(f"API Error: {e}")