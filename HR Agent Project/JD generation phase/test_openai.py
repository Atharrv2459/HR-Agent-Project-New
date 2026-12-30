import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    raise SystemExit("Set OPENAI_API_KEY in your local .env first.")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

try:
    response = client.responses.create(
        model="gpt-5-nano",
        input="Say Hello!"
    )

    print("✅ API Key is working!")
    print(response.output_text)

except Exception as e:
    print("❌ Error:")
    print(e)