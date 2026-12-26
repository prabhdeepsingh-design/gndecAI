import os, asyncio
from langchain_openai import ChatOpenAI

API_KEY = os.environ.get("NVIDIA_NIM_API_KEY") or os.environ.get("OPENAI_API_KEY")
if not API_KEY:
    raise RuntimeError("Set NVIDIA_NIM_API_KEY or OPENAI_API_KEY to run this live streaming script.")

llm = ChatOpenAI(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    api_key=API_KEY,
    base_url="https://integrate.api.nvidia.com/v1",
    temperature=0.0
)

async def main():
    async for chunk in llm.astream("Hi"):
        print(repr(chunk))
        break

asyncio.run(main())
