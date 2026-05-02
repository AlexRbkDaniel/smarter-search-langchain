import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

load_dotenv()


class LLMLoader:
    def __init__(self, model: str = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001"), max_tokens: int = 256, temperature: float = 0.5):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def load(self) -> ChatAnthropic:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not found in environment")

        return ChatAnthropic(
            model_name=self.model,
            max_tokens_to_sample=self.max_tokens,
            temperature=self.temperature,
            api_key=api_key,
        )
