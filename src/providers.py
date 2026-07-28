"""
🔌 MULTI-PROVIDER LLM ADAPTER (OpenAI, Gemini, Anthropic, OpenRouter & Offline Mock)
Hỗ trợ chuyển đổi linh hoạt giữa các nhà cung cấp AI chỉ bằng cách đổi biến môi trường LLM_PROVIDER.
"""

import os
import sys
import json
import re
import requests
from dotenv import load_dotenv

# Đảm bảo in ra Tiếng Việt và Emojis không bị lỗi trên Windows Console
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

load_dotenv()

class BaseLLMProvider:
    """Interface cơ sở cho tất cả các LLM Provider"""
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        raise NotImplementedError

    def generate_json(
        self,
        prompt: str,
        schema: dict,
        system_prompt: str = "",
    ) -> dict:
        """Generate and validate a JSON object.

        Providers with native structured output may override this method. The
        generic implementation keeps the adapter backwards compatible for the
        lab's mock and test providers.
        """
        response = self.generate(prompt, system_prompt=system_prompt)
        match = re.search(r"\{.*\}", response, flags=re.DOTALL)
        if not match:
            raise ValueError("Provider không trả về JSON object.")
        parsed = json.loads(match.group(0))
        if not isinstance(parsed, dict):
            raise ValueError("Provider JSON phải là object.")
        return parsed


class GeminiProvider(BaseLLMProvider):
    """Google Gemini Provider"""
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model_name = model or os.getenv("LLM_MODEL") or "gemini-2.5-pro"
        self.fallback_model_name = os.getenv(
            "LLM_FALLBACK_MODEL", "gemini-2.5-flash"
        ).strip()
        self._client_instance = None
        self.last_model_used = None

    def _client(self):
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            raise RuntimeError(
                "Chưa cấu hình GEMINI_API_KEY trong file .env."
            )
        if self._client_instance is None:
            from google import genai
            from google.genai import types

            self._client_instance = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(
                    timeout=10000,
                    retryOptions=types.HttpRetryOptions(attempts=1),
                ),
            )
        return self._client_instance

    def _model_names(self) -> list[str]:
        names = [self.model_name]
        if self.fallback_model_name and self.fallback_model_name not in names:
            names.append(self.fallback_model_name)
        return names

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        errors = []
        for model_name in self._model_names():
            try:
                response = self._client().models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=(
                        {"system_instruction": system_prompt}
                        if system_prompt
                        else None
                    ),
                )
                if not response.text:
                    raise ValueError("Gemini trả về nội dung rỗng.")
                self.last_model_used = model_name
                return response.text
            except Exception as exc:
                errors.append(exc)
        error = errors[-1] if errors else RuntimeError("Không có model Gemini.")
        raise RuntimeError(f"Gemini không khả dụng: {error}") from error

    def generate_json(
        self,
        prompt: str,
        schema: dict,
        system_prompt: str = "",
    ) -> dict:
        errors = []
        for model_name in self._model_names():
            try:
                config = {
                    "response_mime_type": "application/json",
                    "response_schema": schema,
                }
                if system_prompt:
                    config["system_instruction"] = system_prompt
                response = self._client().models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                if not response.text:
                    raise ValueError("Gemini trả về JSON rỗng.")
                parsed = json.loads(response.text)
                if not isinstance(parsed, dict):
                    raise ValueError("Gemini JSON phải là object.")
                self.last_model_used = model_name
                return parsed
            except Exception as exc:
                errors.append(exc)
        error = errors[-1] if errors else RuntimeError("Không có model Gemini.")
        raise RuntimeError(f"Gemini structured output lỗi: {error}") from error


class OpenAIProvider(BaseLLMProvider):
    """OpenAI Provider (GPT-4o, GPT-3.5-turbo, etc.)"""
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model_name = model or os.getenv("LLM_MODEL") or "gpt-4o-mini"
        
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        if not self.api_key or self.api_key == "your_openai_api_key_here":
            return "[OpenAI Error]: Chưa cấu hình OPENAI_API_KEY trong file .env!"
        try:
            import openai
            client = openai.OpenAI(api_key=self.api_key)
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            
            response = client.chat.completions.create(
                model=self.model_name,
                messages=messages
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"[OpenAI Exception]: {str(e)}"


class AnthropicProvider(BaseLLMProvider):
    """Anthropic Claude Provider (Claude 3.5 Sonnet, Claude 3 Haiku)"""
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model_name = model or os.getenv("LLM_MODEL") or "claude-3-haiku-20240307"
        
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        if not self.api_key or self.api_key == "your_anthropic_api_key_here":
            return "[Anthropic Error]: Chưa cấu hình ANTHROPIC_API_KEY trong file .env!"
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=self.api_key)
            kwargs = {
                "model": self.model_name,
                "max_tokens": 1000,
                "messages": [{"role": "user", "content": prompt}]
            }
            if system_prompt:
                kwargs["system"] = system_prompt
                
            response = client.messages.create(**kwargs)
            return response.content[0].text
        except Exception as e:
            return f"[Anthropic Exception]: {str(e)}"


class OpenRouterProvider(BaseLLMProvider):
    """OpenRouter Provider (Hỗ trợ gọi mọi model qua OpenRouter API)"""
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.model_name = model or os.getenv("LLM_MODEL") or "google/gemini-2.5-flash"
        
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        if not self.api_key or self.api_key == "your_openrouter_api_key_here":
            return "[OpenRouter Error]: Chưa cấu hình OPENROUTER_API_KEY trong file .env!"
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            
            payload = {
                "model": self.model_name,
                "messages": messages
            }
            res = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload, timeout=30)
            if res.status_code == 200:
                data = res.json()
                return data["choices"][0]["message"]["content"]
            else:
                return f"[OpenRouter API Error {res.status_code}]: {res.text}"
        except Exception as e:
            return f"[OpenRouter Exception]: {str(e)}"


class MockProvider(BaseLLMProvider):
    """Offline Mock Provider (Cho bài test không cần kết nối API)"""
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        text = prompt.lower()
        if "cảm xúc" in text or "thích mình" in text:
            return "Cupid không thể kết luận cảm xúc của người khác."
        return "Cupid đang dùng deterministic fallback từ dữ liệu tự nguyện đã có."


def get_llm_provider(provider_name: str = None) -> BaseLLMProvider:
    """Factory function tự chọn Provider từ biến môi trường LLM_PROVIDER"""
    name = (provider_name or os.getenv("LLM_PROVIDER") or "mock").lower().strip()
    
    if name == "gemini":
        return GeminiProvider()
    elif name == "openai":
        return OpenAIProvider()
    elif name == "anthropic":
        return AnthropicProvider()
    elif name == "openrouter":
        return OpenRouterProvider()
    else:
        return MockProvider()


if __name__ == "__main__":
    print("=== TEST MULTI-PROVIDER LLM ADAPTER ===")
    provider = get_llm_provider()
    print(f"✅ Provider đang dùng: {provider.__class__.__name__}")
    print(f"🤖 User Query: Hello")
    print(f"💬 Response  : {provider.generate('Hello')}")
