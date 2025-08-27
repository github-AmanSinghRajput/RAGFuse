"""
Minimal example using OllamaLLM via environment variables.

Usage:
  source ./env.ollama.sh
  poetry run python examples/ask_ollama.py
"""
from ragfuse.llms.ollama_llm import OllamaLLM


def main() -> None:
    llm = OllamaLLM()  # reads OLLAMA_BASE_URL and RAGFUSE_LLM_MODEL from env
    resp = llm.generate(prompt="Say hello from Ollama.")
    print("Model:", resp.model_name)
    print("Tokens:", resp.tokens_used)
    print("Text:\n", resp.text)


if __name__ == "__main__":
    main()

