export RAGFUSE_LLM_PROVIDER=openai
export RAGFUSE_LLM_MODEL="qwen2.5-7b-instruct"   # whatever LM Studio exposes
export OPENAI_API_KEY="lm-studio"
export RAGFUSE_LLM_API_BASE_URL="http://192.168.1.7:1234/v1"
# (Optional for other tooling)
# export OPENAI_BASE_URL="http://192.168.1.7:1234/v1"
export RAGFUSE_VECTOR_STORE_PROVIDER=chroma
export RAGFUSE_VECTOR_STORE_PERSIST_DIRECTORY=./chroma_db
export TOKENIZERS_PARALLELISM=false
