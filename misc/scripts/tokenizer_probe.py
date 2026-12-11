from llama_index.core.utils import get_tokenizer


tokenizer = get_tokenizer()
sample = "How do I keep getting stronger?"

print("Token count:", len(tokenizer(sample)))
