from datasets import load_dataset
from training.config import MAX_LENGTH, MODEL_NAME
from transformers import AutoTokenizer

def build_prompt(context, question, answer):
    return f"Context: {context}\nQuestion: {question}\nAnswer: {answer}"

def format_example(example):
    context = example.get("context", "")
    question = example.get("question", "")
    answers = example.get("answers", {}).get("text", [])
    answer = answers[0] if answers else "No answer"
    prompt = build_prompt(context, question, answer)
    return {"prompt": prompt, "response": answer}

def tokenize_example(example, tokenizer):
    full_text = f"{example['prompt']} {example['response']}"
    return tokenizer(
        full_text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )

def load_and_format():
    dataset = load_dataset("squad_v2", cache_dir="./data/squad_v2")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    formatted_train = dataset["train"].map(format_example)
    formatted_val = dataset["validation"].map(format_example)

    tokenized_train = formatted_train.map(lambda x: tokenize_example(x, tokenizer))
    tokenized_val = formatted_val.map(lambda x: tokenize_example(x, tokenizer))

    return tokenized_train, tokenized_val
