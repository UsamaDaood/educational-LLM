from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

model_path = "./model/mistral"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)
qa_pipeline = pipeline("text-generation", model=model, tokenizer=tokenizer)

def get_answer(context, question):
    prompt = f"Context: {context}\nQuestion: {question}\nAnswer:"
    result = qa_pipeline(prompt, max_length=200)
    return result[0]["generated_text"].split("Answer:")[1].strip()
