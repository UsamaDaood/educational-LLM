from fastapi import FastAPI, Request
from api.inference import get_answer

app = FastAPI()

@app.post("/educate")
async def educate(request: Request):
    data = await request.json()
    question = data["question"]
    context = data["context"]
    answer = get_answer(context, question)
    return {"answer": answer}
