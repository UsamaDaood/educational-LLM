# 📘 Educational LLM

An open-source Educational Large Language Model (LLM) built using Hugging Face Transformers and FastAPI. This project fine-tunes Mistral-7B on the SQuAD v2 dataset to answer educational questions and serve responses via an API.

---

## 🧠 Features

- Fine-tuned on SQuAD v2 for question answering
- Uses Mistral-7B (open-source LLM)
- FastAPI backend for serving responses
- Modular training and inference pipeline
- Easily deployable across platforms

---

## 📁 Project Structure

```bash
educational_llm/
├── api/
│   ├── main.py               # FastAPI app
│   └── inference.py          # Inference logic
├── training/
│   ├── train.py              # Fine-tuning script
│   ├── preprocess.py         # Dataset formatting
│   └── config.py             # Config variables
├── model/                    # Saved fine-tuned model
├── data/                     # Cached dataset
├── requirements.txt          # Dependencies
└── README.md                 # This file
```

---

## ⚙️ Setup Instructions

### 1. Clone the repo

```bash
git clone https://github.com/your-username/educational-llm.git
cd educational-llm
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

```bash
python training/train.py
```

This will save the fine-tuned model to `model/mistral/`.

---

## 🚀 Run the API

```bash
uvicorn api.main:app --reload
```

Visit: [http://localhost:8000](http://localhost:8000)

---

## 📡 API Endpoints

### 🔍 `/educate` — Ask a question

**Method:** `POST`  
**Content-Type:** `application/json`

**Request Format:**

```json
{
  "question": "What is photosynthesis?",
  "context": "Photosynthesis is the process by which green plants convert sunlight into energy..."
}
```

**Response Format:**

```json
{
  "answer": "Photosynthesis is the process by which green plants convert sunlight into energy."
}
```

---

## 🧪 Test with `curl`

```bash
curl -X POST http://localhost:8000/educate \
-H "Content-Type: application/json" \
-d '{"question": "What is gravity?", "context": "Gravity is a force that attracts objects toward each other..."}'
```

---

## 📦 Model Details

- **Base Model:** `mistralai/Mistral-7B-v0.1`
- **Dataset:** `squad_v2`
- **Fine-tuning:** QLoRA via PEFT
- **Serving:** FastAPI + Transformers pipeline

---

## 📌 Notes

- Ensure you have a GPU with sufficient VRAM (16GB+) for training.
- You can swap in other datasets like WikiText or OpenBookQA.
- For deployment, consider Docker or Hugging Face Spaces.

```

```
