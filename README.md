# 🧠 BERT News Topic Classifier

A production-ready NLP system that fine-tunes **BERT** (`bert-base-uncased`) on the **AG News** dataset to classify news headlines into 4 categories: **World**, **Sports**, **Business**, and **Sci/Tech**.

---

## 📁 Project Structure

```
news_classifier/
├── app.py              ← Flask REST API + frontend server
├── train.py            ← Fine-tuning pipeline entry point
├── predict.py          ← CLI inference tool
├── evaluate.py         ← Standalone evaluation script
├── requirements.txt
├── .env.example
│
├── model/
│   └── saved_model/    ← Saved BERT checkpoints
│
├── dataset/
│   └── test.csv        ← Local AG News test set (7,600 rows)
│
├── templates/
│   └── index.html      ← Frontend dashboard
│
├── static/
│   ├── css/style.css
│   └── js/script.js
│
├── utils/
│   ├── preprocessing.py ← Dataset loading, tokenisation, DataLoaders
│   ├── trainer.py       ← Training/validation loops, checkpointing
│   ├── inference.py     ← Model loading and prediction
│   ├── metrics.py       ← Accuracy, F1, confusion matrix, plots
│   └── helpers.py       ← Logging, seed, config utilities
│
└── outputs/            ← Training plots, evaluation results
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model

**Option A — Full AG News (120k samples, recommended):**
```bash
python train.py
```

**Option B — Local CSV (7,600 samples, faster for testing):**
```bash
python train.py --source csv --csv_path dataset/test.csv
```

**Option C — Quick smoke test (500 samples, 1 epoch):**
```bash
python train.py --source csv --sample_size 500 --epochs 1
```

### 3. Launch the web app
```bash
python app.py
```
Open `http://localhost:5000` in your browser.

### 4. CLI prediction
```bash
python predict.py --text "Apple launches new AI chip for iPhone 17"
python predict.py --csv dataset/test.csv --n 20 --export outputs/predictions.json
```

### 5. Evaluate on test set
```bash
python evaluate.py --source csv --csv dataset/test.csv
```

---

## 🌐 REST API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/predict` | Classify a single headline |
| `POST` | `/predict/batch` | Classify multiple headlines |
| `GET`  | `/history` | Return prediction history |
| `DELETE` | `/clear-history` | Clear prediction history |
| `GET`  | `/health` | Model health check |
| `GET`  | `/model-info` | Model metadata |
| `GET`  | `/examples` | Example headlines |

**POST /predict example:**
```json
// Request
{ "text": "Apple launches new AI-powered iPhone" }

// Response
{
  "success": true,
  "category": "Sci/Tech",
  "emoji": "🔬",
  "confidence": 96.4,
  "probabilities": {
    "World": 0.8, "Sports": 0.4, "Business": 2.4, "Sci/Tech": 96.4
  },
  "top_k_predictions": [
    { "category": "Sci/Tech", "probability": 96.4 },
    ...
  ],
  "inference_time_ms": 45.2
}
```

---

## 🏋️ Training Pipeline

1. **Load** AG News from Hugging Face hub OR local CSV
2. **Clean** text (strip whitespace, collapse spaces)
3. **Split** into train/val (80/20, stratified)
4. **Tokenise** with `BertTokenizer` (max_length=128, padding, truncation)
5. **Build** `AGNewsDataset` → `DataLoader` (pin_memory on GPU)
6. **Load** `bert-base-uncased` + classification head (4 outputs)
7. **Optimise** with AdamW + linear warm-up / linear decay
8. **Train** for N epochs with AMP (mixed precision) on CUDA
9. **Validate** after each epoch; save best checkpoint by val_loss
10. **Early stop** if val_loss stagnates for `patience` epochs
11. **Plot** loss/accuracy curves, confusion matrix, per-class F1

---

## 📊 Expected Results (full AG News, 3 epochs)

| Metric    | Score |
|-----------|-------|
| Accuracy  | ~94%  |
| Precision | ~94%  |
| Recall    | ~94%  |
| F1-Score  | ~94%  |

---

## ⚙️ Hyperparameters

| Parameter | Default | CLI flag |
|-----------|---------|----------|
| Learning rate | 2e-5 | `--lr` |
| Batch size | 16 | `--batch_size` |
| Epochs | 3 | `--epochs` |
| Max sequence length | 128 | `--max_length` |
| Warmup ratio | 10% | — |
| Weight decay | 0.01 | — |
| Early stopping patience | 3 | `--patience` |

---

## 🔧 Common Errors & Fixes

| Error | Fix |
|-------|-----|
| `FileNotFoundError: model/saved_model/best` | Run `python train.py` first |
| `CUDA out of memory` | Reduce `--batch_size` to 8 |
| `ModuleNotFoundError: transformers` | Run `pip install -r requirements.txt` |
| `Connection refused` on `/predict` | Start Flask with `python app.py` |
| Slow training | Use `--sample_size 2000 --epochs 1` for quick test |
| Dataset download fails | Use `--source csv --csv_path dataset/test.csv` |

---

## 🌍 Deployment

### Heroku
```bash
echo "web: gunicorn app:app" > Procfile
git push heroku main
heroku config:set MODEL_DIR=model/saved_model/best
```

### Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
EXPOSE 5000
CMD ["python", "app.py"]
```

### HuggingFace Spaces (Gradio alternative)
Push the `model/saved_model/best` folder to a HF model repo and reference it.

---

## 🔮 Future Improvements

- [ ] DistilBERT for 3× faster inference
- [ ] RoBERTa for higher accuracy
- [ ] Gradio / Streamlit UI
- [ ] Docker Compose with Redis for caching
- [ ] Model quantisation (INT8) for faster CPU inference
- [ ] Active learning loop for new categories
- [ ] Async batch inference with Celery
- [ ] A/B testing between model versions

---

Built with 🤗 Hugging Face Transformers · PyTorch · Flask · Bootstrap 5
