# A RAG-Based Multi-Source Question Answering System for VN30 Stock Decision Support

## 0) Prerequisites

### Windows
- Python **3.10+** (recommended **3.10/3.11**)
- Git

### macOS (all Macs: Intel + Apple Silicon)
- Python **3.10+** (recommended **3.11** for best compatibility)
- Xcode Command Line Tools
- Homebrew (recommended)

> For “works everywhere” thesis/demo setups, Python **3.11** is strongly recommended:
```bash
brew install python@3.11
```

---
## 1) Create & activate virtual environment (venv)

### Windows 
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### macOS (Terminal)
```bash
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 -m venv .venv
source .venv/bin/activate
```


## 2) Install dependencies

### Windows / macOS (same commands inside venv)
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -U playwright
python -m playwright install chromium
```

---

## 3) Run the Backend (FastAPI)

### Windows / macOS
```bash
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

API docs:
- `http://127.0.0.1:8000/docs`

---

## 4) Run the UI (Streamlit) — Optional

Open a **new terminal**, activate the same venv again, then:

### Windows
```bash
cd ui
cd web
npm run dev
```

### macOS
```bash
cd ui
cd web
npm run dev
```
---

## 5) Model Setup

Due to GitHub file size limits, the trained models are **not included in this repository**.

Please download the models from the following link:

**Google Drive**
https://drive.google.com/drive/folders/1Ek-jftIt4tLcIXLZNSMoFM77rN0Qr-Mo?usp=sharing
