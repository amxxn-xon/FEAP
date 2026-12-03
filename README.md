# 🔬 Forensic Entity-Action Profiler (FEAP)

An object-oriented NLP dashboard for exploratory forensic-linguistic analysis of an email corpus. It was built around the publicly released Epstein emails (see [epstein-email-corpus](https://github.com/amxxn-xon/epstein-email-corpus)) and brings parsing, entity networks, topic models and time-series views into one place.

---

## ⚡ Quick start (Windows)

### 1. Prerequisites
- **Python 3.10 or higher**
- `pip` on your system PATH

### 2. Install
Open a terminal in the project folder and run:

```powershell
pip install -r requirements.txt
```

*This installs the PyTorch CPU build, Transformers, spaCy and the other analysis libraries.*

### 3. Download the spaCy model
The Syntactic X-Ray module needs spaCy's small English model:

```powershell
python -m spacy download en_core_web_sm
```

### 4. Run the dashboard

```powershell
streamlit run app.py
```

---

## 🧩 Modules

1. **🧬 Syntactic X-Ray**: dependency parsing, to look at who does what to whom in each message.
2. **🕸 Entity Spiderweb**: an interactive co-occurrence network of people, organisations and places.
3. **🫧 Topic Decoder**: unsupervised LDA topic modelling.
4. **📈 Diachronic Timeline**: how lexical density and modal hedging change over time.
5. **⚡ Intent Labeller** (exploratory): zero-shot intent labelling with a pretrained model. The labels have not been validated against human annotation, so treat them as prompts for close reading, not findings.

---

## 📁 Project structure
- `app.py`: the Streamlit dashboard (UI)
- `engine.py`: the processing engine (OOP)
- `data/`: the cleaned and annotated corpus as JSON
- `.streamlit/config.toml`: settings that stop the PyTorch/Streamlit file watcher from clashing

---
**Author**: [Ameen](https://github.com/amxxn-xon)
