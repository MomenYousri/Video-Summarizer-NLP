# Video-Summarizer-NLP
<div align="center">

# 🎬 Video Summarizer

### Turn long Arabic videos into short, readable summaries

*Speech-to-Text with **Whisper** → Chunking → Summarization with **mT5***

<br>

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Hugging Face](https://img.shields.io/badge/🤗_Transformers-FFD21E?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Whisper](https://img.shields.io/badge/Whisper-412991?style=for-the-badge&logo=openai&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)

<sub>Built during <b>Lab 1</b> of the <b>Hindawi TIPS</b> training program</sub>

</div>

---

## 📖 Table of Contents

- [✨ Overview](#-overview)
- [🧠 How It Works](#-how-it-works)
- [🛠️ Tech Stack](#️-tech-stack)
- [🚀 Quick Start](#-quick-start)
- [🎛️ Tuning](#️-tuning)
- [📊 Example](#-example)
- [⚠️ Known Issues](#️-known-issues)
- [🔭 Roadmap](#-roadmap)
- [🙏 Acknowledgements](#-acknowledgements)

---

## ✨ Overview

Watching a one-hour video to find out what it says is slow. **Video Summarizer** is an end-to-end NLP pipeline that does it for you:

| | Feature |
|---|---|
| 🎙️ | **Speech-to-Text** for Arabic audio using Whisper (`faster-whisper`, GPU-accelerated) |
| ✂️ | **Smart chunking** so transcripts of any length fit the model's context window |
| 📝 | **Multilingual summarization** with `mT5_multilingual_XLSum` |
| 🔁 | **Hierarchical summarization**: summarize each chunk, then summarize the summaries |
| ☁️ | Runs entirely on a free **Kaggle GPU** notebook |

---

## 🧠 How It Works

```mermaid
flowchart LR
    A[🎥 Video] -->|yt-dlp| B[🔊 Audio .mp3]
    B -->|Whisper| C[📄 Full transcript]
    C -->|Chunking| D[📦 Chunks<br/>300 words each]
    D -->|mT5| E[📝 Chunk summaries]
    E -->|mT5 again| F[✅ Final summary]
```

### Why chunking?

Transformer models read a limited number of tokens at once (**512** for this mT5 model). Arabic words split into **more tokens** than English words, so a long transcript simply doesn't fit. Without chunking, the model silently cuts off the end of the text and information is lost.

<details>
<summary><b>Click to see the idea in code</b></summary>

```python
def chunk(text, size=300):
    words = text.split()
    return [" ".join(words[i:i+size]) for i in range(0, len(words), size)]
```

`range(0, len(words), size)` jumps `size` words at a time, so the loop adapts to any transcript length.

</details>

---

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| Language | Python |
| Speech-to-Text | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (Whisper `medium`) |
| Summarization | [`csebuetnlp/mT5_multilingual_XLSum`](https://huggingface.co/csebuetnlp/mT5_multilingual_XLSum) |
| Framework | Hugging Face Transformers, PyTorch |
| Audio download | yt-dlp |
| Environment | Kaggle Notebooks (GPU) |

> 💡 Both models are used **pre-trained**. This project focuses on building the pipeline around them, not on training.

---

## 🚀 Quick Start

### 1️⃣ Download the audio *(on your local machine)*

```bash
pip install yt-dlp
yt-dlp -x --audio-format mp3 "https://youtu.be/VIDEO_ID"
```

### 2️⃣ Upload to Kaggle

Upload the `.mp3` as a **Dataset**, add it to your notebook, and enable the **GPU**.

### 3️⃣ Install dependencies

```python
!pip install -q -U transformers sentencepiece faster-whisper
```

### 4️⃣ Transcribe

```python
from faster_whisper import WhisperModel
import glob

audio = glob.glob("/kaggle/input/*/*.mp3")[0]
wmodel = WhisperModel("medium", device="cuda", compute_type="float16")
segments, info = wmodel.transcribe(audio, language="ar", vad_filter=True)
text = " ".join(s.text.strip() for s in segments)
print(len(text.split()), "words")
```

### 5️⃣ Chunk and summarize

```python
from transformers import pipeline

summarizer = pipeline(
    "summarization",
    model="csebuetnlp/mT5_multilingual_XLSum",
    device=0,
)

def chunk(text, size=300):
    words = text.split()
    return [" ".join(words[i:i+size]) for i in range(0, len(words), size)]

chunks = chunk(text, size=300)

summaries = []
for c in chunks:
    s = summarizer(c, max_length=100, min_length=20,
                   truncation=True, no_repeat_ngram_size=2)[0]["summary_text"]
    summaries.append(s)

final = summarizer(" ".join(summaries), max_length=150, min_length=40,
                   truncation=True, no_repeat_ngram_size=2)[0]["summary_text"]
print(final)
```

---

## 🎛️ Tuning

| Parameter | What it does | Tip |
|---|---|---|
| `size` | Words per chunk | Use **300** for Arabic, up to 500 for English |
| `max_length` / `min_length` | Summary length bounds | Lower `max_length` for shorter summaries |
| `no_repeat_ngram_size` | Blocks repeated phrases | `2` works well |
| Whisper size | Accuracy vs. speed | `small` = faster, `medium` = better Arabic |

---

## 📊 Example

> 📸 *Add a screenshot of your notebook output here:*
>
> `![Demo](assets/demo.png)`

| Input | Output |
|---|---|
| Arabic video (~N minutes) | Short Arabic summary (a few sentences) |

---

## ⚠️ Known Issues

<details>
<summary><b>🚫 YouTube blocks cloud IPs (Kaggle, Colab, AWS...)</b></summary>

Requests from cloud providers are often rejected with *"Sign in to confirm you're not a bot"*, so `youtube-transcript-api` and `yt-dlp` may fail inside Kaggle.

**Workaround:** download the audio on your local machine, upload it as a Dataset, and run Whisper in the notebook.

</details>

<details>
<summary><b>💬 Videos with disabled captions</b></summary>

Caption-based tools can't help when subtitles are disabled. That's why this project transcribes the **audio itself** with Whisper.

</details>

<details>
<summary><b>🗣️ Spoken language vs. news text</b></summary>

The summarizer was trained on news articles (XL-Sum), so summaries of conversational speech can be less precise.

</details>

---

## 🔭 Roadmap

- [x] Audio → transcript with Whisper
- [x] Chunking + hierarchical summarization
- [ ] Fine-tune the summarizer on conversational data
- [ ] Web UI with Gradio / Streamlit
- [ ] Automatic language detection
- [ ] Evaluate summaries with ROUGE

---

## 🙏 Acknowledgements

- **TIPS Hindawi** training program
- [OpenAI Whisper](https://github.com/openai/whisper) and [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [Hugging Face](https://huggingface.co/) and the [XL-Sum](https://github.com/csebuetnlp/xl-sum) authors

---

<div align="center">

### 👤 Author

**MomenYousri**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/momenyousrix)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/MomenYousri)

⭐ *If you found this useful, consider giving the repo a star!*

</div>
