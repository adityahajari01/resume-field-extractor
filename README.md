# Resume Information Extractor

A small Python tool that reads a resume (plain text `.txt` or `.pdf`) and returns structured JSON:

- candidate **name**
- **email**
- **skills** (only from the resume's skills-type sections)
- **employment history** (title, company, start and end dates)
- **total years of experience**

An LLM (Groq, `openai/gpt-oss-120b`) reads the resume and extracts the fields.
Plain Python then validates them and **calculates the years of experience**, so
the arithmetic is exact and repeatable instead of being left to the model.

## How it works

```
.txt / .pdf ──► read text (pypdf for PDFs) ──► LLM extracts fields as strict JSON (Groq)
    ──► validate and clean (Pydantic) ──► calculate experience (Python) ──► JSON
```

Experience rules (in `main.py`, `calculate_total_experience`):

- Counted in whole months; the start and end month both count.
- Overlapping jobs are counted once.
- "Present" means the fixed reference month **2026-12**, so results do not change with the run date.
- Internships are **not** counted.
- Jobs with a missing or unclear date ("Summer 2019") are skipped, never guessed.
- A year alone counts as January (start) or December (end).

## Technologies

| Purpose | Library |
|---|---|
| LLM API | `groq` (model `openai/gpt-oss-120b`, strict JSON schema mode) |
| Validation | `pydantic` |
| PDF reading | `pypdf` |
| API key from `.env` | `python-dotenv` |
| Tests | `pytest` |

Python 3.11 was used.

## Project structure

```
resume-field-extractor/
├── main.py              # Extraction pipeline and command-line entry point
├── schema.py            # Pydantic models that validate and clean the LLM output
├── evaluate.py          # Scores the extractor against the hand-checked answers
├── data/
│   ├── resumes/         # 20 synthetic PDF resumes (resume_01.pdf ... resume_20.pdf)
│   └── ground_truth.json  # Hand-checked correct answers for every resume
├── tests/
│   └── test_extractor.py  # Unit tests (the Groq API is mocked, no key needed)
├── requirements.txt
├── pytest.ini           # Lets the tests import main.py and schema.py
├── .env.example         # Template for the API key
├── README.md
└── NOTES.md             # Decisions, evaluation results, failures, limitations
```

## Setup

**1. Create a virtual environment and install the dependencies**

Windows:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS / Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Add your Groq API key**

Get a free key at <https://console.groq.com/keys>. Copy the template:

```
copy .env.example .env        (Windows)
cp .env.example .env          (macOS / Linux)
```

Then open `.env` and replace the placeholder with your key:

```
GROQ_API_KEY=your_groq_api_key_here
```

The `.env` file is listed in `.gitignore`, so the key is never committed.

## Usage

### Extract one resume

```
python main.py data/resumes/resume_01.pdf
python main.py path/to/resume.txt
```

Output of the first command (a real run):

```json
{
  "name": "Priya Sharma",
  "email": "priya.sharma@gmail.com",
  "skills": [
    "Python",
    "SQL",
    "Tableau",
    "Excel",
    "Power BI"
  ],
  "employment_history": [
    {
      "title": "Senior Data Analyst",
      "company": "Accenture",
      "start_date": "2022-01",
      "end_date": "Present",
      "is_internship": false
    },
    {
      "title": "Data Analyst",
      "company": "Deloitte",
      "start_date": "2019-01",
      "end_date": "2021-12",
      "is_internship": false
    }
  ],
  "total_years_experience": 8.0
}
```

Plain-text files are read as UTF-8. Text-based PDFs are supported, including
two-column layouts, tables and Canva exports. Scanned (image-only) PDFs have no
text layer: the tool prints a warning and returns empty fields, because OCR is
out of scope.

### Run the evaluation

```
python evaluate.py
```

This is the one command that reproduces the evaluation numbers. It extracts
all 20 resumes in `data/resumes/` and compares them with
`data/ground_truth.json`. It prints the accuracy of each field, skills
precision / recall / F1, an overall score and up to 5 worst failures with an
explanation of each.

It makes 19 API calls (the blank resume is skipped) and takes a few minutes
on Groq's free tier, which allows about 8,000 tokens per minute; the client
waits and retries automatically when that limit is hit. The free tier also
allows about 100 requests per day per model.

The latest results are in [NOTES.md](NOTES.md).

### Run the tests

```
pytest
```

The tests replace the Groq API with fake replies, so they need no API key and
make no network calls. They cover reading .txt and PDF files, the experience
rules, data cleaning, invalid LLM replies and API errors.
