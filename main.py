"""Extract structured information from a resume (.txt or .pdf).

Usage:
    python main.py path/to/resume.pdf
    python main.py path/to/resume.txt
"""

import os
import re
import sys

import groq
from dotenv import load_dotenv
from pydantic import ValidationError
from pypdf import PdfReader
from pypdf.errors import DependencyError, PdfReadError

from schema import PRESENT, ExtractedResume, ResumeResult

# Fixed settings so evaluation results are as reproducible as possible.
# The smaller "openai/gpt-oss-20b" also works, but on some resumes it gets
# stuck and returns nothing (see NOTES.md), so the 120b model is used.
MODEL_NAME = "openai/gpt-oss-120b"
TEMPERATURE = 0
SEED = 42
REASONING_EFFORT = "medium"
MAX_COMPLETION_TOKENS = 4096  # Includes the model's hidden reasoning tokens.
RETRY_TEMPERATURE = 0.3  # Used for one retry if the model gets stuck (see call_groq).

# "Present" is treated as this month, so results do not change with the run date.
REFERENCE_MONTH = "2026-12"

# The JSON structure the model must return. Groq's strict mode forces the
# output to match it. Strict mode requires every field to be listed as
# "required"; a missing value is expressed as null instead.
LLM_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": ["string", "null"]},
        "email": {"type": ["string", "null"]},
        "skills": {"type": "array", "items": {"type": "string"}},
        "employment_history": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": ["string", "null"]},
                    "company": {"type": ["string", "null"]},
                    "start_date": {"type": ["string", "null"]},
                    "end_date": {"type": ["string", "null"]},
                    "is_internship": {"type": "boolean"},
                },
                "required": ["title", "company", "start_date", "end_date", "is_internship"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["name", "email", "skills", "employment_history"],
    "additionalProperties": False,
}

PROMPT_TEMPLATE = """Extract information from the resume below and return it as JSON.

Rules:
- Use only information written in the resume. Never guess or invent anything.
- If something is not in the resume, use null (or an empty list for skills and employment_history).
- name: the candidate's full name only, without a job title or headline. If it is written as "LAST, FIRST", reorder it to "FIRST LAST".
- email: the candidate's email address. If it is written in a disguised form such as "name [at] domain [dot] com", rewrite it as a normal email address.
- skills: only the items listed in a skills-type section of the resume.
  - A skills-type section has a heading such as "Skills", "Technical Skills", "Key Skills", "Soft Skills", "Technologies", "Tools", "Tools & Technologies", "Tech Stack", "Programming Languages", "Frameworks", "Libraries", "Databases", "Platforms", "Software", "Cloud", "Core Competencies", "Areas of Expertise" or "Proficiencies". The heading can also start a line, as in "Tools: Figma, Adobe XD".
  - Do not take skills from anywhere else: not from the summary, job descriptions, projects, certifications, education, hobbies or interests. A "Technologies Used" line inside a job or project description is not a skills-type section.
  - If the resume has no skills-type section, use an empty list.
  - Do not include the headings or category labels themselves: from "Languages: Python, SQL" take only "Python" and "SQL".
  - Do not include spoken languages such as English or Hindi.
  - Soft skills (for example Communication or Leadership) count when they are listed in a skills-type section.
  - Write each skill as it appears.
- employment_history: one entry per job, including internships. Do not include education, personal projects or volunteer work.
  - start_date and end_date: use the format "YYYY-MM". If only the year is given, use "YYYY".
  - If the job is current (for example "Present", "Current", "Now", "to date"), set end_date to "Present".
  - If a date is missing or unclear, use null. A season such as "Summer 2019" or "Fall 2019" is unclear: use null, not the year alone.
  - is_internship: true only if the role is an internship, otherwise false.

Resume:
<resume>
{resume_text}
</resume>"""


def read_resume(path):
    """Return the text of a resume given as a .txt or .pdf file.

    A scanned PDF (pages that are only images) has no text layer, so it
    returns an empty string; reading those would need OCR.
    """
    if path.lower().endswith(".txt"):
        # "utf-8-sig" also accepts files saved by Notepad with a byte-order
        # mark; errors="replace" keeps an unusual character from crashing.
        with open(path, encoding="utf-8-sig", errors="replace") as file:
            return file.read()
    if not path.lower().endswith(".pdf"):
        raise ValueError(f"Unsupported file type: {path}. Please provide a .txt or .pdf file.")

    try:
        pages = PdfReader(path).pages
        text = "\n".join(read_page(page) for page in pages)
    except (PdfReadError, DependencyError) as error:
        # PdfReadError: a broken or password-protected file.
        # DependencyError: an encryption type pypdf cannot open on its own.
        raise ValueError(f"Could not read PDF {path}: {error}") from error

    # Layout mode pads lines with many spaces to keep columns aligned.
    # Shorten those runs to two spaces: still a visible gap, but fewer tokens.
    return re.sub(r" {3,}", "  ", text)


def read_page(page):
    """Return the text of one PDF page."""
    # "layout" mode keeps separate lines on the page as separate lines.
    # The default mode can glue them: a name "SHARMA" above the headline
    # "AI Engineer" can come out as "SHARMAAI Engineer".
    text = page.extract_text(extraction_mode="layout")
    if not text.strip():
        # Layout mode misses text placed inside an embedded block (a "Form
        # XObject"), which is how Canva builds its PDFs. The default mode
        # does read that text, so use it when layout mode finds nothing.
        text = page.extract_text()
    return text


def call_groq(prompt):
    """Send the prompt to Groq and return the model's raw text reply."""
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to the .env file.")

    # The client retries connection errors and rate limits, waiting between
    # tries. The free tier allows ~8,000 tokens per minute, so allow 5 retries.
    client = groq.Groq(api_key=api_key, max_retries=5)
    try:
        content = send_request(client, prompt, TEMPERATURE)
    except RuntimeError as error:
        if "json_validate_failed" not in str(error):
            raise
        # On some resumes the model's hidden reasoning repeats the same
        # sentence until it runs out of tokens, so it writes no JSON at all
        # and Groq reports "json_validate_failed". A little randomness breaks
        # the loop, so try once more with a slightly higher temperature.
        content = send_request(client, prompt, RETRY_TEMPERATURE)

    if not content:
        raise ValueError("Groq returned an empty response.")
    return content


def send_request(client, prompt, temperature):
    """Send one request to Groq and return the text of the reply."""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            seed=SEED,
            reasoning_effort=REASONING_EFFORT,
            include_reasoning=False,
            max_completion_tokens=MAX_COMPLETION_TOKENS,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "resume",
                    "strict": True,
                    "schema": LLM_OUTPUT_SCHEMA,
                },
            },
        )
    except groq.APIError as error:
        raise RuntimeError(f"Groq API request failed: {error}") from error
    return response.choices[0].message.content


def parse_llm_response(raw_text):
    """Turn the model's raw text into a validated ExtractedResume.

    Raises ValueError if the text is not JSON or does not match the schema.
    """
    try:
        return ExtractedResume.model_validate_json(raw_text)
    except ValidationError as error:
        raise ValueError(f"LLM response is not valid resume JSON: {error}") from error


def month_number(month_text):
    """Turn "YYYY-MM" into one number, so that next month is always +1.

    Example: "2020-12" -> 24251 and "2021-01" -> 24252.
    """
    year, month = month_text.split("-")
    return int(year) * 12 + int(month) - 1


def calculate_total_experience(jobs, reference_month=REFERENCE_MONTH):
    """Return total years of experience, rounded to one decimal place.

    Every month worked goes into a set, so overlapping jobs count only once.
    Both the start and end month count (2020-01 to 2020-12 is 12 months).
    """
    last_month = month_number(reference_month)
    months_worked = set()
    for job in jobs:
        if job.is_internship or job.start_date is None or job.end_date is None:
            continue  # Internships and jobs with unknown dates are not counted.
        start = month_number(job.start_date)
        end = last_month if job.end_date == PRESENT else month_number(job.end_date)
        end = min(end, last_month)  # Never count months after the reference month.
        months_worked.update(range(start, end + 1))  # Empty if end is before start.
    return round(len(months_worked) / 12, 1)


def extract_resume(resume_text):
    """Run the full pipeline on resume text and return a ResumeResult."""
    if not resume_text.strip():
        return ResumeResult()  # Empty resume: nothing to extract, no API call.

    raw_text = call_groq(PROMPT_TEMPLATE.format(resume_text=resume_text))
    extracted = parse_llm_response(raw_text)
    total_years = calculate_total_experience(extracted.employment_history)
    return ResumeResult(**extracted.model_dump(), total_years_experience=total_years)


def main():
    if len(sys.argv) != 2:
        print("Usage: python main.py path/to/resume.pdf  (or a .txt file)")
        sys.exit(1)

    try:
        text = read_resume(sys.argv[1])
        if not text.strip():
            print(
                "Warning: no text found in this resume. If it is a scanned PDF, "
                "it needs OCR, which this tool does not support.",
                file=sys.stderr,
            )
        result = extract_resume(text)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
