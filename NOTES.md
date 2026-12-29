# Notes

## Approach: an LLM for reading, Python for the rules

Resumes have no fixed format. The same fact can be written in many ways:

- dates such as `03/2015`, `Jan '22`, `2019.04`, `Nov. 2016 →`, `since jan 2024`, `ongoing`
- names written as `FERNANDES, CLARA` or with a headline (`Ananya Iyer — UI/UX Designer`)
- skills in lists, tables, sidebars or `Tools:` lines
- layouts with two columns, tables or timelines

Regular expressions or keyword rules would need a new rule for each variation
and would still break on the next resume. A classical model would need
labelled training data that does not exist here. An LLM reads the text the way
a person does, so it handles these variations without extra code. I used the
Groq API (`openai/gpt-oss-120b`) because it is free, fast and supports a strict
JSON schema.

The LLM is **not** trusted with everything, though:

1. `read_resume` reads a `.txt` file as it is, or extracts the text of a PDF with pypdf.
2. The LLM extracts only what is written: name, email, skills, and every job with its dates.
3. Pydantic (`schema.py`) validates and cleans that output.
4. Plain Python calculates the total years of experience.

## Decision 1: the LLM extracts dates, Python calculates experience

The model returns each job with its start and end month. Python then counts
the months: overlapping jobs count once, internships and jobs with unclear
dates are skipped, and "Present" is a fixed reference month (2026-12).

**Rejected:** asking the LLM for `total_years_experience` directly. LLMs are
unreliable at date arithmetic, especially with overlapping jobs. A single
number gives no way to see why it is wrong, while dates can be checked one by
one. The Python calculation is exact, repeatable and covered by unit tests.

## Decision 2: strict JSON schema plus Pydantic validation

The request uses Groq's strict `json_schema` mode, so the reply always has the
expected fields and types. Pydantic then cleans the values:

- an email that is not a real address becomes `null`, and emails are lowercased
- a date that is not `YYYY-MM` or a year becomes `null`, so it is never guessed
- skills are trimmed and de-duplicated, and web links or emails are removed

**Rejected:**

- Plain JSON mode or free text parsed with regular expressions: the reply can
  miss fields or use the wrong types, and every caller must handle that.
- Letting the LLM do the cleaning: it is not deterministic. Simple rules such
  as "lowercase the email" belong in code, where a test can check them.

## Other choices

- **Internships are excluded** from total experience, and **year-only dates**
  count as January (start) or December (end).
- **Skills come only from skills-type sections** ("Skills", "Technologies",
  "Tools", "Tech Stack", "Areas of Expertise" and similar headings). Tools
  named only in the summary, job descriptions, projects, certifications or a
  "Technologies Used" line are not included, and neither are spoken languages.
- **PDF reading:** pypdf's `layout` mode keeps lines apart (the default mode
  glued a name and the headline below it into one word). Canva PDFs store
  their text in a way layout mode cannot read, so the default mode is used for
  any page where layout mode finds nothing.
- **Fixed settings:** temperature 0 and seed 42. If the model gets stuck and
  returns nothing, the request is retried once at temperature 0.3.

## Dataset: how it was made

- **20 synthetic PDF resumes** in `data/resumes/`, created for this project
  and converted to PDF with a small Python script (`fpdf2`). Each one is built
  around specific traps:
  - resume_01–13 are one-column resumes with traps such as no name, no email, a blank page, a disguised email, `LAST, FIRST`, four
    date formats in one resume, seasons as dates, a job with only a duration,
    a single lowercase paragraph.
  - resume_14–20 were drawn with exact positions to get harder layouts:
    two-column sidebar, tables, a timeline, two pages, plus a referee's and a
    recruiter's email that must be ignored, a nickname, nested roles, a hidden
    internship, a career break and a volunteer job.
  - The set started with 30 resumes. It was cut to 20 by removing resumes that
    tested the same thing as another one; the few variations that existed only
    in a removed resume were moved into the hard resumes (mixed-case email,
    "Current", `Jan '22 – now`, a `+tag` email, a certifications section).
- **Correct answers** (`data/ground_truth.json`) were written together with the
  resumes, following the rules above, never with the extraction model. Each one
  has a note explaining its traps and the month count. They were checked three
  ways: a separate script recounted the months, a script confirmed that every
  name, email and skill appears in the PDF text, and I reviewed every answer by
  hand.

## Evaluation method

`python evaluate.py` extracts every resume and compares it with the answers:

- name and email: exact match after lowercasing and collapsing spaces
- experience: correct if within ±0.25 years (3 months)
- skills: precision, recall and F1 on the set of skills, ignoring case
- overall: the mean of name, email, experience and skills F1

## Evaluation results

Final version:

| Field | `gpt-oss-120b` (used) | `gpt-oss-20b` |
|---|---|---|
| Extraction errors | 0 of 20 | 0 of 20 |
| Name accuracy | 100% | 100% |
| Email accuracy | 100% | 100% |
| Experience accuracy (±0.25 years) | 100% | 100% |
| Skills precision / recall / F1 | 100% / 100% / 100% | 100% / 100% / 100% |
| **Overall** | **100%** | **100%** |

**Read these numbers with care.** The resumes are clean and synthetic, and
the prompt was improved after seeing failures on them. 100% shows that the
rules work on the cases I thought of, not how accurate the tool is on real
resumes. See "What is wrong or unfinished".

## A change that did not help: switching to the larger model

I started with `openai/gpt-oss-20b`, the smaller and faster model. During testing on a real resume (not
in the dataset), 20b failed: its hidden reasoning repeated the same sentence
until it used all 4,096 output tokens, so it wrote no answer and Groq returned
`json_validate_failed`. Attempts to fix this on 20b:

| Attempt on that real resume | Result |
|---|---|
| Remove 11 invisible control characters from the PDF text | still stuck (1 of 1 runs) |
| Raise `max_completion_tokens` to 8,192 | still stuck |
| Reasoning effort `low` | no longer stuck (3 of 3 runs), but the name was misread in all 3 |
| Retry at temperature 0.3 | stuck in 1 of 3 tries |
| Switch to `openai/gpt-oss-120b` | correct |

So I switched to 120b and measured whether it also helped on the dataset.
Same code and prompt, both on 2026-12-29:

| Dataset | `gpt-oss-20b` overall | `gpt-oss-120b` overall |
|---|---|---|
| Earlier version, 30 resumes | 100% | 99.7% (missed one skills line in resume_04) |
| Final version, 20 resumes | 100% | 100% |

**It did not help:** on the dataset, 120b was never better than 20b, and once
slightly worse. I kept 120b only because of the real resume. That gain rests
on a single resume, and the dataset cannot show it, which is a weakness of the
dataset (see below).

## A change that did help: two prompt rules

Run earlier with `gpt-oss-20b`, on the first 23 resumes of the earlier 30, and
under an older rule that took skills from anywhere in the resume. The resume
numbers below are the current file names.

| Prompt | Name | Email | Experience | Skills F1 | Overall |
|---|---|---|---|---|---|
| Baseline | 91.3% | 100% | 95.7% | 100% | 96.7% |
| Two new rules (2 runs) | 100% | 100% | 100% | 100% | 100% |

The new rules: the name must not include a headline and `LAST, FIRST` is
reordered, and a season such as "Fall 2019" is an unclear date (null) instead
of the year alone. They were written after seeing the failures, so the gain is
partly fitted to these resumes.

## The 5 worst failures

The final run had no failures, so these are the real failures seen during
development. Each one says where it came from.

1. **A real Canva resume was read as empty** (manual testing). pypdf's layout
   mode found 0 characters on both pages, because Canva puts all text inside
   an embedded block. The tool returned empty fields **without any error**,
   which is the worst kind of failure. **Fix:** fall back to pypdf's default
   mode for pages where layout mode finds nothing (3,799 characters read).
2. **20b got stuck and returned nothing** (manual testing, a real resume). Its
   reasoning repeated one sentence until the token limit. See the experiment
   above. **Fix:** switch to 120b, with one retry at temperature 0.3 as a
   safety net. The retry alone is not reliable.
3. **resume_09 experience: 8.0 years instead of 5.4** (20b, baseline prompt,
   both runs). "Fall 2019 – Spring 2021" became 2019-01 to 2021-12: the model
   invented months that are not in the resume. **Fix:** the prompt now says
   that seasons are unclear dates and must be null.
4. **resume_04 skills: F1 0.67** (120b, 30-resume run). Under "SOFTWARE" the
   resume has a second line, "Areas of expertise: GST, Income Tax, Statutory
   Audit", and the model skipped it although "Areas of Expertise" is named in
   the prompt. In the final run the same resume was correct with the same
   settings. **Not fixed:** the result varies between runs.
5. **Names: resume_08 returned as "FERNANDES, CLARA", and resume_02 as "Ananya
   Iyer — UI/UX Designer"** (20b, baseline prompt). resume_02 was correct in
   run 1 and wrong in run 2 with the same settings. **Fix:** the name rules in
   the prompt.

Also seen in manual testing and fixed: in a Canva resume, a GitHub/LinkedIn
link was read in the middle of the skills list and returned as a skill.
`schema.py` now drops skills that look like links or email addresses.

## What is wrong or unfinished

**The evaluation set is too easy to be informative.** Both models score 100%
on it, so it cannot tell a good change from a bad one: every real problem
listed above (the empty Canva resume, the stuck model, the link returned as a
skill) came from one real resume, not from the dataset. The 100% is an upper
bound, not a measurement of real-world accuracy.

Also unfinished:

- **Results vary between runs** even at temperature 0 with a fixed seed
  (failures 4 and 5). Each configuration was run only once or twice, so the
  size of this variation is not measured.
- **Scanned (image-only) PDFs** would need OCR. The tool prints a warning and
  returns empty fields.
- The path for PDFs with an encryption type pypdf cannot open without an extra
  package has no test.

## With another day

Build a second test set of 20–30 **real, anonymized resumes** in the formats
people actually send (Canva, Word exports, LinkedIn PDFs, two-page CVs, plain
text), with hand-written answers. Then run each evaluation 3 times and report
the mean and the spread. That would measure real-world accuracy and run-to-run
variation, and give a fair comparison of 20b and 120b, which the current
synthetic set cannot.
