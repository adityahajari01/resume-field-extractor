"""Unit tests for the resume extractor.

The Groq API is never called: tests replace it with fake replies.
Run with:  pytest
"""

import json
from pathlib import Path
from types import SimpleNamespace

import groq
import httpx
import pytest
from pypdf import PdfWriter

import main
from main import calculate_total_experience, extract_resume, read_resume
from schema import ExtractedResume, Job

REFERENCE = "2026-12"
RESUME_FOLDER = Path(__file__).parent.parent / "data" / "resumes"
SAMPLE_PDF = str(RESUME_FOLDER / "resume_01.pdf")
RIGHT_ALIGNED_DATES_PDF = str(RESUME_FOLDER / "resume_02.pdf")


def use_fake_llm(monkeypatch, reply):
    """Make extract_resume get `reply` instead of calling Groq.

    Returns a list that collects every prompt that would have been sent.
    """
    prompts_sent = []

    def fake_call_groq(prompt):
        prompts_sent.append(prompt)
        return reply if isinstance(reply, str) else json.dumps(reply)

    monkeypatch.setattr(main, "call_groq", fake_call_groq)
    return prompts_sent


def use_fake_groq_client(monkeypatch, create_function):
    """Replace the Groq client, so call_groq sends its request to `create_function`."""
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_function)))
    monkeypatch.setattr(groq, "Groq", lambda **client_settings: fake_client)
    monkeypatch.setattr(main, "load_dotenv", lambda: None)  # Do not read the real .env
    monkeypatch.setenv("GROQ_API_KEY", "test-key")


def fake_api_response(content):
    """An object shaped like a Groq chat completion response."""
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


# --- Reading PDF files -----------------------------------------------------


def test_reads_text_from_pdf_resume():
    lines = [line.strip() for line in read_resume(SAMPLE_PDF).splitlines()]
    assert "Priya Sharma" in lines  # The name stays on its own line
    assert any("priya.sharma@gmail.com" in line for line in lines)
    assert any("January 2022 - Present" in line for line in lines)


def test_padding_spaces_are_shortened():
    # In this PDF the dates are right-aligned, far away from the job title.
    text = read_resume(RIGHT_ALIGNED_DATES_PDF)
    assert "Freelance Web Designer (Self-employed)  January 2019 – Present" in text


def test_empty_resume_returns_empty_result_without_calling_api(monkeypatch, tmp_path):
    blank_pdf = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    writer.write(blank_pdf)
    prompts_sent = use_fake_llm(monkeypatch, {"name": "Should not be used"})

    result = extract_resume(read_resume(str(blank_pdf)))

    assert prompts_sent == []  # The API was not called
    assert result.name is None and result.email is None
    assert result.skills == [] and result.employment_history == []
    assert result.total_years_experience == 0.0


def test_corrupt_pdf_raises_value_error(tmp_path):
    broken_pdf = tmp_path / "broken.pdf"
    broken_pdf.write_bytes(b"this is not really a pdf")
    with pytest.raises(ValueError, match="Could not read PDF"):
        read_resume(str(broken_pdf))


class CanvaStylePage:
    """A fake PDF page whose text only the default mode can read, as in Canva PDFs."""

    def extract_text(self, extraction_mode="plain"):
        return "" if extraction_mode == "layout" else "Jane Doe\njane@example.com"


def test_page_falls_back_to_default_mode_when_layout_finds_no_text(monkeypatch):
    monkeypatch.setattr(main, "PdfReader", lambda path: SimpleNamespace(pages=[CanvaStylePage()]))
    assert read_resume("canva.pdf") == "Jane Doe\njane@example.com"


def test_password_protected_pdf_raises_value_error(tmp_path):
    locked_pdf = tmp_path / "locked.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    writer.encrypt(user_password="secret", algorithm="RC4-128")
    writer.write(locked_pdf)
    with pytest.raises(ValueError, match="Could not read PDF"):
        read_resume(str(locked_pdf))


def test_main_warns_when_pdf_has_no_text(monkeypatch, tmp_path, capsys):
    blank_pdf = tmp_path / "scanned.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    writer.write(blank_pdf)
    monkeypatch.setattr("sys.argv", ["main.py", str(blank_pdf)])

    main.main()

    assert "no text found" in capsys.readouterr().err


def test_reads_plain_text_resume(tmp_path):
    text_resume = tmp_path / "resume.txt"
    text_resume.write_text("Jane Doe\njane@example.com\nPython, SQL", encoding="utf-8")
    assert read_resume(str(text_resume)) == "Jane Doe\njane@example.com\nPython, SQL"


def test_plain_text_resume_saved_with_byte_order_mark(tmp_path):
    # Windows Notepad can add an invisible mark at the start of the file.
    text_resume = tmp_path / "notepad.txt"
    text_resume.write_text("Jane Doe", encoding="utf-8-sig")
    assert read_resume(str(text_resume)) == "Jane Doe"


def test_other_file_types_are_rejected():
    with pytest.raises(ValueError, match="Unsupported file type"):
        read_resume("resume.docx")


# --- Extraction ------------------------------------------------------------


def test_extracts_all_fields_from_sample_resume(monkeypatch):
    prompts_sent = use_fake_llm(monkeypatch, {
        "name": "Rahul Verma",
        "email": "Rahul.Verma@Gmail.com",
        "skills": ["Python", "Docker", "python"],
        "employment_history": [
            {"title": "Engineer", "company": "Flipkart", "start_date": "2021-03",
             "end_date": "Present", "is_internship": False},
            {"title": "Developer", "company": "Infosys", "start_date": "2018-07",
             "end_date": "2021-04", "is_internship": False},
        ],
    })

    result = extract_resume("RESUME TEXT OF RAHUL")

    assert "RESUME TEXT OF RAHUL" in prompts_sent[0]  # The resume was put into the prompt
    assert result.name == "Rahul Verma"
    assert result.email == "rahul.verma@gmail.com"
    assert result.skills == ["Python", "Docker"]  # Duplicate "python" removed
    assert result.employment_history[0].company == "Flipkart"
    # 2018-07 to 2026-12 = 102 months (the 2021-03/04 overlap is counted once)
    assert result.total_years_experience == 8.5


def test_missing_name_and_email_become_none(monkeypatch):
    use_fake_llm(monkeypatch, {"name": None, "email": "not provided", "skills": ["SQL"], "employment_history": []})

    result = extract_resume("A resume without contact details")

    assert result.name is None
    assert result.email is None  # "not provided" is not a real email address
    assert result.skills == ["SQL"]


def test_missing_or_unclear_dates_are_not_counted(monkeypatch):
    use_fake_llm(monkeypatch, {
        "name": "A", "email": None, "skills": [],
        "employment_history": [
            {"title": "No dates", "company": None, "start_date": None, "end_date": None, "is_internship": False},
            {"title": "Season", "company": None, "start_date": "Summer 2019", "end_date": "2020-05",
             "is_internship": False},
            {"title": "No end", "company": None, "start_date": "2022-01", "end_date": None, "is_internship": False},
        ],
    })

    result = extract_resume("resume text")

    assert result.employment_history[1].start_date is None  # An unclear date is not guessed
    assert result.total_years_experience == 0.0


@pytest.mark.parametrize("link", [
    "github.com/janedoe In/jane-doe",  # A contact link read inside a Canva skills list
    "linkedin.com/in/jane-doe",
    "https://janedoe.dev",
    "www.janedoe.com",
    "jane.doe@gmail.com",
])
def test_links_and_emails_are_removed_from_skills(link):
    assert ExtractedResume(skills=["Python", link, "SQL"]).skills == ["Python", "SQL"]


def test_skills_with_dots_and_slashes_are_kept():
    skills = ["Node.js", "ASP.NET", ".NET Core", "A/B Testing", "CI/CD", "TCP/IP", "C#"]
    assert ExtractedResume(skills=skills).skills == skills


# --- Experience calculation ------------------------------------------------


@pytest.mark.parametrize("end_value", ["Present", "present", "Current"])
def test_current_job_counts_until_reference_month(end_value):
    job = Job(start_date="2026-01", end_date=end_value)
    assert calculate_total_experience([job], reference_month=REFERENCE) == 1.0


def test_overlapping_jobs_are_not_double_counted():
    jobs = [
        Job(start_date="2020-01", end_date="2021-06"),  # 18 months
        Job(start_date="2021-01", end_date="2021-12"),  # 12 months, 6 of them overlap
        Job(start_date="2020-03", end_date="2020-09"),  # Lies inside the first job
    ]
    # 2020-01 to 2021-12 = 24 unique months
    assert calculate_total_experience(jobs, reference_month=REFERENCE) == 2.0


def test_start_and_end_month_are_both_counted():
    job = Job(start_date="2020-01", end_date="2020-12")
    assert calculate_total_experience([job], reference_month=REFERENCE) == 1.0


def test_internships_are_excluded():
    jobs = [
        Job(start_date="2019-06", end_date="2019-08", is_internship=True),
        Job(start_date="2020-01", end_date="2020-06"),
    ]
    assert calculate_total_experience(jobs, reference_month=REFERENCE) == 0.5


def test_year_only_dates_cover_january_to_december():
    job = Job(start_date="2018", end_date="2019")
    assert (job.start_date, job.end_date) == ("2018-01", "2019-12")
    assert calculate_total_experience([job], reference_month=REFERENCE) == 2.0


def test_months_after_reference_month_are_not_counted():
    job = Job(start_date="2026-07", end_date="2027-06")
    assert calculate_total_experience([job], reference_month=REFERENCE) == 0.5


def test_end_before_start_counts_nothing():
    job = Job(start_date="2021-06", end_date="2020-01")
    assert calculate_total_experience([job], reference_month=REFERENCE) == 0.0


# --- Invalid LLM responses and API errors ---------------------------------


@pytest.mark.parametrize("bad_reply", [
    "Sorry, I cannot help.",                # Not JSON at all
    '{"name": "A", "skills": ["Python"]',   # Cut off: missing the closing brace
    '["a list instead of an object"]',      # Wrong structure
    '{"employment_history": "none"}',       # Wrong type for a list field
])
def test_invalid_llm_response_raises_value_error(monkeypatch, bad_reply):
    use_fake_llm(monkeypatch, bad_reply)
    with pytest.raises(ValueError, match="not valid resume JSON"):
        extract_resume("resume text")


def test_missing_api_key_raises_clear_error(monkeypatch):
    monkeypatch.setattr(main, "load_dotenv", lambda: None)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        main.call_groq("prompt")


def test_api_error_becomes_runtime_error(monkeypatch):
    def raise_connection_error(**request_settings):
        raise groq.APIConnectionError(request=httpx.Request("POST", "https://api.groq.com"))

    use_fake_groq_client(monkeypatch, raise_connection_error)
    with pytest.raises(RuntimeError, match="Groq API request failed"):
        main.call_groq("prompt")


def bad_request_error(message):
    """A 400 error shaped like the one Groq's client raises."""
    request = httpx.Request("POST", "https://api.groq.com")
    return groq.BadRequestError(message, response=httpx.Response(400, request=request), body=None)


STUCK_MODEL_ERROR = "Error code: 400 - {'error': {'code': 'json_validate_failed', 'failed_generation': ''}}"


def test_stuck_model_is_retried_once_with_higher_temperature(monkeypatch):
    temperatures = []

    def stuck_first_time(**request_settings):
        temperatures.append(request_settings["temperature"])
        if len(temperatures) == 1:
            raise bad_request_error(STUCK_MODEL_ERROR)
        return fake_api_response('{"name": "A"}')

    use_fake_groq_client(monkeypatch, stuck_first_time)

    assert main.call_groq("prompt") == '{"name": "A"}'
    assert temperatures == [0, 0.3]


def test_stuck_model_is_retried_only_once(monkeypatch):
    temperatures = []

    def always_stuck(**request_settings):
        temperatures.append(request_settings["temperature"])
        raise bad_request_error(STUCK_MODEL_ERROR)

    use_fake_groq_client(monkeypatch, always_stuck)
    with pytest.raises(RuntimeError, match="json_validate_failed"):
        main.call_groq("prompt")
    assert temperatures == [0, 0.3]


def test_other_bad_requests_are_not_retried(monkeypatch):
    calls = []

    def bad_request(**request_settings):
        calls.append(request_settings)
        raise bad_request_error("Error code: 400 - model not found")

    use_fake_groq_client(monkeypatch, bad_request)
    with pytest.raises(RuntimeError, match="model not found"):
        main.call_groq("prompt")
    assert len(calls) == 1


def test_empty_api_reply_raises_value_error(monkeypatch):
    use_fake_groq_client(monkeypatch, lambda **request_settings: fake_api_response(""))
    with pytest.raises(ValueError, match="empty response"):
        main.call_groq("prompt")


def test_call_groq_sends_fixed_settings(monkeypatch):
    sent = {}

    def record_request(**request_settings):
        sent.update(request_settings)
        return fake_api_response('{"name": "A"}')

    use_fake_groq_client(monkeypatch, record_request)

    assert main.call_groq("my prompt") == '{"name": "A"}'
    assert sent["model"] == "openai/gpt-oss-120b"
    assert sent["temperature"] == 0
    assert sent["messages"][0]["content"] == "my prompt"
    assert sent["response_format"]["json_schema"]["strict"] is True
