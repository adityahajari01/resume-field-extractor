"""Pydantic models that validate the data extracted from a resume."""

import re
from typing import Optional

from pydantic import BaseModel, field_validator

PRESENT = "Present"


def clean(text):
    """Strip spaces. An empty string becomes None."""
    if text is None:
        return None
    return text.strip() or None


def looks_like_link(text):
    """True for a web link or email address, such as "github.com/jane" or "jane@mail.com".

    In some PDFs (for example made in Canva) a contact link is read in the
    middle of the skills list, so the model may copy it as a skill.
    Skills with a dot or slash, like "Node.js" or "A/B Testing", are kept.
    """
    return re.search(r"https?://|www\.|@|\.(com|in|io|org|dev|co)/", text, re.IGNORECASE) is not None


def to_month(date, month_if_year_only):
    """Return a date as "YYYY-MM", or None if it is missing or unclear.

    "2021-03" stays the same, a year alone ("2021") gets month_if_year_only,
    and anything else (e.g. "Summer 2019") becomes None: we never guess.
    """
    date = clean(date)
    if date is None:
        return None
    if re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", date):
        return date
    if re.fullmatch(r"\d{4}", date):
        return f"{date}-{month_if_year_only}"
    return None


class Job(BaseModel):
    title: Optional[str] = None
    company: Optional[str] = None
    start_date: Optional[str] = None  # "YYYY-MM"
    end_date: Optional[str] = None  # "YYYY-MM" or "Present"
    is_internship: bool = False

    @field_validator("start_date")
    @classmethod
    def check_start_date(cls, date):
        return to_month(date, month_if_year_only="01")  # "2018" -> "2018-01"

    @field_validator("end_date")
    @classmethod
    def check_end_date(cls, date):
        if clean(date) and date.strip().lower() in ("present", "current"):
            return PRESENT
        return to_month(date, month_if_year_only="12")  # "2018" -> "2018-12"


class ExtractedResume(BaseModel):
    """The fields the LLM must return."""

    name: Optional[str] = None
    email: Optional[str] = None
    skills: list[str] = []
    employment_history: list[Job] = []

    @field_validator("name")
    @classmethod
    def check_name(cls, name):
        return clean(name)

    @field_validator("email")
    @classmethod
    def check_email(cls, email):
        email = clean(email)
        if email is None or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            return None  # Missing, or not a real email address.
        return email.lower()

    @field_validator("skills")
    @classmethod
    def clean_skills(cls, skills):
        """Strip spaces, drop links and emails, and remove duplicates."""
        unique_skills = []
        for skill in skills:
            skill = skill.strip()
            already_added = skill.lower() in [s.lower() for s in unique_skills]
            if skill and not already_added and not looks_like_link(skill):
                unique_skills.append(skill)
        return unique_skills


class ResumeResult(ExtractedResume):
    """The final output: the LLM's fields plus experience calculated in Python."""

    total_years_experience: float = 0.0
