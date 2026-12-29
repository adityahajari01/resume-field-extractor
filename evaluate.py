"""Measure extraction accuracy against the hand-checked answers.

Usage:
    python evaluate.py
"""

import json
from pathlib import Path

from main import MODEL_NAME, REASONING_EFFORT, REFERENCE_MONTH, extract_resume, read_resume

DATA_FOLDER = Path(__file__).parent / "data"
EXPERIENCE_TOLERANCE_YEARS = 0.25  # Within 3 months of the true value counts as correct.
SCORE_NAMES = ["name", "email", "experience", "skills_precision", "skills_recall", "skills_f1", "overall"]


def normalize(text):
    """Lowercase and collapse spaces, so "  John  SMITH" equals "john smith"."""
    if text is None:
        return None
    return " ".join(text.lower().split())


def skill_scores(expected_skills, predicted_skills):
    """Return (precision, recall, f1) for two skill lists, ignoring case.

    precision: share of predicted skills that are correct.
    recall:    share of expected skills that were found.
    """
    expected = {normalize(skill) for skill in expected_skills}
    predicted = {normalize(skill) for skill in predicted_skills}
    correct = len(expected & predicted)

    # An empty list is perfect only when the other list is empty too.
    precision = correct / len(predicted) if predicted else float(not expected)
    recall = correct / len(expected) if expected else float(not predicted)
    if precision + recall == 0:
        return precision, recall, 0.0
    return precision, recall, 2 * precision * recall / (precision + recall)


def score_resume(truth, prediction):
    """Return a score from 0 to 1 for each field of one resume."""
    precision, recall, f1 = skill_scores(truth["skills"], prediction.skills)
    years_off = abs(truth["total_years_experience"] - prediction.total_years_experience)
    scores = {
        "name": float(normalize(truth["name"]) == normalize(prediction.name)),
        "email": float(normalize(truth["email"]) == normalize(prediction.email)),
        "experience": float(years_off <= EXPERIENCE_TOLERANCE_YEARS),
        "skills_precision": precision,
        "skills_recall": recall,
        "skills_f1": f1,
    }
    # The four fields count equally towards one overall score.
    scores["overall"] = (scores["name"] + scores["email"] + scores["experience"] + f1) / 4
    return scores


def describe_problems(truth, prediction, scores):
    """Return readable lines explaining what went wrong for one resume."""
    problems = []
    if not scores["name"]:
        problems.append(f"name: expected {truth['name']!r}, got {prediction.name!r}")
    if not scores["email"]:
        problems.append(f"email: expected {truth['email']!r}, got {prediction.email!r}")
    if not scores["experience"]:
        # The dates the model returned explain the difference.
        jobs = [f"{job.title} {job.start_date}->{job.end_date}"
                + (" (internship)" if job.is_internship else "")
                for job in prediction.employment_history]
        problems.append(f"experience: expected {truth['total_years_experience']} years, "
                        f"got {prediction.total_years_experience}; "
                        f"dates returned: {'; '.join(jobs) or 'no jobs'}")
    if scores["skills_f1"] < 1:
        expected = {normalize(skill) for skill in truth["skills"]}
        predicted = {normalize(skill) for skill in prediction.skills}
        problems.append(f"skills: F1 {scores['skills_f1']:.2f}; missed {sorted(expected - predicted)}, "
                        f"extra {sorted(predicted - expected)}")
    return problems


def evaluate_resume(file_name, truth):
    """Extract one resume and return its scores and a list of problems."""
    result = {"file": file_name, "notes": truth["notes"], "failed": False}
    try:
        prediction = extract_resume(read_resume(str(DATA_FOLDER / "resumes" / file_name)))
    except (OSError, RuntimeError, ValueError) as error:
        # A failed extraction (e.g. an API error) scores zero on every field.
        result.update(failed=True, scores=dict.fromkeys(SCORE_NAMES, 0.0),
                      problems=[f"extraction failed: {error}"])
        return result
    result["scores"] = score_resume(truth, prediction)
    result["problems"] = describe_problems(truth, prediction, result["scores"])
    return result


def print_summary(results):
    def average(score_name):
        return sum(result["scores"][score_name] for result in results) / len(results)

    print("\n=== Evaluation summary ===")
    print(f"Resumes evaluated:    {len(results)}")
    print(f"Extraction errors:    {sum(result['failed'] for result in results)}")
    print(f"Name accuracy:        {average('name'):.1%}")
    print(f"Email accuracy:       {average('email'):.1%}")
    print(f"Experience accuracy:  {average('experience'):.1%}  (within +/- {EXPERIENCE_TOLERANCE_YEARS} years)")
    print(f"Skills precision:     {average('skills_precision'):.1%}")
    print(f"Skills recall:        {average('skills_recall'):.1%}")
    print(f"Skills F1:            {average('skills_f1'):.1%}")
    print(f"Overall score:        {average('overall'):.1%}  (mean of name, email, experience, skills F1)")


def print_worst_failures(results, how_many=5):
    imperfect = [result for result in results if result["scores"]["overall"] < 1]
    worst = sorted(imperfect, key=lambda result: result["scores"]["overall"])[:how_many]

    print(f"\n=== {len(worst)} worst failures ===")
    if not worst:
        print("Every resume was extracted perfectly.")
    for rank, result in enumerate(worst, start=1):
        print(f"\n{rank}. {result['file']}  (overall score {result['scores']['overall']:.2f})")
        print(f"   about this resume: {result['notes']}")
        for problem in result["problems"]:
            print(f"   - {problem}")


def main():
    ground_truth = json.loads((DATA_FOLDER / "ground_truth.json").read_text(encoding="utf-8"))
    print(f"Model: {MODEL_NAME} | reasoning effort: {REASONING_EFFORT} | reference month: {REFERENCE_MONTH}")

    results = []
    for number, (file_name, truth) in enumerate(ground_truth.items(), start=1):
        result = evaluate_resume(file_name, truth)
        status = "ERROR" if result["failed"] else f"score {result['scores']['overall']:.2f}"
        print(f"[{number:2d}/{len(ground_truth)}] {file_name}  {status}")
        results.append(result)

    print_summary(results)
    print_worst_failures(results)


if __name__ == "__main__":
    main()
