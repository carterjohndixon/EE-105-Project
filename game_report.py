"""
game_report.py - Shows the results of a game of Rock Paper Scissors

game_window.py collects each round the user plays in a Session, and presents them with:
    print_summary(session)  the summary printed in the terminal when the game ends
    save_pdf(session)       game_reports/<date>_<time>.pdf showing the model's prediction and picture of each
                            round (only with --report)

Only the contents inside the yellow box is what the model views, so that's what is saved and put into the pdf
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from pdf_report.helper_funcs import GESTURES, cover, round_card, summary_page

try:
    from fpdf import FPDF # Import neeed for --report, the game still works without fpdf2
except ImportError:
    FPDF = None

REPORT_DIR = Path(__file__).resolve().parent / "game_reports"

# Used to collect data from game_window.py during each round
@dataclass
class Round:
    number: int
    time: str
    predicted: str | None           # What the model predicts, either a gesture or None if it cannot
    top: str                        # The most likely class (same as predicted if the gesture is readable)
    confidence: float               # Probability of `top`, averaged over the round's pictures
    probs: dict[str, float]         # Map of each class to the model's probability for it
    computer: str | None = None     # Computer's move during the round
    result: str | None = None       # Result of who won for a round, is "user", "computer", "tie", or None if unreadable
    shown: str | None = None        # The gesture the user really showed (R / P / S key after the round)
    image: np.ndarray | None = None # Original picture the model used for its prediction (160 x 120)

    @property
    def readable(self) -> bool: 
        return self.predicted is not None

    @property
    def correct(self) -> bool | None:
        """True or False if the gesture the user said they showed matches the model's prediction"""
        return None if self.shown is None else self.predicted == self.shown

@dataclass
class Session:
    camera: str     # "board" or "webcam"
    model: str      # "mobilenet" or "cnn"
    start: datetime = field(default_factory=datetime.now)
    rounds: list[Round] = field(default_factory=list)

    @property
    def score(self) -> dict[str, int]:
        return {c: sum(r.result == c for r in self.rounds) for c in ("user", "computer", "tie")}

    @property
    def labeled(self) -> list[Round]:
        return [r for r in self.rounds if r.shown]

    @property
    def accuracy(self) -> float | None:
        return sum(r.correct for r in self.labeled) / len(self.labeled) if self.labeled else None



# Terminal Summary
def print_summary(session: Session) -> None:
    """
    Summary of each round printed to the terminal after the game, showing each round's prediction & confidence

    And the accuracy of the model predicting each gesture (R, P, S) on the rounds the user labeled
    """
    if not session.rounds:
        return
    print("\nRounds")
    print(f"{'#':>3}  {'predicted':<22}{'confidence':>10}  {'computer':<10}{'result':<10}you showed")

    for r in session.rounds:
        pred = r.predicted or f"unreadable (top: {r.top})"
        check = {True: "  (right)", False: "  (WRONG)", None: ""}[r.correct]
        print(f"{r.number:>3}  {pred:<22}{r.confidence:>10.0%}  {r.computer or '-':<10}"
              f"{r.result or '-':<10}{r.shown or '-'}{check}")
        
    labeled = session.labeled
    if labeled:
        right = sum(r.correct for r in labeled)
        print(f"\nModel accuracy on the {len(labeled)} rounds you labeled: {right}/{len(labeled)} "
              f"({session.accuracy:.0%})")
        for g in GESTURES:
            rs = [r for r in labeled if r.shown == g]
            if rs:
                ok = sum(r.correct for r in rs)
                wrong = ", ".join(sorted({r.predicted or "unreadable" for r in rs if not r.correct}))
                print(f"  {g:<9}{ok}/{len(rs)} right" + (f"   (mistaken for: {wrong})" if wrong else ""))

    else:
        print("\n(Press R / P / S after a round to record what you really showed and get the model's accuracy.)")

    print("\nAverage confidence per predicted gesture")
    for g in (*GESTURES, None):
        rs = [r for r in session.rounds if r.predicted == g]
        if rs:
            print(f"  {g or 'unreadable':<11}{np.mean([r.confidence for r in rs]):.0%}  "
                  f"({len(rs)} round{'s' if len(rs) != 1 else ''})")


# PDF Report
def save_pdf(session: Session, folder: Path = REPORT_DIR) -> Path | None:
    """Write the report and return its path (None if no rounds were played)"""
    if not session.rounds:
        return None
    if FPDF is None:
        raise RuntimeError("fpdf2 is not installed: pip install fpdf2")

    pdf = FPDF(format="A4")         # 210 x 297 mm, 10 mm margins by default
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_title("Rock Paper Scissors game report")

    cover(pdf, session)
    for r in session.rounds:
        round_card(pdf, r)
    summary_page(pdf, session)

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{session.start:%Y%m%d_%H%M%S}.pdf"
    pdf.output(str(path))
    return path