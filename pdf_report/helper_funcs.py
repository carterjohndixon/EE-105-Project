"""
pdf_report/helper_funcs.py - Drawing functions for the game report PDF (used by game_report.save_pdf)

Positions and sizes are in mm on an A4 page (210 x 297). The built-in Helvetica font only has Latin-1
characters: no emoji or long dashes in any text.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING: # No circular import with game_report.py
    from game_report import Round, Session

GESTURES = ("rock", "paper", "scissors")
CLASSES = ("rock", "paper", "scissors", "none")
CROP = 0.8 # The center image the model sees to put into the pdf
RESULT_TEXT = {"user": "you win", "computer": "computer wins", "tie": "tie"}

# colors in RGB
INK, MUTED, LIGHT = (31, 41, 52), (110, 120, 130), (228, 231, 235)
GREEN, RED, BLUE, ORANGE = (46, 125, 50), (198, 40, 40), (29, 78, 216), (230, 81, 0)
WHITE = (255, 255, 255)

# sizes in mm
CARD_H = 50     # mm per round card (including the gap below each card)
PIC = 42        # mm, picture size
BAR_W = 30      # mm, full length of the probability bar

def crop_box(img: np.ndarray , crop: float = CROP) -> Image.Image:
    """Crops the image to show what the model sees which is what's inside the yellow box"""
    h,w = img.shape
    s = int(round(min(h,w) * crop))
    y0, x0 = (h - s) // 2, (w - s) // 2
    return Image.fromarray(img[y0:y0 + s, x0:x0 + s])

def text(pdf, x, y, txt, size=10, style="", color=INK, w=0, h=5.5, align="L", fill=None, border=0):
    """One line of text at (x,y). w=0 means up to the right margin."""
    pdf.set_font("Helvetica", style, size)
    pdf.set_text_color(*color)
    if fill is not None:
        pdf.set_fill_color(*fill)
    pdf.set_xy(x, y)
    pdf.cell(w, h, txt, border=border, align=align, fill=fill is not None)

def divider(pdf, y):
    pdf.set_draw_color(*LIGHT)
    pdf.set_line_width(0.3)
    pdf.line(pdf.l_margin, y, pdf.w - pdf.r_margin, y)

def cover(pdf, session: Session):
    """Title, game details and score at the top of the first page"""
    pdf.add_page()
    x= pdf.l_margin
    text(pdf, x, 15, "Rock Paper Scissors: game report", 20, "B", h=9)
    text(pdf, x, 26, f"{session.start:%Y-%m-%d %H:%M}  |  {session.camera} camera  |  model: {session.model}",
         10, color=MUTED)

    s = session.score
    played = sum(s.values())
    text(pdf, x, 35, f"Score: you {s['user']}, computer {s['computer']}, ties {s['tie']}  "
                     f"({played} rounds played, {len(session.rounds)} attempts)", 12, "B")
    y = 43
    if session.accuracy is not None:
        n = len(session.labeled)
        right = sum(r.correct for r in session.labeled)
        text(pdf, x, y, f"Model accuracy on the {n} rounds labeled with what was really shown: "
                        f"{right}/{n} ({session.accuracy:.0%})", 11)
        y += 7
    text(pdf, x, y, "Each picture is the square inside the yellow box: the only part of the camera picture "
                    "the model sees.", 9, color=MUTED)
    divider(pdf, y + 9)
    pdf.set_y(y + 13)

def round_card(pdf, r: Round):
    """One round: the picture on the left, the prediction in the middle, the probabilities on the right"""
    if pdf.get_y() + CARD_H > pdf.h - pdf.b_margin: # Card doesn't fit, start a new page
        pdf.add_page()
        pdf.set_y(pdf.t_margin)
    x, y, pad = pdf.l_margin, pdf.get_y(), 2

    pdf.set_draw_color(*LIGHT)
    pdf.set_line_width(0.3)
    pdf.rect(x, y, pdf.epw, PIC + 2 * pad)          # epw = entire page width

    if r.image is not None:
        pic = crop_box(r.image).resize((192, 192), Image.BILINEAR)
        pdf.image(pic, x + pad, y + pad, PIC, PIC)
    else:
        pdf.set_fill_color(*LIGHT)
        pdf.rect(x + pad, y + pad, PIC, PIC, style="F")
        text(pdf, x + pad, y + pad + PIC / 2 - 3, "no picture", 9, color=MUTED, w=PIC, align="C")

    if r.readable:
        title = f"{r.predicted} {r.confidence:.0%}"
        color = {True: GREEN, False: RED, None: INK}[r.correct]
    else:
        title = f"unreadable (top: {r.top} {r.confidence:.0%})"
        color = ORANGE

    tx = x + pad + PIC + 6
    text(pdf, tx, y + 4, f"Round {r.number}", 9, color=MUTED)
    text(pdf, tx, y + 10, title, 14, "B", color, w=70, h=7)
    text(pdf, tx, y + 20, f"Computer's move: {r.computer or '-'}", 10, w=70)
    text(pdf, tx, y + 26, f"Result: {RESULT_TEXT.get(r.result, '-')}", 10, w=70)
    if r.shown:
        text(pdf, tx, y + 32, f"You showed: {r.shown} (model {'right' if r.correct else 'wrong'})",
             10, "B", GREEN if r.correct else RED, w = 70)

    prob_bars(pdf, r, x + pdf.epw - 62, y + 9)
    pdf.set_y(y + CARD_H)

def prob_bars(pdf, r: Round, x, y):
    """The model's probability for each class, averaged over the round's pictures; the top class in blue"""
    for i, c in enumerate(CLASSES):
        p = r.probs.get(c, 0.0)
        yy = y + i * 7
        text(pdf, x, yy, c, 9, color=MUTED, w=18)
        pdf.set_fill_color(*LIGHT)
        pdf.rect(x + 18, yy + 1, BAR_W, 3.5, style="F")
        if p > 0:
            pdf.set_fill_color(*(BLUE if c == r.top else MUTED))
            pdf.rect(x + 18, yy + 1, BAR_W * p, 3.5, style="F")
        text(pdf, x + 18 + BAR_W, yy, f"{p:.0%}", 9, w=12, align="R")


def summary_page(pdf, session: Session):
    """Last page: what was shown vs. what the model said, and the average confidence per prediction"""
    pdf.add_page()
    x = pdf.l_margin
    text(pdf, x, 15, "Summary", 18, "B", h=8)
    y = 28

    labeled = session.labeled
    if labeled:
        text(pdf, x, y, "What you showed vs. what the model said (rounds labeled with R / P / S)", 11, "B")
        y += 9
        cols, cw, ch = (*GESTURES, None), 30, 8
        pdf.set_draw_color(*LIGHT)
        text(pdf, x, y, "shown \\ said", 9, "B", MUTED, w=cw, h=ch, border=1)
        for j, c in enumerate(cols):
            text(pdf, x + cw * (j + 1), y, c or "unreadable", 9, "B", MUTED, w=cw, h=ch, align="C", border=1)
        y += ch
        for g in GESTURES:
            rs = [r for r in labeled if r.shown == g]
            text(pdf, x, y, g, 10, "B", w=cw, h=ch, border=1)
            for j, c in enumerate(cols):
                n = sum(r.predicted == c for r in rs)
                if n:   # green = right, red = mistaken for this
                    text(pdf, x + cw * (j + 1), y, str(n), 10, "B", WHITE, w=cw, h=ch, align="C",
                         fill=GREEN if c == g else RED, border=1)
                else:
                    text(pdf, x + cw * (j + 1), y, "0", 10, "", MUTED, w=cw, h=ch, align="C", border=1)
            y += ch
        y += 4
        for g in GESTURES:
            rs = [r for r in labeled if r.shown == g]
            if rs:
                ok = sum(r.correct for r in rs)
                text(pdf, x, y, f"{g}: {ok}/{len(rs)} right ({ok / len(rs):.0%})", 10)
                y += 6
    else:
        text(pdf, x, y, "Press R / P / S after a round to record what you really showed; the model's "
                        "accuracy then appears here.", 10, color=MUTED)
        y += 6

    y += 8
    text(pdf, x, y, "Average confidence per prediction", 11, "B")
    y += 8
    for g in (*GESTURES, None):
        rs = [r for r in session.rounds if r.predicted == g]
        if rs:
            text(pdf, x, y, g or "unreadable", 10, "B", ORANGE if g is None else INK, w=30)
            text(pdf, x + 30, y, f"{np.mean([r.confidence for r in rs]):.0%}   "
                                 f"({len(rs)} round{'s' if len(rs) != 1 else ''})", 10)
            y += 6

    y += 6
    text(pdf, x, y, "A round is unreadable when its 3 pictures disagree or the model is under 45% sure; "
                    "the player is asked to try again.", 9, color=MUTED)