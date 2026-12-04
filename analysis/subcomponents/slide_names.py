"""Display names used in the talk slides. Internal keys (theta node names, leaf ids) stay unchanged in the
analysis code; only the rendered figure text is mapped, longest match first."""
SLIDE_NAMES = [
    ("letter_feedback_solver (+ Wordle, Hangman leaves)", "letter solver (+ Wordle parsing, Hangman solver)"),
    ("grid_nav_controller + SciWorld leaf", "grid navigation + SciWorld wrapper"),
    ("model_calls (copies also in loop, leaves)", "model calls (copies also in loop, leaves)"),
    ("letter_feedback_solver", "letter solver"),
    ("grid_nav_controller", "grid navigation"),
    ("code_driven_loop", "code-driven loop"),
    ("model_calls", "model calls"),
    ("ALFWorld pick &amp; place", "ALFWorld"),
    ("SciWorld grow plant", "Grow plant"),
    ("Wordle hard 5", "Wordle hard"),
    ("SciWorld leaf", "SciWorld wrapper"),
    ("DC leaf", "DC questions"),
    ("our method, no edit", "ReCo, no edit"),
]
def to_slide_names(svg):
    for a, b in SLIDE_NAMES:
        svg = svg.replace(a, b)
    return svg
