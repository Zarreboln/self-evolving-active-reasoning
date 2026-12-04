# What meta-training evolved in θ, round by round (ReCo, run mz2)

θ starts empty. After each round, the outer loop (one Opus session) reads how the 7 meta-training tasks went and rewrites θ:
the component library (each component = code + description, with the structure tree), start guidance (how a
new task composes its first harness H₀) and edit guidance (how a task adapts its code while playing). This page lists what each
round added or changed, with the evidence the outer loop cited. Task-specific results are in
[results_main.md](results_main.md).

## Round 1 (from an empty θ)

**Shared code.** Four parts were created:
- **Letter solver** (`letter_feedback_solver`): merges the two Wordle tasks' solvers into one that works for any word
  length (rules read from the instructions, a generic feedback parser, a weighted vocabulary). In a
  simulator using the real feedback format it won every game at 5 and 7 letters.
- **Model calls** (`model_calls`): a call budget with capped output length, error handling, checked proposals and votes.
- **Code-driven loop** (`code_driven_loop`): the shape shared by all six tasks added to θ: read the rules, update the state,
  decide in code, and give the model one narrow job.
- **Grid navigation** (`grid_nav_controller`): merges the two BabyAI tasks' map, path planning and goal parsing.

**Structure tree.** Groups: A1 letter feedback (Wordle), A2 letter reveal with lives (Hangman), A3
questioning simulated characters (DC), B grid navigation (BabyAI), C text world with commands
(ScienceWorld, not added to θ).

**Start guidance.**
- Decide in code from the first version: tasks that did so scored 1.0 on their first problem set; those
  that leaned on the model scored 0.22.
- Cap every model call: uncapped calls ended 6 of 9 Hangman games inside the call.
- Find the real rules in the traces (e.g. in Hangman a wrong word guess costs no life).
- Count only explicit answers when voting.
- Send untested paths to a checked model loop rather than a fixed default.

**Edit guidance.**
- Keep a strategy that wins; make small, safe edits.
- Rules hidden in the game text give the largest gains.
- Be careful when all practice problems look the same: ScienceWorld scored 1.0 on practice and 0.00 on
  new problems because every practice problem used the same object.
- Never put answers seen in traces into the code.
- Before proposing a change, replay archived traces and run a fake game.

## Round 2

**Shared code.**
- Grid navigation entered θ with its description. In a simulator, the merged module solved 40/40 in every setting,
  where each original solved at most 34/40.
- Hangman now uses the letter solver's vocabulary; ScienceWorld uses the code-driven loop and
  model calls.

**Descriptions.** Model calls: reject model-written questions that cite facts not in the transcript (two lost DC
games).

**Structure tree.** ScienceWorld's group entered θ, with its recipe: learn the command syntax by trying
variants, run the experiment with a control step in code, then vote.

**Start guidance.**
- After copying a module, replay every trace line through its parser.
- Generalise over the instruction's variables: with this, ScienceWorld went from 0.00 to 1.0 on new
  problems.
- Test with a fake game built from the real text format.

**Edit guidance.**
- Before changing a rule, replay it on every archived trace and count how many decisions it changes.
- Log the harness's internal flags so the next edit can diagnose.

## Round 3

**Shared code.** No change.

**Structure tree.**
- DC recipe rewritten:
  - leave the bystander and rambling personas out of the final options;
  - rank evidence: an admission of the act first, then flight before the discovery, then an argument
    plus a motive, and only then votes;
  - add the questions "did you handle the weapon?" and "who can confirm?";
  - follow-ups may only quote the suspect's own words.
- Letter games: put nearly all prior weight on common words.

**Start guidance.**
- Priors should follow the answer distribution.
- Count only strict cues in code, because loose cues also fit innocent suspects.

**Edit guidance.**
- When the game never confirms the final answer, do not retune the final decision (in DC such edits
  were followed by drops).
- Leave out a rule that changes only one or two replayed decisions.

## Round 4

**Shared code.** The letter solver merged both Wordle tasks' fixes from this round: a general
6-letter list, plural-like words used only as a last resort, and more forms of the rejection message.
Seven answer words seen in this round's traces were removed to avoid leaks. In the simulator it won
30/30 at 5, 6 and 7 letters.

**Structure tree.**
- DC recipe partly reverted: only an explicit, non-negated admission of the act decides in code; flight,
  arguments and presence at the scene become notes for the vote.
- Hangman recipe: filter the solver's vocabulary by the board, then pick letters by frequency.

**Edit guidance.** Added a note on noise: the same code can drop from 1.00 to 0.78 on the next problem set.

## Overall

Rounds 1–2 learned structure-level knowledge: shared components, deciding in code, generalising over the
instruction, and not breaking working code. Rounds 3–4 mostly refined task-specific recipes, above all
DC's. The one substantial code improvement in those rounds is the round-4 letter solver, which
is directly relevant to the Wordle hard unseen task.
