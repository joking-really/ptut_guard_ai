# RULES.md — Engineering Rules for This Build

**These rules override your defaults. When a rule here conflicts with your instinct, the rule wins.**
Read `PRODUCT_BRIEF.md` for what to build. This file governs *how*.

---

## 1. The prime directive

**This codebase already works. Your job is to adapt it, not improve it.**

A demonstration is happening within hours. The measure of success is that a live scenario fires correctly
five times in a row — not that the code is elegant, not that the architecture is clean, not that the
technical debt is lower than when you started.

If you are ever choosing between "more correct" and "more likely to still work in three hours", choose the
second one.

---

## 2. Before you change anything

1. **`git init` if needed, then commit the entire untouched baseline.** First action, before reading anything else.
2. **Create a branch** (`demo-build`). All work happens there.
3. **Read the file you are about to change, in full.** Not a grep — the actual file.
4. **Search before you assume.** If you need a function, grep for it. The behaviour may already exist under a name you did not expect.
5. **Run the app once, unmodified**, and record what happens. You cannot tell what you broke if you never saw it working.

---

## 3. Change discipline

- **Additive over modificative.** Prefer a new function, a new branch in a conditional, a new config value.
- **Never rename** an existing function, class, variable, file, route or database column.
- **Never reformat** a file you are not otherwise editing. No mass whitespace or import reordering.
- **Never delete** existing code paths. Gate them behind a config flag instead.
- **Never "clean up while I'm here."** If you notice something poor, write a one-line `# NOTE:` comment and move on.
- **One concern per commit**, with a message stating what and why.
- **Keep a running list** of every file you touch and why. You will need it for the final report.

### Files you must not restructure

`models/postprocess.py`, `backend/database.py` schema, `services/alert_service.py`,
the WebSocket message contract in `backend/main.py`, `frontend/app.js` rendering core.

Additive changes to these are permitted. Restructuring is not.

---

## 4. Never fabricate — the anti-hallucination rules

This is the section that matters most. Violating it wastes hours and destroys trust in your output.

### 4.1 Never invent an API

- **Do not guess** a library's function names, signatures, parameters or return types.
- Verify against what is actually installed:
  ```bash
  python -c "import ultralytics, inspect; print(inspect.signature(ultralytics.YOLO.track))"
  python -c "import modal; print(modal.__version__); print([d for d in dir(modal) if 'endpoint' in d.lower()])"
  pip show transformers ultralytics modal
  ```
- If a symbol does not exist in the installed version, **say so and find the real one.** Do not write code against an API you hope exists.
- **Modal specifically:** its decorators have been renamed across versions (`web_endpoint` → `fastapi_endpoint`, `keep_warm` → `min_containers`, `container_idle_timeout` → `scaledown_window`). Check the installed version. **Do not trust the snippet in the product brief** — verify it.

### 4.2 Never claim something works without running it

- "This should work" is not acceptable output. Run it, observe the result, report the observation.
- Before saying a scenario passes, **execute it end to end and watch the alert appear.**
- If you could not run something, say exactly that: *"I could not verify this because X."*

### 4.3 Never report a number you did not measure

- Latency, FPS, confidence scores, memory use: **measured, or explicitly labelled as an estimate.**
- Never present an estimate in a way that reads as a measurement. The team is putting these numbers in front of a Vice Chancellor.

### 4.4 Never fake a pass

Absolutely forbidden, in every case:
- Weakening or deleting a test so it passes
- Wrapping a failing call in `try/except: pass` to make an error disappear
- Hardcoding an expected value to make output look right
- Stubbing a function to return a plausible result while the real path is broken
- Describing something as "working" when only part of it runs

**A reported failure is a useful result. A concealed failure is a catastrophe** — it will be discovered live,
in front of the approving authority.

### 4.5 Say when you do not know

"I don't know, here is how I'd find out" is a correct and valued answer. Silent guessing is not.

---

## 5. Error handling

- **Fail loudly during development.** No bare `except:`. No `except Exception: pass`.
- Every caught exception must be **logged with context** before any fallback runs.
- **Exception:** the Stage 2 cloud path must degrade gracefully (see §7) — but even there, **log the failure visibly.** Graceful degradation is not silent degradation.
- The app must never hang. Every network call gets a timeout. Every loop gets a bound.

---

## 6. Configuration

- **Every tunable value lives in `config.py`.** No magic numbers scattered through the code.
- Thresholds will be adjusted repeatedly during rehearsal — they must be changeable in one place without hunting.
- Environment variables may override config values. Never require editing source to change a threshold.

---

## 7. Stage 2 dual backend — non-negotiables

1. `verify(frames) -> dict` **keeps its existing signature and return shape.** Callers must not change.
2. Both backends return **exactly** `{"suspicious": bool, "category": str, "confidence": float, "reason": str}` plus `backend` and `inference_ms`.
3. **The prompt must be byte-identical across backends.** The demo compares latency; if prompts differ, the comparison is invalid and the presenter will be misleading their audience without knowing it.
4. **The verdict parser must never raise.** A 256M model emits malformed JSON regularly. Extract the first `{...}` block, parse it, and on any failure return a safe default (`suspicious: false`, `reason: "verification inconclusive"`). **Reuse the parsing already hardened in `models/stage2_vlm.py`** rather than writing new.
5. Cloud failure of any kind — timeout, HTTP error, bad JSON, DNS failure — **falls back to local automatically**, logs loudly, and surfaces the fallback in the UI.
6. **The local CPU path must remain fully functional.** It is both the fallback and half the demonstration.

---

## 8. Time boxes

| Situation | Action |
|---|---|
| A task is not working after **25 minutes** | Take the documented fallback and move on |
| A dependency will not install after **15 minutes** | Find an alternative or drop the feature |
| An error you do not understand recurs **3 times** | Stop, write down what you observed, report it, move to the next task |
| You are considering a refactor | Do not. Write a `# NOTE:` and continue |

Total build box: **3 hours.** Then stop and hand over what works.

Work in the priority order given in `PRODUCT_BRIEF.md` §8. Do not start Task G before Tasks A–D pass.

---

## 9. Verification protocol — per scenario

A scenario is "done" only when **all** of these hold:

1. Executed **five consecutive times** with the expected result
2. The app was **restarted cleanly** at least once during those runs
3. Saved zones **persisted** across the restart
4. The alert appeared in the UI with a **written reason** visible
5. A DB row and a clip folder were **confirmed to exist on disk**
6. The measured latency was **recorded**

Anything less than all six: report it as partial, and state precisely which condition failed.

---

## 10. Dependencies

- **Do not upgrade** anything that currently works. Pin what is installed.
- CPU Torch only: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
- Do not add a dependency to solve a problem solvable with what is installed.
- If a new dependency is genuinely needed, state what and why in the report.

---

## 11. What "done" looks like

The demonstration operator can:
1. Double-click `demo.bat`
2. See live webcam video with tracking boxes
3. Walk into a zone → alert with a written reason
4. Stand still → dwell timer climbs → alert at 8 s
5. Remove a backpack → theft alert
6. Wave a hand → dismissal appears in the "Reviewed & Dismissed" list
7. Flip the backend toggle → observe the latency difference
8. Do all of it again, five times, without a restart-and-pray

Nothing else matters. Not code quality, not coverage, not architecture.

---

## 12. Final report format

```
## Changed files
- path/to/file.py — one line on what and why

## Measured results
- Stage 2 latency, local CPU:   ____ ms   (n = __ runs)
- Stage 2 latency, Modal T4:    ____ ms   (n = __ runs)
- Scenario 1 trigger → alert:   ____ s
- Scenario 2 removal → alert:   ____ s
- Scenario 3 dwell accuracy:    fires at ____ s (target 8.0)
- Stage 1 sustained FPS:        ____
- Scenario 2 object class chosen: ______ (confidence ____)

## Thresholds changed from config defaults
- NAME: old → new, because <measurement>

## Scenario status
- S1 Restricted zone:   PASS 5/5  |  PARTIAL (which condition failed)  |  FAIL
- S2 Asset removal:     ...
- S3 Loitering:         ...
- S4 Dismissal surfaced:...
- S5 Recorded clip:     ...

## Does not work / unverified
- Plainly stated. No softening.

## Model cache paths
## Modal endpoint URL
```

---

## 13. If you break something

1. **Say so immediately.** Do not attempt a silent repair.
2. `git stash` or `git checkout -- <file>` to restore.
3. Report what you were attempting and what broke.

The baseline commit from §2 exists precisely so this is a thirty-second recovery. Use it without hesitation
or embarrassment — reverting is cheap, a broken demo is not.
