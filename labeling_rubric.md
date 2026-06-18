# Ground-Truth Labeling Rubric

This rubric defines how the evaluation (gold) set for the doctl issue-classification
workload was constructed. It exists so that (a) labeling is rule-based and
reproducible rather than vibes, and (b) every gold label can be audited and, if the
customer disagrees, corrected against a written standard.

## Why a rubric at all (and why not just trust maintainer labels)

doctl's maintainer labels are a **weak prior, not ground truth**:

- Of 23 distinct maintainer labels, only ~7 carry a *type* signal. The rest are
  **topic** tags (`do-api`, `snap`, `windows`, `packaging`) or **process** tags
  (`hacktoberfest`, `good first issue`, `wip`, `needs-investigation`) that say
  nothing about the schema class.
- Two labels mean the same thing: **`suggestion` and `enhancement`** are both
  feature requests — applied by different maintainers over years.
- **192 / 530 issues carry no label at all**, and 91 carry several.
- Class frequencies are wildly imbalanced (`bug` 159 vs `documentation` ~3 /`enhancement` ~2 ).

So maintainer labels are used to *stratify* sampling and as a *starting prior*, but
the gold label is assigned by applying this rubric to the issue text.

## The six labels (customer schema)

Assign **exactly one** label per issue.

| Label | Use when… |
|---|---|
| **bug** | Something is broken or behaves incorrectly: errors, crashes, wrong output, regressions, unexpected behavior the user believes is a defect. |
| **enhancement** | A request for new functionality or improvement to existing behavior: feature requests, "it would be nice if…", suggestions, supporting a new flag/command/region. |
| **question** | A request for help, clarification, or how-to guidance where nothing is asserted to be broken: "how do I…", "is X supported?", usage confusion. |
| **documentation** | The issue is *specifically about docs*: missing/wrong/unclear help text, examples, man pages, READMEs, or API docs. The fix is a docs change, not code. |
| **security** | A vulnerability, exposure, or hardening concern: CVEs, leaked/expanded credentials, unsafe defaults, dependency vulnerabilities, auth/token handling flaws. |
| **other** | Genuinely fits none of the above: spam, duplicates, off-topic, test issues, or too ambiguous/empty to classify. |

## Precedence (when two labels seem to fit)

Resolve to the single most specific/consequential label in this order:

**security > bug > documentation > question > enhancement > other**

Rationale:
- **security** outranks bug: a security defect should be surfaced as security even
  though it is also a bug, because it routes/escalates differently in production.
- **bug** outranks documentation/question/enhancement: a concrete defect is a
  stronger, more actionable claim than a docs gap, a question, or a wish.
- **documentation** outranks question: "the docs are wrong/missing" is a docs defect,
  not merely a user asking how something works.
- **enhancement** outranks other: a genuine feature ask is classifiable; reserve
  `other` for things that truly are not.

## Tie-break and edge-case rules

- **Bug report that is really a missing feature** ("doctl errors because it doesn't
  support X") → if the user wants new capability, `enhancement`; if existing
  capability is malfunctioning, `bug`.
- **"How do I…" that turns out to be a missing feature** → `enhancement` if the
  capability doesn't exist; `question` if it exists and the user just needs guidance.
- **Crash/error caused by the user's misconfiguration, asking for help** → `question`
  if the ask is "help me understand", `bug` if doctl should have handled it gracefully.
- **Docs request vs enhancement**: if the fix is editing documentation, `documentation`;
  if it's building new functionality, `enhancement`.
- **Dependency CVE / vulnerability scanner alerts** → `security`.
- **Empty, spam, "test", or duplicate-of-another-issue** → `other`.
- **Truncation**: issue body is truncated to the first 6000 characters for labeling
  and for model input alike (most issues are far shorter; p95 ≈ 2.9k chars).

## Provenance recorded per gold label

Each row in `data/gold.jsonl` records how its label was set:

- `maintainer` — a clean, unambiguous maintainer *type* label that the rubric agrees
  with on reading (human-applied, rubric-confirmed).
- `hand` — assigned by reading the issue and applying the rubric, either because the
  issue was unlabeled, carried only topic/process labels, had conflicting labels, or
  because the maintainer label was wrong under the rubric (the disagreement is noted).

## Known limitations (stated, not hidden)

- The annotator applying this rubric is the engineer, not a doctl maintainer; for a
  production rollout the customer's SMEs should own the gold set. This set is a
  documented proxy.
- Rare classes (`documentation`, `other`) have low support; their per-class
  precision/recall/F1 carry **wide confidence intervals** and should not be
  over-interpreted. Support counts are reported alongside every per-class number.
- The gold set is a **living artifact**: it is fully inspectable and intended to be
  corrected as disagreements surface.
