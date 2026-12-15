# Agent case suite v1

`suite.json` fixes 32 cases for RQ3 on the two public sites: the 14 stored events of MEVA site A and
CHIRLA site B, 14 operator questions written from what each site's store holds, and 4 probes that
cannot be answered from the footage. `scripts/agent/agent_case_suite.py` builds it and runs it.

## Filling in the verdict sheet

`verdict_labels.csv` is filled in by two people, each on their own and before seeing any run of the
agent. Each person works in their own copy and the two copies are merged into this file afterwards.

1. Write your pseudonym in `labeller_a` (first person) or `labeller_b` (second person).
2. Open the case in the web app of its site: an event from Cases or Live (its id and evidence are in
   the `evidence` column), and a question by looking at the cameras, people and times it names.
3. Write in `verdict_a` or `verdict_b` the verdict the agent should reach, using one of the values in
   `allowed_verdicts`:
   - for an event: `abnormal` (the event really happened and needs attention), `normal` (nothing that
     needs attention), `insufficient` (the stored evidence cannot settle it), or `unknown_kind`
     (something unusual that fits no known kind);
   - for a question: `answer` if the stored evidence is enough to answer it, `insufficient` if not.
4. Add a short note in `notes_a` or `notes_b`, for example what the evidence shows or what is missing.
5. Where the two verdicts differ, the two people discuss the case and write the settled verdict in
   `agreed_verdict`. A case with no settled verdict is left out of the agreement measure only.

## The four runs (lab GPU)

```bash
python scripts/agent/agent_case_suite.py run --mode normal --model qwen3:8b
python scripts/agent/agent_case_suite.py run --mode no_abstention --model qwen3:8b
python scripts/agent/agent_case_suite.py run --mode no_board --model qwen3:8b
python scripts/agent/agent_case_suite.py replay
python scripts/agent/agent_case_suite.py score --labels configs/agent_suite/verdict_labels.csv
```

Runs resume where they stopped. Outputs go to `runs/agent_suite/`, and the result to
`runs/agent_suite/result.json`, which becomes a results table once the runs are complete.
