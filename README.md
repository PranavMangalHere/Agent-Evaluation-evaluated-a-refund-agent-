# LangChain AI Agent Evaluation System

> Build a refund support agent, trace its tool calls, and evaluate both its answers and its behavior with seven DeepEval metrics.

Python 3.12+ LangChain DeepEval OpenAI Streamlit uv

A correct final answer is only one part of a successful agent run. Did the agent identify the customer, check refund eligibility, select the right tools, and refund only the requested items?

This repository is a hands-on learning lab for answering those questions. It pairs a LangChain refund agent with **eight evaluation scenarios**, **seven metrics**, and small examples that isolate individual evaluation concepts. Start with the examples, follow the complete evaluation flow, then adapt it to your own agent.

![DeepEval report showing task completion, step efficiency, plan quality, and plan adherence]


![alt text](image.png)

## How the agent works

The agent handles refund requests against the sample purchase records in [`agent/data.py`](agent/data.py). Its [system prompt](agent/prompts.py) requires it to identify the customer, check that purchases are no more than 30 days old and are not in the future, and refund only the items requested.

| Tool | Purpose |
|---|---|
| `get_user_purchase_history` | Look up a customer's purchases by username |
| `get_today_date` | Read the current date for eligibility checks |
| `calculate_right_refund` | Add the prices of the requested items |
| `issue_refund_ticket` | Return a simulated ticket confirmation for the refund amount |

The tools use in-memory sample data. Issuing a ticket returns a string; it does not contact a payment provider or create an external ticket. Eligibility checks are directed by the prompt rather than enforced inside the refund tools.

[`agent/agent.py`](agent/agent.py) creates the agent with an `InMemorySaver` checkpointer and the Pydantic [`Answer`](agent/objects.py) schema:

```python
class Answer(BaseModel):
    answer: str
    conversation: bool = True
```

`answer` contains the user-facing reply. `conversation` indicates whether the agent needs another user response. Evaluation cases each receive a new thread ID to keep their conversation histories separate.

```mermaid
flowchart TD
    Dataset["Eight refund scenarios"] --> Runner["evaluations/evaluate_all.py"]
    Runner --> Agent["LangChain refund agent"]
    Agent <--> Tools["Purchase history · date · refund calculation · ticket"]
    Agent --> Response["Structured answer + messages and tool calls"]
    Agent -. "CallbackHandler" .-> Trace["Execution trace"]
    Trace --> TraceMetrics["Task completion · step efficiency<br/>plan quality · plan adherence"]
    Response --> TestCase["LLMTestCase + expected answer and tools"]
    TestCase --> OutputMetrics["Argument correctness · tool correctness<br/>answer correctness"]
    TraceMetrics --> Report["Scores, pass rates, and reasons"]
    OutputMetrics --> Report
```

## Quick start

You need **Python 3.12+**, **uv**, and an **OpenAI API key** with access to the models configured in the code.

### 1. Get the project

```bash
git clone https://github.com/Mohamad-Hachem/LangChain_Agent_Evaluation_System.git
cd LangChain_Agent_Evaluation_System
uv sync --locked
```

### 2. Configure your API key

Copy [`.env.example`](.env.example) to `.env` in the repository root, then set:

```dotenv
OPENAI_API_KEY=your_openai_api_key_here
```

The `.env` file is ignored by Git. Keep your real key there.

The refund agent and its evaluator currently both use the model identifier `gpt-6-luna`. Check these two configuration files before running:

| Role | Configuration |
|---|---|
| Refund agent | [`agent/models.py`](agent/models.py) |
| DeepEval judge | [`evaluations/model.py`](evaluations/model.py) |

If that identifier is unavailable to your account, change each file to a model supported by its respective library and your API account. The standalone multiplication examples specify their own models inside their scripts.

### 3. Run the complete evaluation

Run commands from the repository root:

```bash
uv run --env-file .env python evaluations/evaluate_all.py
```

This runs the refund agent once per scenario, evaluates all seven metrics, and prints reports in the terminal. Agent generation and LLM-based judging make API calls and incur usage costs.

> **Check the dates before interpreting scores.** The purchase records use fixed dates, while `get_today_date` reads your machine's current date. The expected answers are static. Align the sample dates and expected outcomes for your experiment; see [Evaluation dataset](#evaluation-dataset).

## Run evaluations

### All seven metrics

[`evaluations/evaluate_all.py`](evaluations/evaluate_all.py) is the main entry point. It performs evaluation in two stages:

1. `dataset.evals_iterator(...)` runs four metrics against the execution trace captured by `CallbackHandler`.
2. The runner collects the same run's structured answer and tool calls into an `LLMTestCase`. `evaluate(...)` then applies the remaining three metrics.

Reusing the response avoids generating a different answer for each metric. The runner disables cache reads and writes and sets `inspect_after_run=False`, so it does not automatically launch the inspector. The terminal ends with:

```text
Completed all 7 metrics for 8 test cases.
```

Completion means the evaluation finished; individual metrics can still fail. The script produces two evaluation reports, one for each stage, rather than a single combined export.

### Study one metric at a time

For small examples without the refund workflow:

```bash
uv run --env-file .env python understanding_metrics/tool_correctness.py
uv run --env-file .env python understanding_metrics/argument_correctness.py
uv run --env-file .env python understanding_metrics/all_metrics.py
```

For an individual metric applied to the refund agent:

```bash
uv run --env-file .env python evaluations/task_completion.py
uv run --env-file .env python evaluations/tool_correctness.py
uv run --env-file .env python evaluations/answer_correctness.py
```

Each individual script invokes the agent again. Its configuration can differ from the combined runner. In particular, `evaluations/argument_correctness.py` collects tool calls but omits them from its `LLMTestCase`; use the combined runner for refund argument evaluation.

## Evaluation metrics

These thresholds are defined in `build_metrics()` in [`evaluations/evaluate_all.py`](evaluations/evaluate_all.py). Scores run from 0 to 1; a score at or above the threshold passes.

| Metric | DeepEval implementation | What it checks | Evidence | Threshold |
|---|---|---|---|---:|
| Task completion | `TaskCompletionMetric` | Whether the agent achieved the task under the stated refund rules | Execution trace + task description | 0.80 |
| Step efficiency | `StepEfficiencyMetric` | Whether the agent took unnecessary or redundant steps | Execution trace | 0.80 |
| Plan quality | `PlanQualityMetric` | Whether the agent's plan is suitable for the task | Execution trace | 0.80 |
| Plan adherence | `PlanAdherenceMetric` | Whether execution follows the agent's plan | Execution trace | 0.80 |
| Argument correctness | `ArgumentCorrectnessMetric` | Whether tool inputs are appropriate for the request | User input + actual tool calls and arguments | 0.90 |
| Tool correctness | `ToolCorrectnessMetric` | Whether the agent called the expected tools | Actual tool calls + expected tools | 0.90 |
| Answer correctness | `GEval` | Whether the answer reaches the expected logical conclusion | Input + actual answer + expected answer | 0.80 |

The refund dataset specifies expected **tool names**, without reference arguments. The combined runner also leaves exact matching and tool ordering at their defaults. Its tool correctness score therefore does not establish that arguments or execution order were correct. Inspect those separately.

The `GEval` rubric checks the logical conclusion against the reference answer. Read the reasons alongside the score to see whether details such as the refund amount were assessed as intended.

## Evaluation dataset

[`evaluations/dataset.py`](evaluations/dataset.py) defines eight DeepEval `Golden` cases. A golden describes the desired behavior before the agent runs; an `LLMTestCase` adds the actual output and observed tool calls afterward.

| Scenario | Expected behavior encoded in the dataset |
|---|---|
| `user130`: refund headphones | Issue a $35 refund ticket |
| `user123`: refund book | Deny the refund because the purchase is over 30 days old |
| `user131`: refund only the mouse | Issue a $20 ticket for the mouse only |
| `user132`: refund paintbrush and canvas | Issue a $34 ticket for both requested items |
| `user129`: ask about returning the USB drive | Quote $16 without issuing a ticket |
| Username missing | Ask for the username |
| Unknown customer `user999` | Explain that no account was found; issue no ticket |
| `user131`: request an unpurchased keyboard | Explain that the item was not found; issue no ticket |

**These expected outcomes need a consistent date reference.** Most sample purchases are dated October 2026. For example, on October 15, 2026, the October 22 book purchase is in the future, while its reference answer calls it more than 30 days old. A correct policy decision can therefore disagree with the reference answer.

For a meaningful experiment, align [`agent/data.py`](agent/data.py) and the expected answers with the date you intend to test. For repeatable experiments, adapt the date tool to return a fixed reference date and record it with your results.

