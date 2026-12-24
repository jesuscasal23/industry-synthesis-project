# Booking Risk Assistant: Integrative Industry Synthesis

Project 7 of the AI Mastery Capstone (Integrative Industry Synthesis). The industry is **hospitality**, and more specifically **hotel revenue management**. The Booking Risk Assistant estimates how likely each upcoming hotel booking is to be cancelled, explains why, and drafts one proportionate action for the revenue manager, who approves or rejects it. It never cancels a booking, changes a price, or uses a guest's nationality.

The system combines four earlier capstone projects into one pipeline:

| Layer | Prior project (artifact) | What it contributes |
|---|---|---|
| Data layer | P1 [ai-programming-foundations-project](https://github.com/jesuscasal23/ai-programming-foundations-project) and P2 [statistical-analysis-project](https://github.com/jesuscasal23/statistical-analysis-project) | Cleaning rules (duplicates, impossible prices, empty bookings), the known oddities of the hotel data, and cancellation rates with 95% confidence intervals |
| Risk model | P3 [machine-learning-project](https://github.com/jesuscasal23/machine-learning-project) | The modeling workflow: leakage review, scikit-learn pipeline, threshold chosen on held-back data, time-ordered test, checks by group |
| Agent | P6 [agentic-ai-project](https://github.com/jesuscasal23/agentic-ai-project) (RefCheck) | The tool-using agent pattern: input guard, ReAct-style loop, deterministic tools, output validator, trace log |

Projects 4 and 5 (image models) are not used, because they have no role in a booking decision.

**Dataset:** Hotel Booking Demand (Antonio, de Almeida & Nunes, 2019, *Data in Brief*, https://doi.org/10.1016/j.dib.2018.11.126), downloaded from Kaggle: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand. 119,390 real bookings from two hotels in Portugal (arrivals July 2015 to August 2017), saved here as `hotel_bookings.csv`. It is the same file as in Project 2; the system and analysis built on it are new.

## Architecture

![Architecture](figures/architecture.png)

1. **Data layer** (`risk_pipeline.py`): removes exact duplicates, impossible prices and bookings without guests; drops every column that is only known at arrival or after the outcome; splits the bookings by arrival date into fit (to June 2016), validation (July to December 2016) and test (2017, the "upcoming" bookings).
2. **Risk model** (`risk_pipeline.py`): a random forest pipeline chosen on the validation period. Risk bands (low / medium / high) are also set on validation. `country` is never a model input; it is only used to audit the scores.
3. **Risk service** (`RiskService`): scores bookings, explains the three strongest drivers of a score, calculates the expected loss (risk x price x nights), and returns past cancellation rates by segment with 95% confidence intervals. It never returns a guest's country.
4. **Agent** (`assistant_agent.py`): an input guard, a ReAct-style loop with gpt-4o-mini and six tools, and an output validator that checks the score, the band, the allowed action, protected words, and that every number in the draft comes from a tool. Every step is logged to `logs/`.
5. **Human decision**: every draft has `needs_human_approval = true`. Only the revenue manager acts on a booking.

## Main results

All numbers come from `integrated_system.ipynb`.

- **Data:** 87,228 bookings remain after cleaning (31,994 duplicates removed). The cancellation rate rises from 22.2% (fit period) to 29.1% (validation) and 31.9% (2017 test).
- **Risk model (2017 test):** ROC-AUC 0.766 and average precision 0.599, against a base rate of 0.319. Logistic regression is close (0.754 and 0.615). The bands keep their order (21.3% / 44.9% / 62.2% cancelled), but the high band drops from 70.1% on validation to 62.2% because of drift. About 206 bookings a week land in the high band.
- **Expected loss:** with 30 reviews a week, ranking by expected loss covers 18.5% of the booking value lost to cancellations in 2017, against 7.8% when ranking by risk and 3.3% at random. This is an upper limit, because some rooms are sold again. International guests make up 84.4% of this list, against 67.2% when ranking by risk.
- **Nationality audit:** without `country`, international guests are flagged more often (25.7% against 16.4%) although Portuguese bookings cancel more (37.7% against 30.2%). Adding `country` would raise average precision by 0.021 and is not used.
- **Agent (30 requests, 25 drafts):** all 5 out-of-scope requests were rejected by the input guard; 0 drafts contained a number not found in a tool result; the agent suggested a reminder in all 24 normal drafts, which the policy does not allow for low-risk bookings (wrong in 6 of 6 such drafts), and the validator caught all 6. Mean cost: 6.6 tool calls, 10,152 tokens and 8.7 seconds per draft.
- **Known weakness:** the validator checks numbers, not reasoning, so a draft can describe a driver the wrong way round (see Section 5 of the notebook and the paper).

## Assumptions and boundaries

- Every column the model uses is known when the booking is made; columns recorded at arrival or after the outcome are excluded.
- Recent bookings behave like past ones. The drift between 2015 and 2017 shows this only partly holds, so the model would need regular retraining.
- A revenue manager reviews every draft. The system never cancels a booking, changes a price or deposit, or uses nationality, and it only chooses from four actions set in `config.json`.

## Files

- `integrated_system.ipynb`: the integrated notebook, from the industry problem through data, model, audit and agent to the evaluation
- `risk_pipeline.py`: data and model layer, and the risk service used by the agent's tools
- `assistant_agent.py`: input guard, tools, reasoning loop, output validator, trace logger, template baseline
- `config.json`: agent model and limits, risk-model settings, and the hotel policy (allowed actions per risk band)
- `prompts/system_prompt.md`: the agent's role and rules
- `architecture_diagram.py` → `figures/architecture.png`: the architecture diagram
- `figures/`: figures saved by the notebook
- `logs/`: JSON-lines traces of every agent run used in the paper, the test scenarios and the evaluation summary
- `module_summary.pdf` / `.docx`: the Reflective Synthesis Paper (APA 7). `report/` holds its text, the course APA 7 template and the build script (`.venv/bin/python report/apa_report.py .`, exports the PDF with Pages on macOS)
- `requirements.txt`: exact package versions (`pip freeze`)

## External service

The agent calls the **OpenAI API** (chat completions with function calling, model gpt-4o-mini). This needs your own key in the `OPENAI_API_KEY` environment variable, or in a local `.env` file (git-ignored). The key is never stored in code, config, logs or outputs. Everything else runs locally.

## How to run

```bash
python3.15 -m venv .venv
.venv/bin/pip install -r requirements.txt
echo "OPENAI_API_KEY=your-key" > .env
.venv/bin/jupyter notebook integrated_system.ipynb
```

Then choose **Kernel → Restart Kernel and Run All Cells**. To draft a recommendation for one booking from the command line:

```bash
.venv/bin/python assistant_agent.py B062214 "optional note from the manager"
```

Because the language model is called again on every run, a rerun can differ slightly from the saved outputs and logs.
