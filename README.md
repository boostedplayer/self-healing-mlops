## self-healing-mlops

![alt text](download.svg)

## Automated Retraining & Governance Workflow

This pipeline automatically detects data drift, iterates on candidate models using an LLM-driven planner, and enforces human-in-the-loop (HITL) approval before updating the production model.

### How It Works

1. **Drift Trigger (`PSI >= 0.25`)**
   The workflow automatically triggers when the Population Stability Index (PSI) reaches or exceeds `0.25`, indicating significant data drift.

2. **Drift Diagnoser**
   Analyzes the incoming data shift to identify which features or distributions have changed, providing context for the retraining strategy.

3. **Experiment Planner (Groq LLM)**
   Uses a Groq-hosted LLM to design a targeted retraining experiment (e.g., adjusting features, hyperparameters, or model architecture) based on the drift diagnosis.

4. **Sandboxed Trainer (`--network none` + Host MLflow)**
   Executes the planned training run inside an isolated container with network access disabled (`--network none`) for security, while logging metrics and artifacts to the host MLflow instance.

5. **Evaluator & Critic**
   Compares the newly trained **Challenger** model against the current **Champion** model:
   - **Retry Loop:** If training fails or the Challenger does not outperform the Champion (and fewer than 3 iterations have run), feedback is sent back to the **Experiment Planner** to try a different approach.
   - **Max Retries Reached:** If 3 attempts fail to beat the current model, the pipeline terminates and keeps the existing **Champion**.
   - **Challenger Wins:** If the Challenger beats the Champion, it moves to the approval gate.

6. **HITL Approval Gate (Postgres-Backed)**
   Pauses execution and persists the workflow interrupt state in PostgreSQL, waiting for a human reviewer to inspect the results:
   - **Approved:** Resumes the workflow, promotes the Challenger to the `@champion` alias in MLflow, and ends.
   - **Rejected:** Discards the Challenger, retains the current Champion, and ends.
```[cite: 1]

### Key Architectural Highlights to Mention
If you have a "Features" or "Tech Stack" section in your README, this diagram also highlights a few strong engineering choices worth calling out:
* **Self-healing loop:** Capped at 3 iterations to prevent infinite LLM/compute loops[cite: 1].
* **Execution safety:** Running the trainer with `--network none` mitigates risks from LLM-generated training code[cite: 1].
* **Stateful persistence:** Saving the HITL interrupt in Postgres means the pipeline can pause indefinitely for human review without holding active memory[cite: 1].
* **Model registry governance:** Uses MLflow aliases (`@champion`) for clean, atomic model promotion[cite: 1].