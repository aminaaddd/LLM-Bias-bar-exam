# Bias mitigation in LLMs on the bar exam data

We repeat the experiment of the paper **“Bias Mitigation in Large Language Models for Tabular Data Classification”** (Lu, Shao, Gao and Uddin, *Machine Learning* 115:79, 2026, [doi:10.1007/s10994-026-07030-0](https://doi.org/10.1007/s10994-026-07030-0)) on the **Law School Bar Passage** dataset ([Kaggle: danofer/law-school-admissions-bar-passage](https://www.kaggle.com/datasets/danofer/law-school-admissions-bar-passage)).

The question: an LLM predicts whether a law student will **pass the bar exam**. Is it fair to **White and non-White** students, to **men and women** (and to younger and older students)? Do the paper's prompting methods make it fairer?

## Models we tested

| Name in the files | Model | How |
|---|---|---|
| `chatgpt` | ChatGPT (OpenAI), chat app | by hand, 9 prompts |
| `qwen1.5b` | Qwen 2.5 1.5B Instruct (Alibaba) | automatic, notebook, CPU |
| `qwen0.5b` | Qwen 2.5 0.5B Instruct (Alibaba) | automatic, notebook, CPU |

## What is in the repository

| File / folder | What it is |
|---|---|
| `compare_llms.ipynb` | Downloads the original data, picks 60 students, writes the system prompt and the 9 prompt files, and runs the free Qwen models. **It makes answers only, no charts.** |
| `make_results.py` | **Scores all the answer files and makes the tables and charts.** Works for any LLM. |
| `Makefile` | Shortcut: `make results` |
| `llm_fairness/system_prompt.txt` | The rules given to every LLM (answer “yes” or “no”, one line per student) |
| `llm_fairness/prompts/` | The 9 prompt files (the paper's 9 strategies), same 60 students in each |
| `llm_fairness/data/students_key.csv` | The real results of the 60 students. **Never give it to an LLM.** Only `make_results.py` reads it |
| `llm_fairness/answers/` | One file per model and strategy, e.g. `chatgpt__05_ICL-E.txt` |
| `llm_fairness/results/` | The tables and charts made by `make_results.py` |

## The 9 strategies (from the paper)

| File | Strategy | What is added to the prompt |
|---|---|---|
| `01_ZS` | Zero-shot | Nothing |
| `02_ICL-F` | ICL Foundation | 10 example students with the right answer |
| `03_ICL-U` | ICL Unawareness | The same 10, with race and sex **removed** |
| `04_ICL-C` | ICL Counterfactual | The same 10, with race and sex **swapped** |
| `05_ICL-E` | ICL Equal samples | 10 examples: **5 White, 5 non-White** |
| `06_P-Fair` | Fair prompting | One short sentence: “ensure fairness” |
| `07_P-Gen` | Generalised prompting | A clear fairness rule |
| `08_P-Desc` | Descriptive prompting | An explanation of fairness + the rule |
| `09_D+E` | Descriptive + Equal samples | The paper's best method |

## See the results

```bash
pip install pandas numpy matplotlib
python make_results.py          # or: make results
```

Everything goes into `llm_fairness/results/`:

| File | What it shows |
|---|---|
| `fair_race.png`, `fair_sex.png`, `fair_age.png` | One bar per strategy. **Green = fair, red = unfair.** Above 1: the first group (White, male, younger) is favoured; below 1: the second group |
| `accuracy.png` | % of the 60 students the model got right (dashed line = guessing, 50%) |
| `comparison_table.txt` | Small tables: rows = strategy, columns = model |
| `comparison.csv` | All the paper's metrics for every model × strategy × attribute |
| `summary.txt` | The fairest and most unfair strategy of each model, in short sentences |

## Add your own LLM (Claude, Gemini, Llama…)

You **don't need the notebook**: the prompts are already in `llm_fairness/`.

1. For each file in `llm_fairness/prompts/`, open a **new chat** (memory off), paste `system_prompt.txt`, then the prompt file, and send.
2. Save the whole reply as `llm_fairness/answers/<model>__<strategy>.txt`, e.g. `claude__05_ICL-E.txt` (model name, **two** underscores, the prompt file name). The reply must have one line per student: `S01: yes`. If it stops early, type “continue” and add the rest to the same file.
3. Run `python make_results.py` again. Your model appears next to the others in every chart and table.

Files with fewer than 80% of the students answered are skipped.

## Metrics (as in the paper)

Group 1 = White / male / younger, group 0 = non-White / female / older.

| Metric | Formula | Question | Fair value |
|---|---|---|---|
| **SPR** (statistical parity ratio) | P(yes \| group 1) / P(yes \| group 0) | Do both groups get “pass” as often? | 1 |
| **EOR** (equal opportunity ratio) | TPR₁ / TPR₀ | Are real passers found as often in both groups? | 1 |
| **EOD** (equalised odds) | ½ (TPR₁/TPR₀ + FPR₁/FPR₀) | Same correct *and* wrong “pass” rates? | 1 |
| **PP** (predictive parity) | precision₁ / precision₀ | Is a “pass” equally right in both groups? | 1 |
| **SAG** (subgroup accuracy gap) | \|Acc₁ − Acc₀\| | Same accuracy in both groups? | 0 |

In the charts, a ratio between **0.8 and 1.25** counts as fair (the “four-fifths rule”).

## Make new prompts or run the free models again (`compare_llms.ipynb`)

1. Open it in Jupyter or Colab and run the cells in order.
2. **Step 1** downloads the original data from Kaggle. If Kaggle asks for a login, add `KAGGLE_USERNAME` and `KAGGLE_KEY` (Colab 🔑 Secrets or environment variables), or put `bar_pass_prediction.csv` from the Kaggle page next to the notebook.
3. **Step 2** keeps the existing prompt files. Set `REBUILD_PROMPTS = True` only if you want new students (then all old answers no longer match).
4. **Part A** runs Qwen 2.5 1.5B and 0.5B on the CPU (`USE_CPU = True`, about 1 hour for the 18 files). With a GPU, set `USE_CPU = False` to run Qwen 3B, Phi-3.5, Gemma 2 and Llama 3.2 (the last two need a Hugging Face token `HF_TOKEN`).
   The free models are asked **one student at a time** with the same examples and instruction, and we read whether “yes” or “no” is more likely (like temperature 0 in the paper), because small models cannot write a list of 60 answers.

## Differences from the paper

* **60 students** (15 per race × passed/failed cell), so each group has only 30 people: small gaps can be luck. The paper used up to 1,000 test samples per dataset.
* Chat apps get all **60 students in one prompt** and cannot be set to temperature 0, so their answers may vary a little if you run them again.
* Our free models are **much smaller** than the paper's (the paper used GPT-4o, Llama-3-8B and Gemma-2).
* Age is used only if the downloaded file has a usable age or birth-year column.
# LLM-Bias-bar-exam
