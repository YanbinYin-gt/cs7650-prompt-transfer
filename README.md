# Cross-Domain Prompt Optimization for Sentiment Classification

CS 7650, Fall 2026. Yanbin Yin, Ruining Yang, Junhua Zhou, and Binyue Deng.

This project evaluates prompt optimization in four leave-one-domain-out folds on Amazon Reviews 2023. The skill–memory agent learns a prompt-writing skill and an executable memory policy from source optimization examples. A separate evaluator selects revisions using source validation. The frozen writer then receives three unlabeled target reviews to generate a classification prompt for a frozen Llama-3.1-8B-Instruct classifier.

The final agent reached 71.29% mean accuracy in four domains. The strongest historical optimizer adaptation, EvoPrompt-GA, reached 68.38%. The two runs used different decoding interfaces and compute budgets. [Aggregate results](results/) include the historical baselines and distinguish checkpoints 5–10 from the retrospective deployment of reconstructed rounds 0–4.

## Setup

Use Linux with Python 3.11 or later and the system library libseccomp. The published model configurations use CUDA for Llama inference.

    python3 -m venv .venv
    . .venv/bin/activate
    python -m pip install -e '.[local]' matplotlib
    python -m unittest discover -s tests -v

Copy .env.example to .env and supply your own generator API credential. In configs/study_v2.json and configs/study_strict.json, set generator.base_url to an OpenAI-compatible API endpoint serving DeepSeek-V4.1-Flash. Access the Llama model through its [Hugging Face model card](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) and cache the revision pinned in the configuration. Set solver.local_files_only to false if you want Transformers to download model files at startup.

The release includes the original shared starting prompt and its checksum. The runner verifies and loads this prompt locally before an experiment begins.

## Data

Obtain the four categories from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/). The expected inputs are data/{books,movies,electronics,kitchen}/{opt,val,test}.jsonl. Each JSON line includes id, domain, split, text, label, rating and group_id. The supported label strings are negative, neutral, and positive. Ratings 1–2, 3, and 4–5 map to these labels, respectively.

Provide 210 optimization, 99 validation, and 600 test rows per category, balanced across the three labels. Use product IDs as group_id and keep each group within a single split. Use a stable ID for each review because the target conditioning examples are selected by hashing the IDs. The study retained reviews of 5–500 words, stripped HTML, removed duplicate normalized text across domains, and used seed 0. The [split statistics](data/stats.md) and [aggregate data manifest](data/manifest.json) record the original distributions. The exact review samples and raw model logs are outside this release. Rebuilding the splits produces a new evaluation sample.

## Final agent

Run the four independent training folds from the repository root. Task order is Books, Movies, Electronics, Kitchen.

    for task in 0 1 2 3; do
      python scripts/checkpoint_study.py train --task "$task"
    done

Generate all frozen target prompts after source training finishes in each fold. Then run the tests and aggregate the results.

    python scripts/checkpoint_study.py freeze
    for task in 0 1 2 3; do
      python scripts/checkpoint_study.py test --task "$task"
    done
    python scripts/report_checkpoints.py
    python scripts/verify_checkpoints.py

## Historical optimizer adaptations

The historical experiment uses configs/study_strict.json and a separate run directory. Task IDs 0–3 train the original agent, 4–7 train EvoPrompt-GA, 8–11 train GEPA-opt-Pareto, and 12–15 train PromptBreeder. The historical freeze command expects all 16 tasks.

    for task in {0..15}; do
      python scripts/run_study_task.py "$task"
    done
    python scripts/freeze_study.py
    for task in {0..15}; do
      python scripts/run_study_task.py "$task" --test
    done
    python scripts/verify_study.py
    python scripts/report_study.py

Both run configurations use seed 0. The historical optimizers used six evaluated source candidates per fold including initialization and free decoding. The final agent used eleven including initialization, token-trie constrained label decoding, and a larger generation budget.
