# Data

## `demo/` (committed)

`banking.sqlite`, `retail.sqlite`, and `demo.jsonl` are small, hand-built examples for the demo and the smoke tests. `python src/fixtures.py` regenerates them. They are not used for any reported result.

## AMBROSIA (main experiment; not committed)

The authors ask that AMBROSIA not be redistributed, so `data/ambrosia/` is gitignored. Download it from the link on the [AMBROSIA project page](https://ambrosia-benchmark.github.io/), unzip, then build the paired dev/test files, databases and few-shot bank:

```bash
python experiments/import_ambrosia.py --csv /path/to/ambrosia.csv --out data/ambrosia --dev-questions 20 --test-questions 150
```

This writes `data/ambrosia/{dev,test,train_bank}.jsonl` and `data/ambrosia/databases/` (dev 20 pairs, test 150 pairs; see `docs/experiment_log.md` §3).

## PRACTIQ transfer set (committed: `data/practiq/`)

`data/practiq/test.jsonl` and `data/practiq/databases/` hold the 80 hand-reviewed items used in the report (30 ambiguous, 20 clear, 30 unanswerable; one SQLite file per item, because each item modifies its Spider database). They were built with the official pipeline and the importer below, then reviewed row by row under the rules in *Gold review*. The few-shot bank for this set comes from Spider train:

```bash
python experiments/make_bank.py /path/to/spider/train_spider.json /path/to/spider/database data/practiq_bank.jsonl
```

The bank used in the reported run is committed as `data/practiq_bank.jsonl` (150 examples from 87 Spider train databases, none shared with the test items; its SHA-256 fingerprint matches `bank_digest` in the traces). Run outputs (per-item traces) are in `results/practiq_test/traces/`. The repository is private; check PRACTIQ's and Spider's licences before publishing this folder.

### Rebuilding PRACTIQ items from scratch


PRACTIQ is produced by the authors' LLM pipeline from Spider. To generate more items:

1. Set up the [official repository](https://github.com/amazon-science/conversational-ambiguous-unanswerable-text2sql) in a **separate Python 3.10 environment**, following its README: Spider raw data, Bedrock credentials (or your own model adapter), its own requirements, and NLTK resources. The script argument is samples per database, where 0 means all. Estimate cost on a small run first:
   ```bash
   ./test_per_category.sh 1
   ```
2. Find the stage-2 output `amb_unans_ans_combined_dev.jsonl`. In the **official** environment, run:
   ```bash
   python /path/to/this-repo/experiments/import_practiq.py \
     --repo /path/to/official-repo \
     --databases /path/to/spider/database \
     --source /path/to/output/amb_unans_ans_combined_dev.jsonl \
     --out /path/to/this-repo/data/practiq
   ```
   The importer uses the official `DbWithModification` with each item's `schemaModification` and freezes every modified database as its own SQLite file under `data/practiq/databases/`. Two items with the same `db_id` but different modifications get different files.

## Gold review (required before any experiment)

The importer writes `review.jsonl`, which keeps the first-turn question, the original category, and the conversation. Copy it to `reviewed.jsonl` in the same folder and review every row by hand:

- **Clear items:** use the original query.
- **Ambiguous items:** verify each gold SQL against the source data, the clarification turns, and checkable interpretations. If a second reading has to be written by hand, record where it came from and have the teammate check it. Fill in the private user `intent` and the matching `target` (0-based index into `gold_sql`).
- An item is labeled *needs clarification* only if it has **at least two verified readings whose results differ**. Ambiguous items whose readings give the same result are counted separately. An item with only one trustworthy gold SQL can still be scored for target EX, but its detection label is left empty.
- **Unanswerable items:** `gold_sql: []`, `intent: ""`, `target: null`. These are scored only for refusal rate.
- For "helpful" SQL that answers along several dimensions at once, check that it really represents a single reading.
- Keep rows without a trustworthy target in a separate file and report how many there are.
- `domain` defaults to the original `db_id`. Map it to an interpretable business category only where that is justified.

Example row (`db` is relative to the JSONL file):

```json
{"id":"bank-1","db_id":"bank","db":"databases/bank.sqlite","domain":"banking","category":"ambiguous",
 "question":"How many large loans are in default?",
 "gold_sql":["SELECT COUNT(*) FROM loans WHERE status='default' AND amount>=10000",
             "SELECT COUNT(*) FROM loans WHERE status='default' AND amount>=25000"],
 "target":1,"intent":"Count defaulted loans of at least 25,000."}
```

**Information boundaries:** the agent sees only the English question, the domain, and the schema. The simulated user sees only the question, the private intent, the options, and (optionally) previews. Gold SQL and labels are used only for offline scoring.

## Split and few-shot bank

Run these in the main project environment:

```bash
python experiments/split.py data/practiq/reviewed.jsonl --dev 40 --test 300
python experiments/make_bank.py /path/to/spider/train_spider.json /path/to/spider/database data/train_bank.jsonl
```

`split.py` writes `dev.jsonl` and `test.jsonl` next to the input. No source `db_id` appears in both splits, sampling is stratified by category, and the script prints the actual counts. Check subtype, domain, and label counts per category. If any category is too small, add source data or report the real numbers.

The few-shot bank is drawn **only** from the Spider *training* set, so no example overlaps the evaluation data.

## AMBROSIA

[AMBROSIA](https://ambrosia-benchmark.github.io/) (Saparina & Lapata, NeurIPS 2024) ships human-written interpretations and gold SQL for every ambiguous question, with one SQLite database per question set, so no generation step is needed. The authors ask that the data is **not uploaded to GitHub or the Hugging Face Hub**, so `data/ambrosia/` is git-ignored; every user downloads it.

1. Download (≈5 MB zip; the password `AM8R0S1A` is published on the project page):
   ```bash
   mkdir -p /scratch/$USER/clarify-sql/data && cd /scratch/$USER/clarify-sql/data
   curl -L -u "pOk0Kfrn1oq96UR:AM8R0S1A" -o ambrosia.zip https://datasync.ed.ac.uk/public.php/webdav/
   unzip -P AM8R0S1A -q ambrosia.zip        # creates data/ambrosia.csv and data/{scope,attachment,vague}/...
   ```
2. Convert, from the repo root:
   ```bash
   bash hpc/py.sh experiments/import_ambrosia.py --csv /scratch/$USER/clarify-sql/data/data/ambrosia.csv \
        --out data/ambrosia --dev-questions 20 --test-questions 150
   ```
   This writes `data/ambrosia/{dev,test}.jsonl`, `data/ambrosia/train_bank.jsonl` and copies the databases used into `data/ambrosia/databases/`. It prints how many questions per ambiguity type were kept, how many have readings that differ on the data, and why any were dropped.

What the importer does:

- For each ambiguous question it emits one `ambiguous` row (original question; `gold_sql` = all readings; `target` = one reading chosen with a fixed seed; `intent` = that reading's human rewrite) and one `clear` row (the rewrite itself), linked by `pair_id`. `collect.py` checks that both target queries return the same result.
- A rewrite is matched to its reading by normalized SQL text, falling back to execution-result equivalence. Questions whose gold SQL fails to execute are dropped and counted.
- Dev/test are split **by database** and **by whole pair**, stratified by ambiguity type (scope / attachment / vague). Do not run `split.py` on this data: it samples single rows and would break pairs.
- The few-shot bank uses interpretation rows from AMBROSIA's `few_shot_examples` split, restricted to databases that are not used for evaluation.

## AmbiQT (optional)

Convert to the same JSONL format. Items whose two readings agree on the data show up in the `ambiguous_agreeing` row of `categories.csv`.
