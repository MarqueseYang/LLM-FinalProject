# Data

## `demo/` (committed)

`banking.sqlite`, `retail.sqlite`, and `demo.jsonl` are small, hand-built examples for the demo and the smoke tests. `python src/fixtures.py` regenerates them. They are not used for any reported result.

## PRACTIQ (not committed; regenerate locally)

PRACTIQ is produced by the authors' LLM pipeline from Spider. We do not redistribute the generated data. To reproduce it:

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

## External controls (optional)

Convert AMBROSIA or AmbiQT to the same JSONL format. For AMBROSIA, each target reading gets a unique `pair_id` linking one `ambiguous` row (the original question) to one `clear` row (the rewrite). The two rows have different `id`s and must use the same database snapshot. `collect.py` checks that both target gold queries return the same result before making any model call.
