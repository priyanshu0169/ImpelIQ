# Evaluation data

The evaluation commands read a test set from `evaluation/tests.jsonl`. That file, the
accepted baselines and the run results are specific to the website you point the assistant
at, so none of them ship with the code (`tests.jsonl`, `products.jsonl` and run results are
git-ignored).

`tests.example.jsonl` shows the format: one JSON object per line with `question`,
`keywords`, `reference_answer`, `category`, `expected_urls` and `unanswerable`. Its three
questions are fictional examples for the fictional Acme Learning profile in
`config/site-profile.json`; they are not a usable test set.

## Create a real test set

1. Put your own website in `config/site-profile.json` and ingest it (`shopsage ingest`).
2. Either let an LLM write questions from the ingested pages:

   ```
   shopsage generate-tests --count 40
   ```

   or convert a hand-written list in `config/golden-questions.json` (a JSON array of
   objects with `question`, optional `expectedUrls` and optional `unanswerable`):

   ```
   shopsage import-golden
   ```

   Both write `evaluation/tests.jsonl` (add `--force` to overwrite, `--output PATH` to write
   elsewhere).
3. Check the set against the knowledge base, then evaluate:

   ```
   shopsage check-tests
   shopsage evaluate retrieval
   shopsage evaluate answers
   ```

To try the commands against the example file first, pass
`--tests evaluation/tests.example.jsonl`.
