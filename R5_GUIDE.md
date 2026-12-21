# ARIA R5 • Integrated training, reasoning and speed improvements

**21 December 2026** — Source update for the original ARIA 2.0 or the exact R4 checkout. Existing checkpoints and training datasets are excluded. The installer does not start training or scan the DB directory.

## Already included in this folder

ARIA2.0 contains the complete source with both R4 and R5 changes. It runs directly without a PC connection or installation. For Git and Kaggle use this entire ARIA2.0 folder, including both .pt files under aria/reasoning/heads. Keep databases outside the repository. The old application database is never included.

| Synthetic CPU test | Original lines/s | Window lines/s | Median paired speedup |
|---|---:|---:|---:|
| 20,000 vocabulary, known words | 5.67 | 9.38 | 1.78× |
| 20,000 vocabulary, mixed | 4.81 | 10.04 | 2.09× |
| 200,000 vocabulary, known words | 1.21 | 6.13 | 5.26× |
| 200,000 vocabulary, mixed | 0.51 | 3.81 | 7.45× |

These are short synthetic CPU measurements. Each line-rate column is its own median across three seeds. The speedup column is the median of three per-seed time ratios. The benchmark includes updates and SQLite commits. It excludes creating synthetic data, warming up, post-run tests and model initialization. See verification for full results.

## Training options

The default --engine auto starts a document in window mode at 4,096 or more registered words and otherwise uses reference. Force --engine window for the accelerated path or --engine reference for per-token projection. The cutover is a heuristic. The engine setting can change on resume. No new checkpoint format is needed for speed mode. The default --gradient-window 32 keeps the previous number of loss terms per optimizer step. --batch-lines 16 controls SQLite commits separately.

The recurrent blocks, graph writes, new words and attention run in their original order. The trainer batches the final vocabulary projections and masks out words unavailable at each prediction. It sums gradients of repeated embedding reads before clipping and reuses spellings only within the current update. CPU retrieval can score only graph candidates. CUDA retains the full retrieval scoring path. This optimization does not skip tokens, drop meaningfully different training examples or shrink the vocabulary.

The batched logits need temporary memory proportional to window length times vocabulary size. When CUDA reports an out-of-memory error, the CLI rolls back, reloads the committed model and tries reference mode before reducing the gradient window. Watch for retry messages. File progress is committed bytes and ETA is extrapolated from byte throughput. A batch of protected edits may have no language loss.

## Kaggle benchmark

Attach the extracted code as an input and open ARIA_R5_Kaggle.ipynb. If multiple copies are attached, set CODE to the exact ARIA2.0 directory. The notebook checks the installation and benchmarks synthetic data. With two available CUDA devices it benchmarks one GPU and two GPUs separately. On a CPU it uses a smaller fixture. Existing checkpoint actions are disabled by default. Only the optional final cell uses your source or copy after you explicitly set ACTION.

From the code directory, the equivalent standalone benchmark commands are below. Choose a new JSON file for each invocation.

```bash
python benchmark_training.py cpu.json
python benchmark_training.py one-gpu.json --devices cuda:0
python benchmark_training.py two-gpu.json --devices cuda:0,cuda:1
```

## Quick test without an existing DB

From the installed project or the included ARIA2.0 folder, use an unused database filename. The fresh option refuses to overwrite an existing file.

```bash
python -B -m unittest discover -s tests -v
python -B check_integration.py
python -B run.py --db demo.db train --fresh --reasoning examples/facts.txt examples/updates.jsonl
python -B run.py --db demo.db ask "Which gate can Nia open?"
python -B run.py --db demo.db chat --grounded --trace
```

Try “Who is the coach of the mentor of the manager of Nia?” and “Where does Priya live?” The sample answers are Tara and New Delhi. Type /exit to finish. To append a file, run train with --reasoning and the complete original list followed by the new file, omitting --fresh. Keep old files unmodified.

## Continuing a Kaggle run

Use the included ARIA2.0 directory in its own working folder. Keep a durable copy of the most recent committed checkpoint. Stop the old writer first. The helper defaults to /kaggle/working/aria_2.db as source and /kaggle/working/aria_2_reasoning.db as destination. Check --help for alternate paths. The script keeps its previous name for compatibility. Use the original order of all 14 datasets. Pass --manifest with one relative filename per line on every invocation if the printed order differs.

```bash
python kaggle_part1.py audit
python kaggle_part1.py prepare
python kaggle_part1.py index
python kaggle_part1.py train
```

- Audit validates source identity, file order, committed byte offsets and the reported minimum of 177,536 committed lines in dataset 3. The latest durable cursor wins. The screen's 180,620 lines might include uncommitted work. A different notebook cursor format is rejected.
- Prepare creates a new SQLite backup, adds the adapter and checks preservation of all existing model tensors and offsets. Run once on a legacy source. Never re-prepare an older snapshot over a newer copy.
- Index optionally scans previously committed text for evidence before new training. It performs no decoder updates. Skipping it leaves past graph and decoder knowledge intact but starts the new evidence ledger empty. Finish interrupted indexing before training.
- Train continues the upgraded copy with two GPUs by default. The CLI commits by batch and does not reproduce the previous notebook's 1% progress UI. Keep the upgraded copy between sessions. Once prepared, resume it with train only. The uploaded archive was verified on CPU. The real Kaggle files and GPUs were not exercised.

For smaller compatible experiments use `resume.py audit`, `resume.py prepare` and `resume.py index` with explicit --db, the original inputs and --out for prepare. Existing upgraded Part 1 copies should be duplicated before use. The new reader supports the previous ten relation rows and appends six on load.

## What runs

- The integrated CLI calls `Learner.train_record(raw_bytes, stream, byte_offset, jsonl=False, window=32)`. For custom training loops call it inside the same Memory.batch as the cursor and Learner.save(). Direct train_document calls remain the low-level language-only API. Unsupported ordinary prose trains the recurrent decoder. Recognized facts can also train causal attention, relation, polarity and candidate ranking objectives.
- Plain lines with recognized corrections, moves or retractions are protected as a unit. Keep each correction on a separate line. Structured JSONL fact rows also use the protected path. They can extend the word registry and learn sparse token adjustments without rewriting previous shared weights. Ordinary language training may still cause forgetting.
- A record like `{"fact":"Priya lives in New Delhi.","scope":"global","version":2,"expires":2000000000}` uses a nonnegative integer version and optional UTC Unix expiry time in seconds. Explicit versions take precedence over unversioned history. The newest version is checked before expiry. Unsupported or ambiguous records do not provide a grounded answer. Incorrect facts marked current cannot be independently verified.
- QA demonstrations can teach new question frames and ordered relation cues if the existing graph uniquely explains the answer. The frozen R3 clause and span models work on narrow English patterns. The graph executor follows up to six supported links. The protected decoder tries the learned adjustment for the final fact including end-of-answer, then falls back to an exact evidence copy if verification fails.
- On an enhanced copy, chat uses evidence for recognized questions and falls back to the language decoder for unrecognized prompts. --grounded requires evidence, --neural-only bypasses it, and --trace displays the path and output method. The ask command queries the evidence ledger directly. Neither arbitrary free-form reasoning nor LLM parity has been established.


## Verification and limits

The package passed 39 unit and integration checks on PyTorch 2.16 CPU. Each engine passed 36/36 known story regressions using fresh temporary checkpoints. The benchmark matched the graph and cursor digests, 96/96 next-token top choices and all 21 grounded answers. The largest absolute average-loss difference was 5.32e-7 or less. Weights were close, with maximum absolute deviation below 2.39e-7. Faster reductions can change floating-point rounding, especially across long runs or on different devices. These results do not establish long-horizon equivalence.

Each of three seeds used 12 measured rows per engine with six rows per commit at 200,000 words, or 16 rows per commit and engine at 20,000 words. The graph has 80 initially linked words with five competing edges each. The additional registered words increase output size but do not simulate a full production graph. Mixed trials include known-word rows, new spellings and evidence ingestion. CPU timing varies with machine load. The workspace has no CUDA GPU, so dual-GPU performance, actual Kaggle ETA, and continuation using the user's live checkpoint remain unverified.

The R4 reasoning limitations still apply. The story set is a regression suite. It cannot establish general language reasoning or parity with a large language model.
