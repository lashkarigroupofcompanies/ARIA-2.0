# ARIA 2.0 training checklist

Temporary project memory. Read before changing training, indexing or checkpoints. Tick only after recording a passing run. Remove after final verification.

- [ ] **Find the inputs.** On Kaggle, resolve and print the dataset index, corpus files and selected checkpoint before training. Reject missing or ambiguous matches. Both baseline folders contain identical slot filenames, so resolve the node JSON, connection BIN and progress state from one generation.
- [ ] **Keep IDs stable.** Preserve the saved node order used by V2 binary edge indices. Maintain word-to-ID and ID-to-edge-location lookups without scanning the graph per query. Round-trip known IDs, neighbours and weights through save/load and adding new words.
- [ ] **Use both T4s.** The old local accelerator counts devices but selects cuda:0 in both compute paths. In dual-GPU mode require two devices and distribute real transition and drift work. Log tokens, pairs, edges, peak VRAM and elapsed time per device. Compare a small run with a single-device reference, including transitions across shard boundaries and nodes updated by multiple shards.
- [ ] **Bound host RAM and VRAM.** The old trainer calls readlines() before chunking. Stream input, bound candidate-pair and edge batches, and avoid a second full graph during drift, validation or saving. Measure peak process RAM, each GPU's peak, free disk and lines/sec at load, train and save on the larger graph. Retry OOM only from an uncommitted batch, without applying updates twice.
- [ ] **Resume mid-file.** Persist dataset identity/order, epoch, next unread position, boundary context, schedule and reader/optimizer state alongside the graph. Publish one complete checkpoint generation after validation. Interrupt mid-file and during save, then compare resumed training with uninterrupted training for skipped or repeated work.
- [ ] **Validate the actual edge format.** An earlier validator flagged all 64,446,017 directed edges as malformed. Test the decoder and validator against a known-good record and a truncated record first. Check index bounds, edge counts, duplicates and weights read-only. Preserve the original if validation fails.
- [ ] **Recover Kaggle outputs.** Allow space for the current and next checkpoint. Verify the exported files by size/checksum and reload outside the live session. A log-only download after an errored run does not establish recovery.
- [ ] **Prove learning and retention.** Keep 40M and ~98M checkpoints and results frozen. Run the small-text pilot first. Repeat the same epoch-6 probes before and after learning, log retrieved paths and reader choices, and retest old links/answers after new-only training without replay or injected facts.
- [ ] Train causally with next-token cross-entropy. Use learned logits for prediction and graph traversal. Keep edge counts out of logits. Verify that changing positive edge counts alone preserves predictions.

### Fresh decoder pilot audit
- CPU shell test on 32 QA records: failure after the seventh document, restart from the committed byte cursor. Words, edges, cursor and all weights matched uninterrupted training exactly.
- Injected CUDA OOM on CPU exercised rollback/reload/retry. Real dual-T4 execution, transfer cost and peak host RAM still require measurement. Short documents in this check fit both gradient windows.
- Frozen held-out evaluation reports token loss, exact accuracy and novel-token count. Unknown text followed by known punctuation is handled. Two-to-three-block growth preserved the tested reply.
- Current inputs are UTF-8 text (one document per line) or QA JSONL. Check real corpus schemas before the full run. Resume is at record boundaries. Legacy binary imports and legacy reasoning challenge scores remain separate from this fresh decoder pilot.

### Signed retrieval and width pilot
- CPU probes retained 20 distinct prefix anchors and selected a late-ID edge from a 20-neighbour hub by query score. The shortlist is bounded after candidate scoring. Benchmark hub scan cost on Kaggle.
- Verified local negation, bidirectional bridge traversal, signed weak-edge pruning, and opt-in archival/reactivation of singly observed edges. Complex negation and counterfactual QA still require held-out evaluation.
- Held-out validation can trigger 32-to-64 widening at an epoch boundary. Forced-trigger smoke test, pre/post logit tolerance (1e-6), subsequent training, checkpoint reload and skipping completed epochs passed. Measure whether widening helps on representative data.
