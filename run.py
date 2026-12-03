"""Shell for fresh ARIA 2.0 training and interactive generation."""

import argparse
import hashlib
import json
import gc
import shutil
import time
from itertools import chain
from pathlib import Path

import torch
from aria.learning import ASK, END, REPLY, Learner, tokenize
from aria.memory import Memory
from aria.query import Query


def record(raw, jsonl):
    text = raw.decode("utf-8").strip()
    if not text:
        return ()
    if jsonl:
        pair = json.loads(text)
        turns = pair if isinstance(pair, list) else [pair]
        return chain.from_iterable(chain([ASK], tokenize(turn["question"]), [REPLY],
                                         tokenize(turn["answer"]), [END]) for turn in turns)
    return chain(tokenize(text), [END])


@torch.inference_mode()
def evaluate_file(model, path, answers_only=False):
    total = correct = count = novel = 0
    with path.open("rb") as f:
        for raw in f:
            previous = states = None
            previous_word = None
            answering = False
            for token in record(raw, path.suffix.lower()==".jsonl"):
                target = model.memory.frequency.lookup(token) or 0
                if previous is not None:
                    logits, states, _, _ = model.step(previous, states, previous_word)
                    if not answers_only or (answering and token != END):
                        total -= logits.log_softmax(0)[target].item()
                        prediction = int(logits.argmax())
                        hit = target != 0 and prediction == target
                        if not target and model.spelling_ready:
                            context = model.spelling_context(states)
                            total += model.spelling.loss(token, context).item()
                            hit = not prediction and model.spelling.generate(context) == token
                        correct += int(hit)
                        novel += int(target == 0)
                        count += 1
                if token == REPLY:
                    answering = True
                elif token in (ASK, END):
                    answering = False
                previous = target
                previous_word = token
    if not count:
        raise ValueError(f"No transitions in {path}")
    return total/count, correct/count, novel, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    parser.add_argument("--devices", default="cpu", help="cpu or cuda:0,cuda:1")
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train")
    train.add_argument("files", nargs="+", type=Path, help="One document per UTF-8 line, or question/answer JSONL")
    train.add_argument("--blocks", type=int, help="Fresh pilot default 2; resume saved depth or explicitly grow")
    train.add_argument("--epochs", type=int, default=1, help="Total passes per file")
    train.add_argument("--batch-lines", type=int, default=16)
    train.add_argument("--gradient-window", type=int, default=32)
    train.add_argument("--validation", type=Path, help="Held-out records for automatic width growth")
    train.add_argument("--max-width", type=int, default=64)
    train.add_argument("--growth-patience", type=int, default=2)
    train.add_argument("--min-improvement", type=float, default=0.001)
    train.add_argument("--prune-below", type=float, default=0.05)
    train.add_argument("--archive-after", type=int, help="Archive single-use edges after this many later transitions")
    chat = modes.add_parser("chat")
    chat.add_argument("--completion", action="store_true")
    chat.add_argument("--trace", action="store_true")
    bridge = modes.add_parser("bridge", help="Link two registered words bidirectionally")
    bridge.add_argument("left")
    bridge.add_argument("right")
    evaluate = modes.add_parser("eval", help="Score held-out documents against a frozen graph")
    evaluate.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    if args.mode != "train" and not Path(args.db).is_file():
        parser.error("Checkpoint does not exist")
    devices = args.devices.split(",")
    if len(set(map(str, map(torch.device, devices)))) != len(devices):
        parser.error("Select distinct devices")
    for name in devices:
        device = torch.device(name)
        if device.type == "cuda" and (device.index is None or device.index >= torch.cuda.device_count()):
            parser.error(f"{name} unavailable; detected {torch.cuda.device_count()} CUDA devices")
    torch.set_num_threads(1)
    memory = Memory(args.db)
    try:
        present = memory.frequency.guard.execute(
            "SELECT 1 FROM sqlite_master WHERE name='decoder'").fetchone()
        saved = present and memory.frequency.guard.execute("SELECT 1 FROM decoder WHERE id=1").fetchone()
        if args.mode == "bridge":
            ids = [memory.frequency.lookup(t) for t in (args.left, args.right)]
            if None in ids or ids[0] == ids[1]:
                parser.error("A bridge needs two distinct registered words")
            key = "bridge:" + ",".join(map(str, sorted(ids)))
            if not memory.offset(key):
                with memory.batch(key, 0, 1):
                    memory.link(*ids, "bridge")
            return
        if args.mode in ("chat", "eval"):
            if not saved:
                parser.error("No trained decoder checkpoint")
            engine = Query(Learner(memory, devices=devices))
            if args.mode == "eval":
                with torch.inference_mode():
                    for path in args.files:
                        loss, accuracy, novel, count = evaluate_file(engine.model, path)
                        print(f"{path.name} tokens={count} loss={loss:.4f} "
                              f"exact_token_accuracy={accuracy:.3f} novel={novel}")
                        if path.suffix.lower()==".jsonl":
                            loss, accuracy, novel, count = evaluate_file(engine.model, path, True)
                            print(f"answer_tokens={count} answer_loss={loss:.4f} answer_accuracy={accuracy:.3f}")
                return
            while True:
                try:
                    prompt = input("ARIA> ").strip()
                except EOFError:
                    break
                if prompt == "/exit":
                    break
                if prompt == "/reset":
                    engine.history.clear()
                elif prompt:
                    try:
                        reply = engine.answer(prompt, dialogue=not args.completion, trace=args.trace)
                    except ValueError as exc:
                        print(exc)
                        continue
                    print(reply if args.trace else reply["answer"] or f"[{reply['stop']}]")
            return
        if min(args.epochs, args.batch_lines, args.gradient_window) < 1:
            parser.error("epochs and batch-lines must be positive")
        depth = args.blocks if args.blocks is not None else (None if saved else 2)
        sources = []
        for path in args.files:
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            sources.append((path, digest))
            print(f"Input {path.resolve()} sha256={digest}")
        print(f"Checkpoint {Path(args.db).resolve()} devices={devices} free_disk={shutil.disk_usage(Path(args.db).parent).free}")
        model = Learner(memory, blocks=depth, devices=devices)
        if (args.growth_patience < 1 or args.min_improvement < 0 or args.max_width < 32
                or args.prune_below < 0 or (args.archive_after is not None and args.archive_after < 1)):
            parser.error("Invalid training maintenance settings")
        validation_hash = ""
        if args.validation:
            with args.validation.open("rb") as file:
                validation_hash = hashlib.file_digest(file, "sha256").hexdigest()
            if validation_hash in {digest for _, digest in sources}:
                parser.error("Validation corpus duplicates training input")
        schedule = hashlib.sha256(repr((sources, validation_hash)).encode()).hexdigest()
        db = memory.frequency.guard
        db.execute("CREATE TABLE IF NOT EXISTS width_schedule (name TEXT PRIMARY KEY,best REAL,stale INTEGER)")
        window = args.gradient_window
        for epoch in range(args.epochs):
            for path, digest in sources:
                stream = f"{path.name}:{digest}:{epoch}"
                with path.open("rb") as f:
                    f.seek(memory.offset(stream))
                    while True:
                        start = f.tell()
                        rows = []
                        for _ in range(args.batch_lines):
                            row = f.readline()
                            if not row:
                                break
                            rows.append(row)
                        if not rows:
                            break
                        begin = time.monotonic()
                        while True:
                            loss = count = 0
                            try:
                                with memory.batch(stream, start, f.tell()):
                                    for row in rows:
                                        value, n = model.train_document(record(row, path.suffix.lower()==".jsonl"), window)
                                        loss += value
                                        count += n
                                    model.save()
                                break
                            except torch.cuda.OutOfMemoryError:
                                if window == 1:
                                    raise
                            # Drop all uncommitted parameters as well as rolled-back graph rows.
                            del model
                            gc.collect()
                            torch.cuda.empty_cache()
                            window = max(1, window//2)
                            print(f"Retry byte={start} with gradient window={window}")
                            model = Learner(memory, blocks=depth, devices=devices)
                        peaks = {d:torch.cuda.max_memory_allocated(d) for d in devices if d.startswith("cuda")}
                        speed = count / max(time.monotonic()-begin, 1e-9)
                        print(f"{path.name} epoch={epoch+1} byte={f.tell()} tokens={count} loss={loss/max(1,count):.4f} tokens/s={speed:.1f} peak_gpu_bytes={peaks}")
            maintenance = f"maintenance:{schedule}:{epoch}"
            if not memory.offset(maintenance):
                with memory.batch(maintenance, 0, 1):
                    removed = memory.prune(args.prune_below, inactive_after=args.archive_after)
                    print(f"Pruned {removed} weak numeric edges")
                    if args.validation:
                        loss, _, _, _ = evaluate_file(model, args.validation)
                        old = db.execute("SELECT best,stale FROM width_schedule WHERE name=?", (schedule,)).fetchone()
                        best, stale = (loss, 0) if old is None or loss < old[0]-args.min_improvement else (old[0], old[1]+1)
                        if stale >= args.growth_patience and 2*model.width <= args.max_width:
                            model.widen()
                            model.save()
                            best, stale = loss, 0
                        db.execute("INSERT OR REPLACE INTO width_schedule VALUES (?,?,?)", (schedule,best,stale))
                        print(f"Validation loss={loss:.4f} width={model.width} stale_epochs={stale}")
    finally:
        memory.close()


if __name__ == "__main__":
    main()
