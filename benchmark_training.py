"""Paired training benchmark. Uses only fresh temporary SQLite files."""

import argparse, json, random, statistics, tempfile, time, sys, hashlib
from contextlib import closing
from pathlib import Path
import torch
from aria.learning import Learner, END, tokenize
from aria.memory import Memory
from aria.reasoning import initialize
from aria.query import Query


def sample_corpus(n, seed, mixed):
    r = random.Random(seed)
    rows = []
    for i in range(n):
        if mixed and i % 4 == 1:
            s = f"Nia{i} holds the amber key. The amber key opens the north gate."
        elif mixed and i % 4 == 2:
            s = f"today we collected rareitem{seed}x{i} from the hill and went to the village for the first time ."
        else:
            s = " ".join(r.choices([f"term{j}" for j in range(80)], k=23))
        rows.append((s + "\n").encode())
    return rows


def sync(devices):
    for name in devices:
        if name.startswith("cuda"):
            torch.cuda.synchronize(name)


def trial(path, engine, rows, vocab, seed, devices, chunk):
    torch.manual_seed(seed)
    with closing(Memory(str(path))) as m:
        db = m.frequency.guard
        with m.batch("seed", 0, 1):
            initialize(db, "{}")
            initial = [f"term{i}" for i in range(80)] + [END]
            initial += tokenize(
                "today we collected from the hill and went to the village for first time . holds the amber key opens north gate"
            )
            m.frequency.encode(initial)
            count = db.execute("SELECT count(*) FROM words").fetchone()[0]
            db.executemany(
                "INSERT INTO words(token,x,y,z) VALUES(?,0,0,0)",
                ((f"filler{i}",) for i in range(vocab - count)),
            )
            # A small, nonempty graph with real competing edges.
            m.add_edges(
                (i, 1 + (i + j) % 80, 1.0) for i in range(1, 81) for j in range(5)
            )
            model = Learner(m, blocks=2, devices=devices)
            model.spelling_ready = True
            model.engine = engine
            model.train_document([*initial[:23], END])
            model.save()
        sync(devices)
        for d in devices:
            if d.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(d)
        begin = time.perf_counter()
        tokens = 0
        loss = 0.0
        pos = 0
        for i in range(0, len(rows), chunk):
            pack = rows[i : i + chunk]
            with m.batch("bench", pos, pos + sum(map(len, pack))):
                for row in pack:
                    v, n, _, _ = model.train_record(row, "bench", pos)
                    tokens += n
                    loss += v
                    pos += len(row)
                model.save()
        sync(devices)
        elapsed = time.perf_counter() - begin
        assert pos == m.offset("bench")
        state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        peak = [
            torch.cuda.max_memory_allocated(d) for d in devices if d.startswith("cuda")
        ]
        graph = hashlib.sha256()
        for table in (
            "words",
            "edges",
            "relations",
            "graph_clock",
            "single_use",
            "episodes",
            "cursors",
        ):
            for row in db.execute(
                f"SELECT * FROM {table} ORDER BY 1,2"
                if table != "graph_clock"
                else "SELECT * FROM graph_clock"
            ):
                graph.update(repr(row).encode())
        reader = Query(model)
        replies = [
            reader.answer(f"Which gate can Nia{i} open?", grounded=True)["answer"]
            for i, row in enumerate(rows)
            if row.startswith(b"Nia")
        ]
        with torch.no_grad():
            held = []
            for i in range(1, 9):
                logits = model.step(i)[0]
                held.append(logits.detach().cpu())
        stats = dict(
            seconds=elapsed,
            lines_s=len(rows) / elapsed,
            tokens_s=tokens / elapsed,
            tokens=tokens,
            loss=loss / tokens,
            peak_bytes=peak,
            graph=graph.hexdigest(),
            answers=replies,
        )
        return stats, state, torch.stack(held)


def compare(args):
    torch.set_num_threads(1)
    devices = args.devices.split(",")
    results = []
    for mixed in [False, True]:
        rows_out = []
        for rep in range(args.repeats):
            seed = 3000 + rep
            rows = sample_corpus(args.lines, seed, mixed)
            with tempfile.TemporaryDirectory() as d:
                outputs = {}
                for name in (
                    ["window", "reference"] if rep % 2 else ["reference", "window"]
                ):
                    outputs[name] = trial(
                        Path(d) / (name + ".db"),
                        name,
                        rows,
                        args.vocab,
                        seed,
                        devices,
                        args.batch_lines,
                    )
                a, s0, l0 = outputs["reference"]
                b, s1, l1 = outputs["window"]
            assert a["tokens"] == b["tokens"] and a["graph"] == b["graph"]
            assert a["answers"] == b["answers"] and all(
                s == "north gate" for s in a["answers"]
            )
            delta = max((s0[k] - s1[k]).abs().max().item() for k in s0)
            logit_error = (l0 - l1).abs().max().item()
            assert torch.isfinite(l0).all() and torch.isfinite(l1).all()
            record = dict(
                seed=seed,
                reference=a,
                window=b,
                speedup=a["seconds"] / b["seconds"],
                max_weight_delta=delta,
                max_logit_delta=logit_error,
                abs_loss_delta=abs(a["loss"] - b["loss"]),
                top1_matches=int(l0.argmax(-1).eq(l1.argmax(-1)).sum()),
            )
            rows_out.append(record)
            print(
                "mixed" if mixed else "known",
                seed,
                round(a["lines_s"], 2),
                round(b["lines_s"], 2),
                round(record["speedup"], 2),
                delta,
                record["abs_loss_delta"],
                flush=True,
            )
        results.append(
            dict(
                mixed=mixed,
                median_ratio=statistics.median(r["speedup"] for r in rows_out),
                trials=rows_out,
            )
        )
    return dict(
        torch=str(torch.__version__),
        python=sys.version,
        vocab=args.vocab,
        devices=devices,
        lines=args.lines,
        batch_lines=args.batch_lines,
        results=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--vocab", type=int, default=200000)
    p.add_argument("--devices", default="cpu")
    p.add_argument("--lines", type=int, default=12)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--batch-lines", type=int, default=6)
    a = p.parse_args()
    if min(a.lines, a.batch_lines, a.repeats) < 1 or a.vocab < 128 or a.out.exists():
        p.error("Use a new output file, positive counts and vocabulary >=128")
    report = compare(a)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
