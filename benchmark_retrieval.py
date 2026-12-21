"""Read-only checkpoint benchmark. Run beside run.py or pass --repo."""
import argparse
from collections import OrderedDict
from contextlib import closing
import hashlib
import heapq
from itertools import islice
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np
import torch


def install(model):
    memory = model.memory
    cache = OrderedDict()
    size = 0
    limit = 32 * 1024**2
    kinds = ("sequence", "inhibits", "bridge")
    query = """SELECT target, CASE WHEN weight<0 THEN 1 ELSE 0 END
               FROM edges WHERE source=? AND weight!=0
               UNION ALL SELECT target, CASE kind WHEN 'inhibits' THEN 1 ELSE 2 END
               FROM relations WHERE source=?"""

    def discard(source):
        nonlocal size
        item = cache.pop(source, None)
        if item is not None:
            size -= item[2]

    def neighbors(source):
        nonlocal size
        if source in cache:
            cache.move_to_end(source)
            return cache[source][:2]
        rows = model.db.execute(query, (source, source)).fetchall()
        ids = np.fromiter((r[0] for r in rows), np.int64, len(rows))
        types = np.fromiter((r[1] for r in rows), np.uint8, len(rows))
        cost = ids.nbytes + types.nbytes + 512
        if cost <= limit:
            while size + cost > limit:
                discard(next(iter(cache)))
            cache[source] = ids, types, cost
            size += cost
        return ids, types

    observe, link = memory.observe, memory.link

    def observed(source, target):
        observe(source, target)
        item = cache.get(source)
        if item is not None:
            ids, types, _ = item
            if not np.any((ids == target) & (types == 0)):
                discard(source)

    def linked(source, target, kind):
        link(source, target, kind)
        discard(source)
        if kind == "bridge":
            discard(target)

    memory.observe, memory.link = observed, linked

    @torch.no_grad()
    def retrieve(anchors, context, budget=8):
        if not anchors or budget <= 0:
            return []
        scores = (model.words.weight[:model.last_id+1] @ context).cpu().numpy()

        def hop(prefixes):
            winners = []
            for nodes, relations in prefixes:
                ids, types = neighbors(nodes[-1])
                values = scores[ids]
                for n in nodes:
                    values[ids == n] = -np.inf
                if len(values) > budget:
                    cut = np.partition(values, -budget)[-budget]
                    indexes = np.flatnonzero((values >= cut) & (values > -np.inf))
                else:
                    indexes = np.flatnonzero(values > -np.inf)
                winners.extend((float(values[i]), (nodes+(int(ids[i]),),
                               relations+(kinds[types[i]],))) for i in indexes)
            return [p for _, p in heapq.nlargest(budget, winners)]

        first = hop([((n,), ()) for n in anchors])
        return first + hop(first)

    model.retrieve = retrieve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).parent)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--devices", default="cpu")
    parser.add_argument("--lines", type=int, default=100)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from run import Learner, Memory, record
    torch.set_num_threads(1)
    devices = args.devices.split(",")
    with closing(sqlite3.connect(args.db.resolve().as_uri()+"?mode=ro", uri=True)) as src:
        if src.execute("pragma quick_check").fetchone() != ("ok",):
            raise ValueError("Select a clean checkpoint.")
        if args.data:
            with args.data.open("rb") as f:
                key = args.data.name + ":" + hashlib.file_digest(f, "sha256").hexdigest() + ":0"
                row = src.execute("select next_offset from cursors where stream=?", (key,)).fetchone()
                if row is None:
                    raise ValueError("Dataset does not match checkpoint cursor.")
                f.seek(row[0])
                rows = list(islice(f, args.lines))
        else:
            samples = [b"I live in the city and I like to listen to music.",
                       b"What do you like to do when you have a day off?",
                       b"I never play the guitar but my friend likes to play.",
                       b"The river is near the school and the water is cold."]
            rows = [samples[i % len(samples)] for i in range(args.lines)]
        assert rows
        timings = []
        reference = None
        for fast in (False, True, True, False):
            with closing(Memory(":memory:")) as mem:
                src.backup(mem.frequency.guard)
                torch.manual_seed(12345)
                model = Learner(mem, devices=devices)
                if fast:
                    install(model)
                trace = hashlib.sha256()
                retrieve = model.retrieve

                def traced(*a):
                    paths = retrieve(*a)
                    trace.update(repr(paths).encode())
                    return paths

                model.retrieve = traced
                def sync():
                    for d in devices:
                        if d.startswith("cuda"):
                            torch.cuda.synchronize(d)
                sync()
                start = time.perf_counter()
                loss = count = 0
                with mem.batch("benchmark", 0, 1):
                    for raw in rows:
                        val, n = model.train_document(record(raw, False))
                        loss += val
                        count += n
                    model.save()
                sync()
                speed = count / (time.perf_counter()-start)
                weights = hashlib.sha256()
                for value in model.state_dict().values():
                    weights.update(value.detach().cpu().numpy().tobytes())
                signature = (trace.digest(), weights.digest(), loss, count)
                if reference is None:
                    reference = signature
                timings.append(speed)
                print("candidate" if fast else "original", round(speed,2), "targets/s",
                      "paths/weights/loss/count match", tuple(x==y for x,y in zip(signature,reference)), flush=True)
        print("Speed ratio:", round(sum(timings[1:3])/(timings[0]+timings[3]),2))

if __name__ == "__main__":
    main()

