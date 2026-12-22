"""Resume the existing 14-file R5 run in Kaggle after stopping the old trainer.

    # Optional notebook settings. Defaults use up to two available GPUs.
    ARIA_DEVICES = "auto"  # or pin "cuda:0,cuda:1", "cuda:0", "cpu"
    ARIA_ENGINE = "tune"   # or "stream" to skip calibration, "auto" for old behavior
    ARIA_SAVE_ROWS = 512
    %run -i /kaggle/working/ARIA-2.0/kaggle_fast.py

Only the R5 working file is updated. Back it up before ending the session.
"""

import gc
import hashlib
import importlib
import json
import sys
from contextlib import closing
from datetime import timedelta
from itertools import islice
from pathlib import Path
from time import monotonic

TARGET = Path("/kaggle/working") / "aria_2_reasoning.db"


def _stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _inspect(path, pos, digest):
    """Count binary lines and verify the saved input fingerprint in one scan."""
    stamp = _stamp(path)
    h = hashlib.sha256()
    lines = saved = 0
    last = b""
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
            n = chunk.count(b"\n")
            lines += n
            if pos >= f.tell():
                saved += n
            elif pos > f.tell() - len(chunk):
                saved += chunk.count(b"\n", 0, pos - f.tell())
            last = chunk[-1:]
    if _stamp(path) != stamp or h.hexdigest() != digest:
        raise ValueError(f"Training input changed: {path}")
    lines += int(bool(last) and last != b"\n")
    return lines, lines if pos == stamp[0] else saved, stamp


def _plan(files):
    from kaggle_part1 import NAMES
    from aria.reasoning import enabled
    from aria.reasoning.checkpoint import assert_index_complete, integrity, readonly, validate

    paths = [Path(p).resolve(strict=True) for p in files]
    if len(paths) != 14 or tuple(p.name for p in paths[:3]) != NAMES:
        raise ValueError("Use the original 14 DATA_FILES in training order.")
    if TARGET.is_symlink() or not TARGET.is_file():
        raise FileNotFoundError(f"Restore the latest R5 checkpoint at {TARGET}")
    print(f"Checking {TARGET}", flush=True)
    with closing(readonly(TARGET)) as db:
        integrity(db)
        if not enabled(db):
            raise ValueError("Expected an upgraded R5 checkpoint. Never rename a legacy database.")
        assert_index_complete(db)
        manifest = json.loads(db.execute("SELECT origin FROM reasoning_meta").fetchone()[0])["files"]
        if [name for name, _ in manifest] != [p.name for p in paths]:
            raise ValueError("DATA_FILES differ from the R5 manifest. Check names and order.")
        sources = [(p, row[1]) for p, row in zip(paths, manifest)]
        offsets = validate(db, sources, 1, bind=True)
    info = []
    for i, ((path, _, pos, _), (_, digest)) in enumerate(zip(offsets, sources), 1):
        print(f"Verifying {i}/14 {path.name}", flush=True)
        info.append(_inspect(path, pos, digest))
        if i == 3 and info[-1][1] < 177536:
            raise ValueError("Dataset 3 checkpoint predates line 177,536. Restore the newer DB.")
    return sources, offsets, info


def _display():
    try:
        from IPython.display import Markdown, display
    except ImportError:
        pass
    else:
        panel = display(Markdown("**Training**"), display_id=True)
        if panel is not None:
            return lambda line: panel.update(Markdown(line))
    return lambda line: print(line, flush=True)


def _trial(memory, sample, rows, devices, engine):
    """Warm up two records and time training inside a rollback-only transaction."""
    import torch
    from aria.learning import Learner

    class Discard(Exception):
        pass

    path, stream, pos, _ = sample
    model = Learner(memory, devices=devices)
    model.engine = engine
    byte = pos
    metrics = []

    def sync():
        for name in devices:
            if name != "cpu":
                torch.cuda.synchronize(name)

    try:
        with memory.batch(stream, pos, pos + sum(map(len, rows))):
            for j, row in enumerate(rows):
                if j == 2:
                    sync()
                    start = monotonic()
                value, count, _, _ = model.train_record(
                    row, stream, byte, jsonl=path.suffix.lower() == ".jsonl"
                )
                metrics.append((value, count))
                byte += len(row)
            sync()
            elapsed = max(monotonic() - start, 1e-6)
            raise Discard
    except Discard:
        if memory.offset(stream) != pos:
            raise RuntimeError("Calibration cursor moved.")
    return elapsed, metrics


def _tune(offsets, devices, allow_single):
    """Compare identical upcoming records on an isolated SQLite snapshot."""
    import math
    import sqlite3
    from tempfile import TemporaryDirectory

    import torch
    from aria.memory import Memory
    from aria.reasoning.checkpoint import readonly

    sample = next(s for s in offsets if s[2] < s[3])
    path, _, pos, _ = sample
    with path.open("rb") as f:
        f.seek(pos)
        rows = list(islice(f, 42))
    if len(rows) < 10:
        return "stream", devices
    print(f"Calibrating on a temporary copy | {path.name} | 2 warm-up + {len(rows)-2} timed rows"
          " | excludes checkpoint saves", flush=True)
    choices = [("auto", devices), ("stream", devices)]
    if allow_single and len(devices) > 1:
        choices.append(("stream", devices[:1]))
    best, reference = None, None
    with TemporaryDirectory(dir=TARGET.parent) as folder:
        snapshot = Path(folder) / "trial.db"
        with closing(readonly(TARGET)) as src, closing(sqlite3.connect(snapshot)) as dest:
            src.backup(dest)
        for engine, selected in choices:
            label = f"{engine} on {','.join(selected)}"
            print(f"Checking {label} ...", flush=True)
            try:
                gpu_ids = [int(d.split(":")[1]) for d in selected if d != "cpu"]
                with torch.random.fork_rng(devices=gpu_ids), closing(Memory(str(snapshot))) as memory:
                    elapsed, metrics = _trial(memory, sample, rows, selected, engine)
            except torch.cuda.OutOfMemoryError:
                print(f"Skipping {label} (out of GPU memory)", flush=True)
                continue
            finally:
                gc.collect()
                if devices != ["cpu"]:
                    torch.cuda.empty_cache()
            if not all(math.isfinite(v) for v, n in metrics):
                raise ValueError("Non-finite loss during calibration.")
            if reference is None:
                reference = metrics
            if any(n != m or abs(v-u) > 0.01 * max(1, n)
                   for (v, n), (u, m) in zip(metrics, reference)):
                print(f"Skipping {label} (token count or loss diverged)", flush=True)
                continue
            tokens = sum(n for v, n in metrics[2:])
            print(f"{label} | {(len(rows)-2)/elapsed:.2f} lines/s | {tokens/elapsed:.1f} tokens/s",
                  flush=True)
            if best is None or elapsed < best[0]:
                best = elapsed, engine, selected
    if best is None:
        raise RuntimeError("No configuration fit on the available GPUs.")
    return best[1], best[2]


def train(data_files, devices="auto", max_rows=512, engine="stream"):
    import torch
    from aria.learning import Learner
    from aria.memory import Memory
    from aria.reasoning.checkpoint import assert_index_complete, validate

    if type(max_rows) is not int or max_rows < 1:
        raise ValueError("ARIA_SAVE_ROWS must be a positive integer.")
    if engine not in ("auto", "stream", "tune"):
        raise ValueError("Set ARIA_ENGINE to tune, stream or auto.")
    allow_single = devices == "auto"
    count = torch.cuda.device_count()
    if devices == "auto":
        devices = ("cpu", "cuda:0", "cuda:0,cuda:1")[min(count, 2)]
    if devices not in ("cpu", "cuda:0", "cuda:0,cuda:1"):
        raise ValueError("Set ARIA_DEVICES to auto, cpu, cuda:0 or cuda:0,cuda:1.")
    devices = devices.split(",")
    if devices != ["cpu"] and count < len(devices):
        raise RuntimeError("Selected CUDA devices unavailable.")
    sources, offsets, info = _plan(data_files)
    if all(pos == size for _, _, pos, size in offsets):
        print("Already complete. No training required.", flush=True)
        return

    if engine == "tune":
        engine, devices = _tune(offsets, devices, allow_single)
    print(f"Training {engine} | devices {devices} | one epoch | "
          f"save every {max_rows} rows and each 1%", flush=True)
    show = _display()
    window = 32
    epoch_total = sum(total for total, _, _ in info)
    prior = 0
    with closing(Memory(str(TARGET))) as memory:
        db = memory.frequency.guard
        assert_index_complete(db)
        if validate(db, sources, 1, bind=True) != offsets:
            raise RuntimeError("Another trainer advanced the checkpoint during setup.")
        model = Learner(memory, devices=devices)
        model.engine = engine
        for i, ((path, stream, pos, size), (total, done, stamp)) in enumerate(zip(offsets, info), 1):
            prefix, prior = prior, prior + total
            if done == total:
                continue
            print(f"Dataset {i}/14 {path.name} | saved {done:,} | next line {done+1:,}", flush=True)
            began = monotonic()
            initial = done
            report = file_tokens = 0
            with path.open("rb") as f:
                f.seek(pos)
                while done < total:
                    if stamp != _stamp(path):
                        raise RuntimeError(f"Dataset changed: {path}")
                    milestone = (total * (100 * done // total + 1) + 99) // 100
                    limit = min(max_rows, milestone - done)
                    rows = list(islice(f, limit))
                    end = f.tell()
                    if len(rows) != limit or (done + limit == total and end != size):
                        raise RuntimeError("Input length changed. Stop training.")
                    while True:
                        loss = tokens = 0
                        byte = pos
                        try:
                            with memory.batch(stream, pos, end):
                                for line, row in enumerate(rows, done + 1):
                                    value, n, _, _ = model.train_record(
                                        row, stream, byte, jsonl=path.suffix.lower() == ".jsonl", window=window
                                    )
                                    byte += len(row)
                                    tokens += n
                                    loss += value
                                    now = monotonic()
                                    if now >= report:
                                        elapsed = max(now - began, 1e-6)
                                        rate = (line - initial) / elapsed
                                        eta = timedelta(seconds=int((total-line) / rate))
                                        show(f"Dataset {i}/14 | {100*line/total:.2f}% | "
                                             f"{line:,}/{total:,} processed | saved {done:,} | "
                                             f"next save {done+limit:,} | epoch {prefix+line:,}/{epoch_total:,} | "
                                             f"{rate:.2f} lines/s | {(file_tokens+tokens)/elapsed:.1f} tokens/s | "
                                             f"file ETA {eta}")
                                        report = now + 10
                                if byte != end or stamp != _stamp(path):
                                    raise RuntimeError("Dataset changed during this batch.")
                                model.save()
                            break
                        except torch.cuda.OutOfMemoryError:
                            engine = model.engine
                            if engine == "stream":
                                engine = "auto"
                            elif engine == "auto" and model.last_id >= 4096:
                                engine = "reference"
                            elif window > 1:
                                window //= 2
                            else:
                                raise
                        # The transaction rolled back. Drop all uncommitted weights.
                        del model
                        gc.collect()
                        torch.cuda.empty_cache()
                        print(f"Retry from line {done+1:,} | {engine} | window {window}", flush=True)
                        model = Learner(memory, devices=devices)
                        model.engine = engine

                    if memory.offset(stream) != end:
                        raise RuntimeError("Another trainer moved the cursor.")
                    done, pos = done + limit, end
                    file_tokens += tokens
                    elapsed = max(monotonic() - began, 1e-6)
                    mean = f"{loss/tokens:.4f}" if tokens else "n/a"
                    message = (f"[COMMITTED] {i}/14 {100*done/total:.2f}% | saved {done:,}/{total:,} | "
                               f"{(done-initial)/elapsed:.2f} lines/s | {file_tokens/elapsed:.1f} tokens/s | "
                               f"batch loss {mean}")
                    show(message)
                    if done == milestone or done - initial == limit:
                        print(message, flush=True)
        if any(pos != size for _, _, pos, size in validate(db, sources, 1, bind=True)):
            raise RuntimeError("Unfinished training streams remain.")
    show(f"Training complete | {epoch_total:,} lines | {TARGET}")


def _launch():
    if "DATA_FILES" not in globals():
        raise ValueError("Run Shell 2, then use %run -i with this script.")
    import torch

    old_threads = torch.get_num_threads()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        # Load code from this checkout even after git pull in a live notebook.
        for name in list(sys.modules):
            if name in ("aria", "kaggle_part1") or name.startswith("aria."):
                sys.modules.pop(name, None)
        importlib.invalidate_caches()
        torch.set_num_threads(1)
        train(DATA_FILES, globals().get("ARIA_DEVICES", "auto"),
              globals().get("ARIA_SAVE_ROWS", 512), globals().get("ARIA_ENGINE", "tune"))
    except KeyboardInterrupt:
        print("Stopped. Rerun this cell to resume at the last committed row.", flush=True)
        raise
    finally:
        sys.path.pop(0)
        torch.set_num_threads(old_threads)


if __name__ == "__main__":
    _launch()
