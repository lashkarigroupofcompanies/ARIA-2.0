"""Guarded continuation of the 14-file ARIA run. Default action is audit only."""

import argparse
import subprocess
import sys
from contextlib import closing
from pathlib import Path

from aria.reasoning import enabled
from aria.reasoning.checkpoint import (
    integrity,
    prepare,
    readonly,
    sources_for,
    summarize,
    validate,
)

ROOT = Path(__file__).resolve().parent
NAMES = (
    "tokenized_Cynaptics_persona-chat.txt",
    "tokenized_OpenAssistant_oasst1.txt",
    "tokenized_blended_skill_talk.txt",
)


def check_progress(db, files):
    if len(files) != 14 or tuple(x.name for x in files[:3]) != NAMES:
        raise ValueError(
            "Expected the same 14 input files with the original first three datasets"
        )
    sources = sources_for(files)
    with closing(readonly(db)) as conn:
        integrity(conn)
        offsets = validate(conn, sources, 1, bind=True)
        summarize(offsets)
        p, _, pos, _ = offsets[2]
        with p.open("rb") as f:
            count = 0
            while f.tell() < pos:
                chunk = f.read(min(1 << 20, pos - f.tell()))
                if not chunk:
                    raise ValueError("File changed while checking progress")
                count += chunk.count(b"\n")
        if count < 177536:
            raise ValueError(
                "Checkpoint predates the reported Dataset 3 line 177536. Restore the newer DB."
            )
        return enabled(conn)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        nargs="?",
        choices=["audit", "prepare", "index", "train"],
        default="audit",
    )
    parser.add_argument(
        "--source", type=Path, default=Path("/kaggle/working/aria_2.db")
    )
    parser.add_argument(
        "--copy", type=Path, default=Path("/kaggle/working/aria_2_reasoning.db")
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("/kaggle/input/datasets/newlife5341/traininig11"),
    )
    parser.add_argument(
        "--manifest", type=Path, help="One filename per line in the original order"
    )
    parser.add_argument("--devices", default="cuda:0,cuda:1")
    parser.add_argument("--batch-lines", type=int, default=16)
    parser.add_argument(
        "--engine", choices=["auto", "window", "reference"], default="auto"
    )
    parser.add_argument("--gradient-window", type=int, default=32)
    args = parser.parse_args()
    if args.manifest:
        files = [
            args.data / x.strip()
            for x in args.manifest.read_text(encoding="utf-8-sig").splitlines()
            if x.strip()
        ]
    else:
        files = sorted(
            args.data.rglob("tokenized_*.txt"), key=lambda p: p.name.casefold()
        )
    for i, p in enumerate(files, 1):
        print(i, p, flush=True)
    if args.source.resolve() == args.copy.resolve():
        raise ValueError("Select a different destination")
    upgraded = args.action in ("train", "index")
    db = args.copy if upgraded else args.source
    if not db.is_file():
        raise FileNotFoundError(db)
    if check_progress(db, files) != upgraded:
        raise ValueError(
            "Expected a prepared copy for index/train or original ARIA DB for audit/prepare"
        )
    if args.action == "prepare":
        prepare(db, args.copy, files)
    elif args.action == "index":
        subprocess.run(
            [sys.executable, ROOT / "resume.py", "index", "--db", db, *files],
            check=True,
        )
    elif args.action == "train":
        subprocess.run(
            [
                sys.executable,
                "-u",
                ROOT / "run.py",
                "--db",
                db,
                "--devices",
                args.devices,
                "train",
                "--reasoning",
                "--epochs",
                "1",
                "--max-width",
                "32",
                "--engine",
                args.engine,
                "--gradient-window",
                str(args.gradient_window),
                "--batch-lines",
                str(args.batch_lines),
                *files,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
