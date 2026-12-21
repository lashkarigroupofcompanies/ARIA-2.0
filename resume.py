"""ARIA 2.0 copy-only upgrade and optional indexing for an existing training run."""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

import torch

from aria.reasoning.checkpoint import (
    index_prefix,
    integrity,
    prepare,
    readonly,
    sources_for,
    summarize,
    validate,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "prepare", "index"])
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_intermixed_args()
    torch.set_num_threads(1)
    if args.action == "prepare":
        if not args.out:
            parser.error("Choose a new --out path")
        prepare(args.db, args.out, args.files, args.epochs)
        return
    if args.out or not args.db.is_file():
        parser.error("Expected --db with an existing checkpoint")
    sources = sources_for(args.files)
    with closing(readonly(args.db)) as db:
        integrity(db)
        summarize(validate(db, sources, args.epochs, bind=True))
    if args.action == "index":
        with closing(sqlite3.connect(args.db, isolation_level=None)) as db:
            index_prefix(db, sources, args.epochs)
            print("Indexed episodes", db.execute("SELECT count(*) FROM episodes").fetchone()[0])


if __name__ == "__main__":
    main()
