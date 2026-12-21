"""Exercise training, save, reopen and grounded decoding on disposable databases only."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import closing
import torch
from aria.learning import Learner
from aria.query import Query
from aria.memory import Memory
from aria.reasoning import initialize

ROOT = Path(__file__).resolve().parent


def exercise(db, story, question, engine="auto"):
    raw = (story + "\n").encode()
    with closing(Memory(str(db))) as m:
        with m.batch("story", 0, len(raw)):
            initialize(m.frequency.guard, "{}")
            model = Learner(m, blocks=2)
            model.engine = engine
            model.train_record(raw, "story", 0)
            model.save()
    with closing(Memory(str(db))) as m:
        return Query(Learner(m)).answer(question, grounded=True, trace=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--engine", choices=["window", "reference", "auto"], default="auto"
    )
    engine = parser.parse_args().engine
    torch.set_num_threads(1)
    failures = 0
    torch.manual_seed(557)
    with TemporaryDirectory() as temp:
        for name in ["stories", "extra"]:
            cases = json.loads(
                (ROOT / "examples" / f"{name}.json").read_text(encoding="utf8")
            )
            correct = 0
            for i, (story, q, expected) in enumerate(cases):
                res = exercise(Path(temp) / f"{name}{i}.db", story, q, engine)
                got = res["answer"] or "unknown"
                if got == expected:
                    correct += 1
                else:
                    failures += 1
                    print(name, i + 1, q, repr(expected), repr(got), res["stop"])
            print(f"{name} {correct}/{len(cases)}")

    if failures:
        raise SystemExit(f"{failures} story regressions")


if __name__ == "__main__":
    main()
