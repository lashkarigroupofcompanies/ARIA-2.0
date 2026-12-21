import json
import sqlite3
import unittest

from aria.reasoning import Evidence, extract, initialize
from aria.reasoning.training import ingest


class Knowledge(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:", isolation_level=None)
        self.addCleanup(self.db.close)
        self.db.execute("BEGIN")
        initialize(self.db, "{}")
        self.reader = Evidence(self.db)
        self.pos = 0

    def add(self, text, scope="global"):
        self.pos += 1
        return ingest(self.db, text.encode(), False, "set", self.pos, scope=scope)[0]

    def teach(self, subject, answer):
        self.pos += 1
        raw = json.dumps({"question": f"Which vault can {subject} access?", "answer": answer})
        return ingest(self.db, raw.encode(), True, "qa", self.pos)[0]

    def ask(self, q):
        return self.reader.ask(q)["answer"]

    def test_collision_and_roles(self):
        self.add("Nia holds Red. Leo holds Blue. Nia lives in Dublin.")
        self.assertEqual(self.ask("What does Leo carry?"), "Blue")
        self.assertEqual(self.ask("Where does Nia live?"), "Dublin")
        self.add("Correction: Nia holds Blue. Correction: Leo holds Red.")
        self.assertEqual(self.ask("What is Nia carrying?"), "Blue")
        self.assertEqual(self.ask("What does Leo hold?"), "Red")
        self.assertEqual(self.ask("Where does Nia live?"), "Dublin")

    def test_history_no_guess(self):
        self.add("Rahul lives in Ahmedabad.")
        self.assertEqual(self.ask("Where did Rahul live before?"), "")
        self.add("Rahul moved to Mumbai. Rahul moved to New Delhi.")
        self.assertEqual(self.ask("Where does Rahul live now?"), "New Delhi")
        self.assertEqual(self.ask("Where did Rahul previously live?"), "Mumbai")
        self.assertEqual(self.ask("Where does Raj live?"), "")

    def test_negative_and_conflict(self):
        self.add("River does not hold Gold. River holds Red.")
        self.assertEqual(self.ask("Does River hold Gold?"), "no")
        self.assertEqual(self.ask("Does River hold Red?"), "yes")
        self.assertEqual(self.ask("Does River hold Blue?"), "")
        self.add("River does not hold Red.")
        self.assertEqual(self.reader.ask("What does River hold?")["stop"], "conflict")

    def test_abstain_and_isolation(self):
        self.add("Nia holds White. Nia holds Grey.")
        self.add("Nia holds Blue.", scope="novel")
        self.assertEqual(self.reader.ask("What does Nia hold?")["stop"], "ambiguous")
        self.assertEqual(self.reader.ask("What does Nia hold?", scope="novel")["answer"], "Blue")
        self.assertEqual(self.reader.ask("How old is Nia?")["stop"], "unknown")
        for line in [
            "Does Ravi hold Pink?",
            "If Nia holds Green.",
            "He lives in Paris.",
            "Nia never holds Gold.",
            "Nia holds Blue or Red.",
            "I live in Pune.",
        ]:
            self.assertFalse(list(extract(line)), line)

    def test_trace_and_missing_link(self):
        self.add("Nia holds a red key.")
        self.assertFalse(self.ask("Which gate can Nia open?"))
        self.add("The red key opens the east gate.")
        r = self.reader.ask("Which gate can Nia open?")
        self.assertEqual(r["answer"], "east gate")
        self.assertEqual([x["evidence"][0]["byte"] for x in r["trace"]], [1, 2])
        self.add("Correction: Nia holds a purple key.")
        self.assertFalse(self.ask("Which gate can Nia open?"))

    def test_geography(self):
        self.add("The capital of France is Paris. Paris is located in Europe.")
        self.assertEqual(self.ask("Where is Paris located?"), "Europe")
        self.assertEqual(self.ask("Which city is the capital of France?"), "Paris")
        self.assertEqual(self.ask("Where is the capital of France located?"), "Europe")
        self.assertEqual(self.ask("Is Paris the capital of France?"), "yes")

    def test_learned_path_held_out(self):
        self.add("Nia holds Red. Red opens East. Leo holds Blue. Blue opens West.")
        self.add("Fran holds Green. Green opens North.")
        probe = "Which vault can Fran access?"
        self.assertEqual(self.teach("Leo", "East"), 0)
        self.assertEqual(self.teach("Nia", "East"), 1)
        self.assertEqual(self.teach("Nia", "East"), 1)
        self.assertFalse(self.ask(probe))
        self.assertEqual(self.teach("Leo", "West"), 1)
        self.assertFalse(self.reader.ask(probe, learned=False)["answer"])
        self.assertEqual(self.ask(probe), "North")
        self.assertEqual(self.reader.ask(probe)["method"], "learned pattern")
        self.assertEqual(self.ask("What vault is accessible by Fran?"), "North")
        self.assertFalse(self.ask("What vault is not accessible by Fran?"))
        self.assertFalse(self.ask("What vault is accessible to Fran?"))
        self.assertFalse(self.ask("Which vault can Fran destroy?"))

    def test_capability_frame_without_specific_vocab(self):
        self.add("Nia holds Red. Red opens East. Leo holds Blue. Blue opens West.")
        self.add("Fran holds Green. Green opens North.")
        for i, (subject, value) in enumerate([("Nia", "East"), ("Leo", "West")]):
            self.reader.teach(f"Which chamber can {subject} unlock?", value, "global", "q", i, 0)
        self.assertEqual(self.ask("What chamber is unlockable by Fran?"), "North")
        self.assertFalse(self.ask("What chamber can unlock Fran?"))

    def test_atomic_transaction(self):
        self.add("Nia holds Purple.")
        self.db.rollback()
        self.assertFalse(
            self.db.execute("SELECT name FROM sqlite_master WHERE name='episodes'").fetchone()
        )
