"""A small learned query projection over ARIA's existing 3D node features."""

import math
import struct


class Reader:
    def __init__(self, db):
        self.db = db
        row = db.execute("SELECT weights FROM attention_reader WHERE id=1").fetchone()
        self.weights = list(struct.unpack("<18d", row[0])) if row else [0.0] * 18

    def query(self, source, mean):
        features = (*source, *mean)
        projected = tuple(sum(features[i] * self.weights[3*i+j] for i in range(6))
                          for j in range(3))
        return features, projected

    @staticmethod
    def score(query, key):
        return sum(a * b for a, b in zip(query, key)) / math.sqrt(3)

    def outputs(self, query):
        yield None, None, (0., 0., 0.), 0.
        for word_id, token, x, y, z in self.db.execute("SELECT id,token,x,y,z FROM words"):
            key = (x, y, z)
            yield word_id, token, key, self.score(query, key)

    def partition(self, query):
        """Stream the exact softmax normalizer and expected output key."""
        maximum = 0.
        total = 0.
        moment = [0., 0., 0.]
        for _, _, key, score in self.outputs(query):
            if score > maximum:
                scale = math.exp(maximum - score)
                total *= scale
                moment = [v * scale for v in moment]
                maximum = score
            mass = math.exp(score - maximum)
            total += mass
            for i, coordinate in enumerate(key):
                moment[i] += mass * coordinate
        return maximum + math.log(total), tuple(v / total for v in moment)

    def train_next(self, features, query, target):
        log_z, expected = self.partition(query)
        key = (0., 0., 0.) if target is None else self.db.execute(
            "SELECT x,y,z FROM words WHERE id=?", (target,)).fetchone()
        for i, value in enumerate(features):
            for j in range(3):
                self.weights[3*i+j] += 0.05 * value * (key[j]-expected[j]) / math.sqrt(3)
        return log_z - self.score(query, key)

    def save(self):
        self.db.execute("INSERT OR REPLACE INTO attention_reader VALUES (1,?)",
                        (struct.pack("<18d", *self.weights),))
