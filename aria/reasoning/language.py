"""Conservative English guard. Unsupported text still goes to the ordinary LM."""

import re
from dataclasses import dataclass

# Direction is always from the input entity to the answer entity.
RELATIONS = (
    "capital",
    "holds",
    "opens",
    "lives_in",
    "located_in",
    "born_in",
    "works_at",
    "colour",
    "has_pet",
    "speaks",
)
NAME = r"[\w][\w'-]*(?: [\w][\w'-]*){0,3}?"
S, O = f"(?P<s>{NAME})", f"(?P<o>{NAME})"
NEG = r"(?P<neg>not )?"
DO = r"(?:(?:does|did) (?P<neg>not ))?"
FACTS = [
    ("capital", rf"(?:the )?capital(?: city)? of {S} is {NEG}{O}"),
    ("capital", rf"{O} is {NEG}(?:the )?capital(?: city)? of {S}"),
    ("holds", rf"{S} {DO}(?:holds?|carries|carry) (?:an? |the )?{O}"),
    ("opens", rf"(?:the )?{S} {DO}(?:opens?|unlocks?) (?:an? |the )?{O}"),
    ("lives_in", rf"{S} {DO}(?:lives?|resides?) in {O}"),
    ("lives_in", rf"{S} (?P<change>moved|relocated) to {O}"),
    ("located_in", rf"{S} is {NEG}(?:located |situated )?in {O}"),
    ("born_in", rf"{S} was {NEG}born in {O}"),
    ("works_at", rf"{S} {DO}works? (?:at|for) {O}"),
    ("colour", rf"(?:the )?colou?r of {S} is {NEG}{O}"),
    ("has_pet", rf"{S} has a pet (?:named |called )?{O}"),
    ("speaks", rf"{S} {DO}speaks? {O}"),
]
QUESTIONS = [
    ("capital", rf"(?:what is (?:the )?|name the )?capital(?: city)? of {S}"),
    ("capital", rf"which city is (?:the )?capital of {S}"),
    ("holds", rf"what (?:does {S} (?:hold|carry))"),
    ("holds", rf"what is {S} (?:holding|carrying)"),
    ("opens", rf"what does (?:the )?{S} (?:open|unlock)"),
    ("lives_in", rf"where does {S} (?:live|reside)(?: now)?"),
    ("lives_in", rf"where is {S} living"),
    ("born_in", rf"where was {S} born"),
    ("located_in", rf"where is {S}(?: located| situated)?"),
    ("works_at", rf"where does {S} work"),
    ("colour", rf"what colou?r is {S}"),
    ("has_pet", rf"what is the name of {S}'s pet"),
    ("speaks", rf"what language does {S} speak"),
    (
        "holds/opens",
        rf"(?:what|which (?:gate|door|place|room)) can {S} (?:open|unlock|enter)",
    ),
    ("capital/located_in", rf"where is the capital of {S} located"),
    ("lives_in/located_in", rf"which country does {S} live in"),
]
QUESTIONS.sort(key=lambda pair: -len(pair[0].split("/")))
BLOCKED = set(
    """i i'm he she you we they it there them their his her ours mine my your
this that these those who why when where what which how can could does do is are was were
been will has have had might may never no not neither nor isn't doesn't didn't unless if
or and but except said told think maybe possibly probably always often would should did
allegedly doesn't isn't previously formerly used now today tomorrow yesterday""".split()
)


def norm(value):
    return " ".join(value.casefold().split())


def entity(value):
    return bool(re.fullmatch(NAME, value)) and not BLOCKED.intersection(
        norm(value).split()
    )


@dataclass(frozen=True)
class Fact:
    subject: str
    relation: str
    value: str
    negative: bool
    revision: bool
    text: str
    scope: str = "global"
    version: int | None = None
    expires: int | None = None
    retract: bool = False


def extract(text, scope="global"):
    """Require whole declarative sentences. Questions and quotations are excluded."""
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        if len(sentence) > 256 or "?" in sentence:
            continue
        line = " ".join(sentence.rstrip(".!").split())
        override = re.match(r"^(?:correction|update)\s*:\s*", line, re.I)
        if override:
            line = line[override.end() :]
        if re.match(r"we (?:now |actually )?(?:store|keep) ", line, re.I):
            from .heads import span

            value = span(line)
            if value and stored_value(value):
                yield Fact(
                    "inventory", "stores", value, False, bool(override), sentence, scope
                )
            continue
        for relation, pattern in FACTS:
            match = re.fullmatch(pattern, line, re.I)
            if match:
                fields = match.groupdict()
                if entity(fields["s"]) and entity(fields["o"]):
                    yield Fact(
                        fields["s"],
                        relation,
                        fields["o"],
                        bool(fields.get("neg")),
                        bool(override or fields.get("change")),
                        sentence,
                        scope,
                    )
                    break
        else:
            if re.search(
                r"\b(?:mentor\w*|coach\w*|manag\w*|reports?|trains|under)\b", line, re.I
            ):
                from .heads import clause

                result = clause(line)
                if result:
                    who, rel, other, no = result
                    if entity(who) and entity(other):
                        retract = "no longer" in norm(line)
                        yield Fact(
                            who,
                            rel,
                            other,
                            no or retract,
                            bool(override),
                            sentence,
                            scope,
                            retract=retract,
                        )


def stored_value(value):
    return bool(
        re.fullmatch(r"[\w][\w'-]*(?: [\w][\w'-]*){0,15}", value)
    ) and not BLOCKED.intersection(norm(value).split())


def parse_question(text):
    line = " ".join(text.strip().rstrip("?.").split())
    if norm(line) == "what is stored":
        return "inventory", ("stores",), False, None
    steps = chain(line)
    if steps and all(k in ROLES for k in steps[1]):
        return (*steps, False, None)
    for pattern in [
        rf"where did {S} (?:previously )?live(?: previously| before)?",
        rf"where did {S} use to live",
    ]:
        m = re.fullmatch(pattern, line, re.I)
        if m and entity(m["s"]):
            return m["s"], ("lives_in",), True, None
    for rel, pattern in QUESTIONS:
        m = re.fullmatch(pattern, line, re.I)
        if m and entity(m["s"]):
            return m["s"], tuple(rel.split("/")), False, None
    for rel, pattern in [
        ("lives_in", rf"does {S} live in {O}"),
        ("holds", rf"does {S} (?:hold|carry) {O}"),
        ("opens", rf"does {S} (?:open|unlock) {O}"),
        ("capital", rf"is {O} the capital of {S}"),
    ]:
        m = re.fullmatch(pattern, line, re.I)
        if m and entity(m["s"]) and entity(m["o"]):
            return m["s"], (rel,), False, m["o"]
    return None


# New rows are appended so the original ten relation IDs retain their meaning.
RELATIONS += ("mentor", "coach", "manager", "stores", "owns", "borrows")
FACTS.extend(
    [
        ("owns", rf"{S} {DO}owns? (?:an? |the )?{O}"),
        ("borrows", rf"{S} {DO}borrows? (?:an? |the )?{O}"),
        ("mentor", rf"{O} advises {S}"),
        ("manager", rf"{S} is {NEG}supervised by {O}"),
    ]
)
QUESTIONS.extend(
    [
        ("owns", rf"what does {S} own"),
        ("borrows", rf"what does {S} borrow"),
    ]
)
ROLES = {"manager", "mentor", "coach"}


def chain(text):
    """Return subject and ordered cues. Unknown cues require QA supervision."""
    s = norm(text.rstrip("?. "))
    if s.startswith("who is the "):
        words = s[len("who is the ") :].rsplit(" of ", 1)
        if len(words) != 2:
            return None
        names, subject = words
        cues = names.split(" of the ")[::-1]
    elif s.startswith("who is ") and "'s " in s:
        subject, *cues = s[7:].split("'s ")
    elif s.startswith("starting with ") and ", find the " in s:
        subject, tail = s[14:].split(", find the ", 1)
        cues = tail.split(" then the ")
    else:
        return None
    if (
        entity(subject)
        and 1 <= len(cues) <= 6
        and all(re.fullmatch(r"[a-z]+", c) and c not in BLOCKED for c in cues)
    ):
        return subject, tuple(cues)
    return None
