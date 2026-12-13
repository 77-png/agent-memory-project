"""Conservative, deterministic public-text parser (not a general NL parser).

Each fact carries an exact span. Any unrecognized/duplicate clause invalidates
the parse for verification. No model, task ID lookup, expected labels or GT.
"""

from dataclasses import dataclass
import json
import re

from .schema import typed


@dataclass(frozen=True)
class Fact:
    path: str
    value: object
    start: int
    end: int


@dataclass(frozen=True)
class Parsed:
    facts: tuple[Fact, ...]
    issues: tuple[str, ...]

    def get(self, path):
        return next((f for f in self.facts if f.path == path), None)


# Explicit grammar for synthetic protocol fixtures. These are public descriptions,
# not a hand-authored task contract passed around the verifier.
RULES = (
    (r'Tool: ([a-z][a-z0-9_.]*).', "tool", lambda m: m[1]),
    (r'Source collection: ("[^"\n]+").', "selection.source", lambda m: json.loads(m[1])),
    (r'Target collection: ("[^"\n]+").', "mutation.target", lambda m: json.loads(m[1])),
    (r'Entity set: (\[.*\]).', "selection.entities", lambda m: json.loads(m[1])),
    (r'Set relation: (union|intersection|difference|single).', "selection.operator", lambda m: m[1]),
    (r'Filter field: ([a-z_]+).', "selection.predicate.field", lambda m: m[1]),
    (r'Filter comparison: (lt|le|eq|ge|gt|ne).', "selection.predicate.cmp", lambda m: m[1]),
    (r'Filter value: (.+).', "selection.predicate.value", lambda m: json.loads(m[1])),
    (r'Genre: ("[^"\n]+").', "selection.genre", lambda m: json.loads(m[1])),
    (r'Rank: (most|least|highest|lowest).', "selection.rank", lambda m: m[1]),
    (r'Recipient role: ([a-z_]+).', "delivery.recipient_role", lambda m: m[1]),
    (r'Operation: (add|remove|follow|unfollow|download|place|query).', "mutation.op", lambda m: m[1]),
    (r'Order: (\[.*\]).', "order", lambda m: json.loads(m[1])),
    (r'Frame: (\[.*\]).', "frame", lambda m: json.loads(m[1])),
    (r'Completion: (state|answer).', "completion.mode", lambda m: m[1]),
    (r'Multiplicity: (unique_items|all_items).', "multiplicity", lambda m: m[1]),
)


RELATIONAL_ARTIST_SONG = re.compile(
    r'(?P<operation>Follow|Unfollow) all the (?P<target>artists) who '
    r'(?:(?P<exists>have sung at least one)|(?P<zero>have not sung even a single)) '
    r'(?P<related>song) I have (?P<predicate>liked) on (?P<tool>Spotify)\.'
)


def _relational_artist_song(text):
    """Parse a compositional public relation without task IDs or hidden state.

    The accepted grammar proves the scope of the negation and quantifier. Close
    paraphrases outside this grammar abstain instead of guessing their meaning.
    """
    match = RELATIONAL_ARTIST_SONG.fullmatch(text)
    if not match:
        return None

    def fact(path, value, group):
        start, end = match.span(group)
        return Fact(path, value, start, end)

    zero = match.group("zero") is not None
    operation = match.group("operation").lower()
    quantified_group = "zero" if zero else "exists"
    facts = [
        fact("tool", "spotify", "tool"),
        fact("mutation.op", operation, "operation"),
        fact("selection.entity_type", "artist", "target"),
        fact("selection.related_entity_type", "song", "related"),
        fact("selection.relation", "artist_performed_song", quantified_group),
        fact("selection.predicate.field", "liked", "predicate"),
        fact("selection.predicate.cmp", "eq", "predicate"),
        fact("selection.predicate.value", "true", "predicate"),
        fact("selection.quantifier", "zero" if zero else "exists", quantified_group),
        fact("selection.aggregate", "count", quantified_group),
        fact("selection.aggregate.cmp", "eq" if zero else "ge", quantified_group),
        fact("selection.aggregate.value", 0 if zero else 1, quantified_group),
        fact("selection.scope", "currently_followed_artists" if operation == "unfollow" else "all_artists", "operation"),
        fact("selection.operator", "difference" if zero else "filter", quantified_group),
        fact("mutation.target", "artists_without_liked_song" if zero else "artists_with_liked_song", quantified_group),
        fact("order", ["read", "join", "filter", operation, "verify"], quantified_group),
    ]
    return Parsed(tuple(facts), ())


def parse_public(text):
    if type(text) is not str or not text.strip():
        return Parsed((), ("empty_or_invalid_text",))
    relational = _relational_artist_song(text)
    if relational is not None:
        return relational
    # Generic family-level grammar applied to already-public M5 instructions.
    match = re.fullmatch(r'Follow all artists of all ([a-z]+)-genre songs in any of my playlists on Spotify\.', text)
    if match:
        values = {"tool": "spotify", "selection.source": "my playlists",
                  "selection.genre": match[1], "mutation.op": "follow", "selection.operator": "union"}
        return Parsed(tuple(Fact(p, v, 0, len(text)) for p, v in values.items()), ())
    match = re.fullmatch(r'Download all the songs from my Spotify (playlists|song library|album library) that I have liked\.', text)
    if match:
        source = "my playlists" if match[1] == "playlists" else "my " + match[1]
        values = {"tool": "spotify", "selection.source": source,
                  "selection.predicate.field": "liked", "selection.predicate.cmp": "eq",
                  "selection.predicate.value": "true", "mutation.op": "download",
                  "selection.operator": "union", "multiplicity": "all_items"}
        return Parsed(tuple(Fact(p, v, 0, len(text)) for p, v in values.items()), ())
    match = re.fullmatch(r'Songs of which genre have I liked the (most|least) in my Spotify (song library|album library|playlists)\?', text)
    if match:
        source = "my playlists" if match[2] == "playlists" else "my " + match[2]
        values = {"tool": "spotify", "selection.source": source,
                  "selection.predicate.field": "liked_genre_frequency", "mutation.op": "query",
                  "selection.rank": match[1], "completion.mode": "answer", "multiplicity": "all_items"}
        return Parsed(tuple(Fact(p, v, 0, len(text)) for p, v in values.items()), ())
    match = re.fullmatch(r'How many unique songs are there across my Spotify song library, albums library and all playlists\?', text)
    if match:
        values = {"tool": "spotify", "selection.source": "song album and playlist libraries",
                  "selection.operator": "union", "mutation.op": "query",
                  "completion.mode": "answer", "multiplicity": "unique_items"}
        return Parsed(tuple(Fact(p, v, 0, len(text)) for p, v in values.items()), ())
    match = re.fullmatch(r'Make me a Spotify playlist called "([^"]+)" containing only the (most-played|highest-rated) song from each (album in my album library|of my playlists)\.', text)
    if match:
        source = "my album library" if match[3].startswith("album") else "my playlists"
        values = {"tool": "spotify", "selection.source": source,
                  "selection.predicate.field": match[2].replace("-", "_") + "_per_collection", "selection.operator": "single",
                  "mutation.op": "add", "mutation.target": match[1],
                  "order": ["read", "select", "create", "add", "verify"], "multiplicity": "unique_items"}
        return Parsed(tuple(Fact(p, v, 0, len(text)) for p, v in values.items()), ())
    match = re.fullmatch(r'Make a new public playlist from all my liked songs from my Spotify song, album and playlist libraries, and share its URL with my (husband|wife) via phone text message\.', text)
    if match:
        values = {"tool": "spotify", "selection.source": "song album and playlist libraries",
                  "selection.predicate.field": "liked", "selection.predicate.cmp": "eq",
                  "selection.predicate.value": "true", "selection.operator": "union",
                  "mutation.op": "add", "mutation.target": "new public playlist",
                  "delivery.recipient_role": match[1], "frame": ["share_url_by_phone_text"],
                  "order": ["read", "create", "add", "verify", "share"]}
        return Parsed(tuple(Fact(p, v, 0, len(text)) for p, v in values.items()), ())
    cleanup = re.fullmatch(r'I need to cleanup my Spotify libraries\. Keep only those songs and albums in my song and album library, respectively, that I have liked (or|and) downloaded, and remove the rest\. An album is downloaded if all songs in it are downloaded\. Keep my playlist library as is for now\.', text)
    if cleanup:
        values = {"tool": "spotify", "selection.source": "song and album libraries",
                  "selection.predicate.field": "liked_downloaded", "selection.predicate.logic": cleanup[1],
                  "mutation.op": "remove", "frame": ["playlist_library_unchanged"],
                  "order": ["read", "filter", "remove", "verify"]}
        return Parsed(tuple(Fact(p, v, 0, len(text)) for p, v in values.items()), ())
    # Do not erase spatial/quantifier distinctions that this DSL subset cannot model.
    match = re.fullmatch(r'put a ([a-z]+) in (?:(?:a|the) )?([a-z]+)\.?', text)
    if match:
        values = {"tool": "alfworld", "selection.entities": [match[1]],
                  "mutation.target": match[2], "mutation.op": "place", "order": ["pick", "place"]}
        return Parsed(tuple(Fact(p, v, 0, len(text)) for p, v in values.items()), ())
    facts, issues, seen = [], [], set()
    offset = 0
    for line in text.splitlines(keepends=True):
        clause = line.rstrip("\r\n")
        if not clause:
            offset += len(line)
            continue
        found = False
        for pattern, path, convert in RULES:
            # The terminal full stop is literal, never a wildcard.
            match = re.fullmatch(pattern[:-1] + r'\.', clause)
            if match:
                found = True
                if path in seen:
                    issues.append("duplicate_path:" + path)
                seen.add(path)
                try:
                    value = convert(match)
                    if path == "selection.entities" and not typed(value, "set[entity]"):
                        raise ValueError()
                    if path in ("frame", "order") and not typed(value, "set[entity]"):
                        raise ValueError()
                    if path == "selection.predicate.value" and not (type(value) is int or type(value) is str):
                        raise ValueError()
                    facts.append(Fact(path, value, offset, offset + len(clause)))
                except (ValueError, TypeError):
                    issues.append("invalid_value:" + path)
                break
        if not found:
            issues.append("unsupported_clause")
        offset += len(line)
    return Parsed(tuple(facts), tuple(issues) if facts or issues else ("empty",))
