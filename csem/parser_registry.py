"""Per-benchmark parser registry with no implicit cross-environment fallback.

The registry selects a parser by benchmark identity.  It deliberately does not
fall back to AppWorld: an unregistered benchmark fails closed instead of being
interpreted with AppWorld-specific rules.
"""
from dataclasses import dataclass
import hashlib
import inspect
from pathlib import Path
import re

from .schema import require


_BENCHMARK_ID = re.compile(r"[a-z][a-z0-9_-]*\Z")


@dataclass(frozen=True)
class ContractParser:
    benchmark_id: str
    parser_id: str
    parse_public: object
    source_sha256: str | None = None

    def __post_init__(self):
        require(type(self.benchmark_id) is str and _BENCHMARK_ID.fullmatch(self.benchmark_id) is not None,
                "Invalid benchmark parser identity")
        require(type(self.parser_id) is str and bool(self.parser_id) and callable(self.parse_public),
                "Invalid contract parser")
        require(self.source_sha256 is None or (type(self.source_sha256) is str and
                re.fullmatch(r"[0-9a-f]{64}", self.source_sha256) is not None), "Invalid parser source hash")


class ContractParserRegistry:
    def __init__(self, parsers=()):
        self._parsers = {}
        for parser in parsers:
            self.register(parser)

    def register(self, parser):
        require(isinstance(parser, ContractParser), "Invalid parser registration")
        require(parser.benchmark_id not in self._parsers, "Duplicate benchmark parser")
        self._parsers[parser.benchmark_id] = parser
        return parser

    def get(self, benchmark_id):
        require(type(benchmark_id) is str and benchmark_id in self._parsers,
                "No contract parser registered for benchmark")
        return self._parsers[benchmark_id]

    def parse(self, benchmark_id, public_text):
        return self.get(benchmark_id).parse_public(public_text)

    def benchmark_ids(self):
        return tuple(sorted(self._parsers))


def parser_source_sha256(parser):
    """Hash the parser module file when available; never a semantic proof."""
    source_path = inspect.getsourcefile(parser)
    if source_path is not None and Path(source_path).is_file():
        return hashlib.sha256(Path(source_path).read_bytes()).hexdigest()
    return hashlib.sha256(inspect.getsource(parser).encode("utf-8")).hexdigest()


def appworld_parser_registry():
    from .task_contract import parse_public
    return ContractParserRegistry((ContractParser(
        "appworld", "csem-appworld-public-contract-v1", parse_public,
        parser_source_sha256(parse_public)),))


APPWORLD_PARSER_REGISTRY = appworld_parser_registry()

