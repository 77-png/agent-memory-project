"""Content-addressed, per-instance parser bindings for controlled experiments."""
from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path

from .schema import require


ORIGINAL_ID = "csem-parser-original-08d72e2a"
EXTENDED_ID = "csem-parser-extended-22d4e3cb"
ALLOWED = {
    ORIGINAL_ID: ("artifacts/m6_parser_fix_20261112/task_contract_original.py",
                  "08d72e2a2d7d3fdd8e440a2d3d2932bbb0eb16996a058dcfc880a1c90509e858"),
    EXTENDED_ID: ("csem/task_contract.py",
                  "22d4e3cb3b03c91531f405545a701db4bf3ee790d4b02ea2d667c99f6bc446dc"),
}


@dataclass(frozen=True)
class ParserBinding:
    parser_id: str
    relative_path: str
    sha256: str
    parse_public: object

    def __post_init__(self):
        require(self.parser_id in ALLOWED and callable(self.parse_public), "Invalid parser binding")
        require((self.relative_path, self.sha256) == ALLOWED[self.parser_id], "Parser identity drift")


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bind_parser(repo_root, parser_id, relative_path, expected_sha256):
    """Verify bytes before loading a private module object; never patch globals."""
    require(parser_id in ALLOWED, "Unknown parser id")
    allowed_path, allowed_sha = ALLOWED[parser_id]
    require((relative_path, expected_sha256) == (allowed_path, allowed_sha), "Parser manifest mismatch")
    root = Path(repo_root).resolve(); path = (root / relative_path).resolve()
    require(path.is_file() and path.parent == (root / relative_path).resolve().parent,
            "Parser path missing")
    require(path == (root / allowed_path).resolve() and _sha256(path) == expected_sha256,
            "Parser hash mismatch")
    # A csem.* module name permits the frozen source's relative `.schema` import.
    module_name = "csem._bound_" + parser_id.replace("-", "_")
    spec = importlib.util.spec_from_file_location(module_name, path)
    require(spec is not None and spec.loader is not None, "Parser module cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parse = getattr(module, "parse_public", None)
    require(callable(parse), "Parser contract missing")
    return ParserBinding(parser_id, relative_path, expected_sha256, parse)
