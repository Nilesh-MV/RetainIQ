"""Verify frozen modeling config and locked test metrics match recorded SHA-256 hashes."""
import hashlib
import json

from retainiq.config import PROJECT_ROOT

INTEGRITY_PATH = PROJECT_ROOT / "reports" / "integrity.json"
REQUIRED_FILES = ("reports/frozen.json", "reports/metrics.json")


def test_frozen_and_metrics_hashes_match_integrity_manifest():
    manifest = json.loads(INTEGRITY_PATH.read_text(encoding="utf-8"))
    recorded = manifest["files"]

    for rel_path in REQUIRED_FILES:
        assert rel_path in recorded, f"Missing {rel_path} from {INTEGRITY_PATH}"
        target = PROJECT_ROOT / rel_path
        actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        expected_hash = recorded[rel_path]
        assert actual_hash == expected_hash, (
            f"{rel_path} SHA-256 mismatch: expected {expected_hash}, got {actual_hash}. "
            "Intentional changes require a new commit updating reports/integrity.json."
        )
