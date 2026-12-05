import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.porto.source_provenance import MIGRATION, normalized_ast_sha256, verify_frozen_source


class SourceProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.old_name = "src/porto/08_train_lstm.py"
        self.new_name = "src/porto/train lstm.py"
        self.mapping = {"08_train_lstm.py": "train lstm.py"}
        self.before = 'SOURCE = "08_train_lstm.py"\ndef predict(x):\n    print(f"\\n=== {x} ===")\n    return x * 2\n'
        self.after = self.before.replace("08_train_lstm.py", "train lstm.py").replace("=== ", "").replace(" ===", "")
        self.expected = hashlib.sha256(self.before.encode()).hexdigest()
        self.current = self.root / self.new_name
        self.current.parent.mkdir(parents=True)
        self.current.write_text(self.after, encoding="utf-8")
        archive = self.root / "original.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            handle.writestr(self.old_name, self.before)
        self.manifest = {"basename_mapping": self.mapping, "archive": "original.zip",
                         "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                         "presentation_sources": {self.old_name: {"new_path": self.new_name,
                            "original_sha256": self.expected,
                            "current_sha256": hashlib.sha256(self.current.read_bytes()).hexdigest(),
                            "normalized_ast_sha256": normalized_ast_sha256(self.after, self.mapping)}}}
        self.save()

    def save(self):
        path = self.root / MIGRATION
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_filename_and_print_only_change_is_verified_against_original_bytes(self):
        self.assertEqual(verify_frozen_source(self.root, self.old_name, self.expected), self.current)
        with self.assertRaises(ValueError):
            verify_frozen_source(self.root, self.old_name, "wrong original hash")

    def test_computation_change_fails_even_if_current_hash_in_manifest_is_updated(self):
        self.current.write_text(self.after.replace("x * 2", "x * 3"), encoding="utf-8")
        self.manifest["presentation_sources"][self.old_name]["current_sha256"] = hashlib.sha256(self.current.read_bytes()).hexdigest()
        self.save()
        with self.assertRaisesRegex(ValueError, "computation changed"):
            verify_frozen_source(self.root, self.old_name, self.expected)

    def test_unchanged_files_and_path_escape(self):
        unchanged = self.root / "unchanged.py"
        unchanged.write_bytes(self.before.encode("utf-8"))
        self.assertEqual(verify_frozen_source(self.root, "unchanged.py", self.expected), unchanged)
        self.manifest["presentation_sources"][self.old_name]["new_path"] = "../outside.py"
        self.save()
        with self.assertRaisesRegex(ValueError, "escaped"):
            verify_frozen_source(self.root, self.old_name, self.expected)
