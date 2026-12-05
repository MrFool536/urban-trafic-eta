"""Resolve archived source hashes after the audited filename/print cleanup."""

import ast
import hashlib
import json
import re
import zipfile
from pathlib import Path

MIGRATION = "results/porto/demo/source_names_no_prefix_20261205/migration.json"


def normalized_ast_sha256(text, mapping):
    for old, new in mapping.items():
        numbered = old.replace("_", " ")
        plain = re.sub(r"^\d{2} ", "", numbered)
        if not re.fullmatch(r"\d{2}_[a-z_]+\.py", old) or new not in (numbered, plain):
            raise ValueError("Unexpected filename migration")

    class Canonical(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, str):
                for old, new in mapping.items():
                    node.value = node.value.replace(old, new)
            return node

        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == "print":
                for child in ast.walk(node):
                    if isinstance(child, ast.Constant) and isinstance(child.value, str):
                        child.value = child.value.replace("=== ", "").replace(" ===", "").replace("===", "")
                for child in ast.walk(node):
                    if isinstance(child, ast.JoinedStr):
                        child.values = [x for x in child.values if not (isinstance(x, ast.Constant) and x.value == "")]
            return node

    tree = Canonical().visit(ast.parse(text))
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def verify_frozen_source(root, name, expected_sha256):
    root = Path(root).resolve()
    name = str(name).replace("\\", "/")

    def local(value):
        path = (root / value).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Source provenance path escaped the project")
        return path

    original = local(name)
    if original.is_file() and hashlib.sha256(original.read_bytes()).hexdigest() == expected_sha256:
        return original
    manifest_file = root / MIGRATION
    if not manifest_file.is_file():
        raise ValueError(f"Frozen source differs: {name}")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    entry = manifest.get("presentation_sources", {}).get(name)
    if not entry or entry["original_sha256"] != expected_sha256:
        raise ValueError(f"No matching archived source proof: {name}")
    current = local(entry["new_path"])
    expected_name = manifest["basename_mapping"].get(original.name, original.name)
    if current.parent != original.parent or current.name != expected_name or current.suffix != ".py":
        raise ValueError("Unexpected source move")
    archive = local(manifest["archive"])
    if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest["archive_sha256"]:
        raise ValueError("Source archive hash differs")
    with zipfile.ZipFile(archive) as handle:
        before = handle.read(name)
    after = current.read_bytes()
    if hashlib.sha256(before).hexdigest() != expected_sha256 or hashlib.sha256(after).hexdigest() != entry["current_sha256"]:
        raise ValueError(f"Archived or current source hash differs: {name}")
    first = normalized_ast_sha256(before.decode("utf-8-sig"), manifest["basename_mapping"])
    second = normalized_ast_sha256(after.decode("utf-8-sig"), manifest["basename_mapping"])
    if first != second or second != entry["normalized_ast_sha256"]:
        raise ValueError(f"Source computation changed: {name}")
    return current
