"""Garder les contraintes de structure vérifiables lors des évolutions futures."""

import ast
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ArchitectureTests(unittest.TestCase):
    def test_training_services_do_not_depend_on_api(self):
        """Seul le CLI assemble le moteur API ; les services SFT restent réutilisables."""

        root = ROOT / "src/supervised_fine_tuning"

        for path in root.rglob("*.py"):
            if path.parent.name == "cli":
                continue

            # Lire le contenu du fichier en mémoire.
            tree = ast.parse(path.read_text(encoding="utf-8"))

            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                elif isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                else:
                    continue

                for module in modules:
                    with self.subTest(path=path.relative_to(ROOT), module=module):
                        self.assertNotIn("api", module.split("."))

    def test_ollama_transport_does_not_import_annotation_or_privacy_services(self):
        """Le transport reste réutilisable indépendamment du domaine clinique."""

        for path in (ROOT / "src/feature_engineering/ollama").glob("*.py"):
            # Lire le contenu du fichier en mémoire.
            tree = ast.parse(path.read_text(encoding="utf-8"))

            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    with self.subTest(path=path.name, module=node.module):
                        parts = (node.module or "").split(".")
                        self.assertNotIn("annotations", parts)
                        self.assertNotIn("privacy", parts)

    def test_common_services_do_not_import_application_layers(self):
        """Les services partagés ne dépendent ni de l'API ni des pipelines métier."""

        for path in (ROOT / "src/common").rglob("*.py"):
            # Lire le contenu du fichier en mémoire.
            tree = ast.parse(path.read_text(encoding="utf-8"))

            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    with self.subTest(path=path.relative_to(ROOT), module=node.module):
                        parts = (node.module or "").split(".")
                        self.assertTrue(set(parts).isdisjoint({"api", "feature_engineering", "supervised_fine_tuning"}))

    def test_one_class_per_file_and_no_nested_definitions(self):
        for directory in (ROOT / "src", ROOT / "tests"):
            for path in directory.rglob("*.py"):
                with self.subTest(path=path.relative_to(ROOT)):
                    # Lire le contenu du fichier en mémoire.
                    tree = ast.parse(path.read_text(encoding="utf-8"))
                    classes = [
                        node
                        for node in ast.walk(tree)
                        if isinstance(node, ast.ClassDef)
                    ]
                    self.assertLessEqual(len(classes), 1)

                    for node in ast.walk(tree):
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            nested = [
                                child
                                for child in ast.walk(node)
                                if child is not node
                                   and isinstance(
                                    child,
                                    (
                                        ast.FunctionDef,
                                        ast.AsyncFunctionDef,
                                        ast.ClassDef,
                                        ast.Lambda,
                                    ),
                                )
                            ]
                            self.assertEqual(
                                nested, [], f"Définition imbriquée dans {node.name}"
                            )

    def test_notebooks_only_orchestrate_source_classes(self):
        for path in (ROOT / "src").rglob("*.ipynb"):
            # Transformer le texte JSON en données utilisables par le programme.
            notebook = json.loads(path.read_text(encoding="utf-8"))
            imports_source = False

            for index, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] != "code":
                    continue

                with self.subTest(path=path.relative_to(ROOT), cell=index):
                    tree = ast.parse("".join(cell["source"]))

                    for node in ast.walk(tree):
                        self.assertNotIsInstance(
                            node,
                            (
                                ast.FunctionDef,
                                ast.AsyncFunctionDef,
                                ast.ClassDef,
                                ast.Lambda,
                                ast.For,
                                ast.While,
                                ast.With,
                                ast.Try,
                            ),
                        )

                        if isinstance(node, ast.ImportFrom) and (
                                node.module or ""
                        ).startswith("src."):
                            imports_source = True

            self.assertTrue(imports_source, f"Aucun service source importé dans {path}")
