import ast
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import csoulgpt.language
import csoulgpt.replies
import csoulgpt.terminal
import local_chat


CORE = ("errors", "language", "prompts", "ollama", "replies")


class CompatibilityModuleTests(unittest.TestCase):
    def test_local_chat_holds_every_package_name_as_the_same_object(self):
        for module in local_chat.MODULES:
            for name, value in vars(module).items():
                if not name.startswith("__"):
                    with self.subTest(module=module.__name__, name=name):
                        self.assertIs(getattr(local_chat, name), value)

    def test_patching_local_chat_reaches_every_module_that_holds_the_name(self):
        original = csoulgpt.replies.stream_reply
        with patch("local_chat.stream_reply") as stream:
            self.assertIs(csoulgpt.replies.stream_reply, stream)
            self.assertIs(csoulgpt.terminal.stream_reply, stream)
        self.assertIs(csoulgpt.replies.stream_reply, original)
        self.assertIs(csoulgpt.terminal.stream_reply, original)
        self.assertIs(local_chat.stream_reply, original)

    def test_patching_a_shared_constant_changes_the_terminal_and_the_core(self):
        with patch("local_chat.APPROVED_LANGUAGES", ("en", "es", "zh", "pt")):
            self.assertEqual(csoulgpt.language.suggested_language("Olá, você está bem? Eu estou muito bem.", "en"), "pt")
            self.assertIn("pt", csoulgpt.terminal.APPROVED_LANGUAGES)
        self.assertEqual(csoulgpt.language.APPROVED_LANGUAGES, ("en", "es", "zh"))
        self.assertIsNone(csoulgpt.language.suggested_language("Olá, você está bem? Eu estou muito bem.", "en"))

    def test_deleting_a_name_from_local_chat_leaves_the_package_intact(self):
        original = local_chat.stream_reply
        del local_chat.stream_reply
        try:
            self.assertIs(csoulgpt.replies.stream_reply, original)
            self.assertIs(csoulgpt.terminal.stream_reply, original)
        finally:
            local_chat.stream_reply = original
        self.assertIs(csoulgpt.terminal.stream_reply, original)

    def test_a_new_name_set_on_local_chat_stays_there(self):
        local_chat.ONLY_HERE = 1
        try:
            self.assertFalse(any(hasattr(module, "ONLY_HERE") for module in local_chat.MODULES))
        finally:
            del local_chat.ONLY_HERE


class CoreSeparationTests(unittest.TestCase):
    def test_the_core_imports_without_the_terminal(self):
        code = (
            "import sys\n"
            + "".join(f"import csoulgpt.{name}\n" for name in CORE)
            + "print(sorted(name for name in ('csoulgpt.terminal', 'terminal_input', 'local_chat') if name in sys.modules))"
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", code], capture_output=True, text=True, cwd=Path(__file__).parent, check=True,
        )
        self.assertEqual(result.stdout.strip(), "[]")

    def test_the_core_neither_prints_nor_reads_input(self):
        for name in CORE:
            path = Path(__file__).with_name("csoulgpt") / f"{name}.py"
            calls = {
                node.func.id for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            }
            with self.subTest(module=name):
                self.assertFalse(calls & {"print", "input"})


if __name__ == "__main__":
    unittest.main()
