import io
import unittest

from terminal_input import MAX_PASTE_CHARS, MAX_STDIN_BYTES, PasteResult, collect_paste, decode_stdin, read_stdin


def reader(*items):
    """Return a read_line that gives each item in turn, raising the ones that are exceptions.

    Reading past the last item fails the test.
    """
    remaining = iter(items)

    def read_line():
        item = next(remaining, AssertionError("read past the last line"))
        if isinstance(item, BaseException):
            raise item
        return item

    read_line.remaining = remaining
    return read_line


def sent(text):
    return PasteResult(text, "sent", "end")


class CollectPasteTests(unittest.TestCase):
    def test_limits_are_one_mebibyte(self):
        self.assertEqual((MAX_PASTE_CHARS, MAX_STDIN_BYTES), (1_048_576, 1_048_576))

    def test_blank_lines_stay_inside_and_go_from_both_ends(self):
        result = collect_paste(reader("", " \t", "one", "", "  ", "two  ", "", "   ", "/end"))
        self.assertEqual(result, sent("one\n\n  \ntwo"))

    def test_indentation_and_inner_trailing_spaces_are_kept(self):
        result = collect_paste(reader("", "    return x  ", "\tdone", "/end"))
        self.assertEqual(result, sent("    return x  \n\tdone"))

    def test_command_lines_are_text(self):
        lines = ["/exit", "/reset", "/language es", "/continue", "/paste"]
        self.assertEqual(collect_paste(reader(*lines, "/end")), sent("\n".join(lines)))

    def test_only_the_exact_end_line_ends_the_paste(self):
        lines = ["/end ", "  /end", "/END", "x /end", "done"]
        self.assertEqual(collect_paste(reader(*lines, "/end")), sent("\n".join(lines)))

    def test_nothing_after_the_end_line_is_read(self):
        read_line = reader("one", "/end", "next message")
        collect_paste(read_line)
        self.assertEqual(list(read_line.remaining), ["next message"])

    def test_empty_and_blank_blocks(self):
        for lines in ([], [""], ["", "   ", "\t"]):
            with self.subTest(lines=lines):
                self.assertEqual(collect_paste(reader(*lines, "/end")), PasteResult(None, "empty", "end"))

    def test_the_limit_counts_joining_newlines(self):
        self.assertEqual(collect_paste(reader("abcde", "/end"), limit=5), sent("abcde"))
        self.assertEqual(collect_paste(reader("abcdef", "/end"), limit=5).status, "too_long")
        self.assertEqual(collect_paste(reader("ab", "cd", "/end"), limit=5), sent("ab\ncd"))
        self.assertEqual(collect_paste(reader("ab", "cde", "/end"), limit=5).status, "too_long")
        # Empty lines cost their newlines, even ones that are trimmed afterwards.
        self.assertEqual(collect_paste(reader("", "", "abc", "/end"), limit=5), sent("abc"))
        self.assertEqual(collect_paste(reader("", "", "", "abc", "/end"), limit=5).status, "too_long")

    def test_the_default_limit(self):
        half = "x" * (MAX_PASTE_CHARS // 2)
        rest = "y" * (MAX_PASTE_CHARS - len(half) - 1)
        self.assertEqual(len(collect_paste(reader(half, rest, "/end")).text), MAX_PASTE_CHARS)
        self.assertEqual(collect_paste(reader(half, rest + "y", "/end")), PasteResult(None, "too_long", "end"))

    def test_an_oversized_paste_is_read_to_its_end_line(self):
        read_line = reader("toolong", "ok", "/reset", "/end ", "/end", "next message")
        self.assertEqual(collect_paste(read_line, limit=5), PasteResult(None, "too_long", "end"))
        self.assertEqual(list(read_line.remaining), ["next message"])

    def test_end_of_input_and_ctrl_c(self):
        for error, status in ((EOFError(), "eof"), (KeyboardInterrupt(), "cancelled")):
            for lines in ([], ["half a paste"]):
                with self.subTest(status=status, lines=lines):
                    self.assertEqual(collect_paste(reader(*lines, error)), PasteResult(None, status, status))

    def test_end_of_input_and_ctrl_c_after_an_overflow(self):
        for error, ended in ((EOFError(), "eof"), (KeyboardInterrupt(), "cancelled")):
            with self.subTest(ended=ended):
                result = collect_paste(reader("toolong", "more", error), limit=5)
                self.assertEqual(result, PasteResult(None, "too_long", ended))

    def test_a_large_paste_is_kept_whole(self):
        # About 1 MB, just under the limit. The collector appends lines and joins them once, so this stays
        # linear (about 3 ms here); the time is measured outside the suite to keep CI free of timing checks.
        lines = ["x" * 51] * 20_000
        result = collect_paste(reader(*lines, "/end"))
        self.assertEqual(len(result.text), 20_000 * 52 - 1)


class StdinTests(unittest.TestCase):
    def test_one_initial_bom_is_dropped(self):
        self.assertEqual(decode_stdin(b"\xef\xbb\xbfHi"), "Hi")
        self.assertEqual(decode_stdin(b"\xef\xbb\xbf\xef\xbb\xbfHi"), "﻿Hi")

    def test_line_endings_become_lf_and_nothing_is_stripped(self):
        self.assertEqual(decode_stdin(b"  one\r\ntwo\rthree\n\r\n  "), "  one\ntwo\nthree\n\n  ")
        self.assertEqual(decode_stdin(b"a\r\r\nb"), "a\n\nb")
        self.assertEqual(decode_stdin(b"no final newline"), "no final newline")
        self.assertEqual(decode_stdin(b""), "")

    def test_chinese_and_emoji_text(self):
        text = "你好，世界 😀\n再见"
        self.assertEqual(decode_stdin(text.encode("utf-8")), text)

    def test_invalid_utf8_is_rejected(self):
        for data in (b"\xff", "é".encode("latin-1"), "Hi".encode("utf-16"), "😀".encode("utf-8")[:2]):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, r"^Piped input is not valid UTF-8\.$"):
                decode_stdin(data)

    def test_the_byte_limit(self):
        self.assertEqual(len(decode_stdin(b"x" * MAX_STDIN_BYTES)), MAX_STDIN_BYTES)
        self.assertEqual(decode_stdin("é".encode("utf-8"), limit=2), "é")
        for data, limit in ((b"x" * (MAX_STDIN_BYTES + 1), MAX_STDIN_BYTES), ("é".encode("utf-8"), 1)):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, r"^Piped input is larger than 1 MiB\.$"):
                decode_stdin(data, limit)

    def test_reading_stops_one_byte_past_the_limit(self):
        stream = io.BytesIO(b"x" * 100)
        with self.assertRaisesRegex(ValueError, "larger than"):
            read_stdin(stream, limit=10)
        self.assertEqual(stream.tell(), 11)
        self.assertEqual(read_stdin(io.BytesIO(b"a\r\nb"), limit=10), "a\nb")


if __name__ == "__main__":
    unittest.main()
