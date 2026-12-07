import bz2
import io
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from xml.sax.saxutils import escape, quoteattr

import knowledge
from knowledge import (
    EXCERPT_RULE, Passage, PackError, article_passages, build_pack, clean_wikitext, excerpt_block, fts5_available,
    iter_pages, open_pack, query_terms, search, with_excerpts,
)


CANBERRA = """{{Infobox city|name=Canberra|map={{location map|x=1}}}}
[[File:x.jpg|thumb|A painting by [[Renoir]]]]
'''Canberra''' is the [[capital city|capital]] of [[Australia]].<ref name="a">A [[source]].</ref><ref name="b" />
It is {{convert|814|km2|sqmi}} in size.<!-- hidden comment -->
{| class="wikitable"
|-
| tablecell
|}
== History ==
* The city was [http://example.org founded] in 1913.
== References ==
Referencetext about Canberra.
=== Books ===
Booktext under references.
== Climate ==
Summers are warm.
[[Category:Capitals in [[Oceania]]]]
"""


def page(title, text="", namespace=0, redirect=None):
    target = f"<redirect title={quoteattr(redirect)} />" if redirect else ""
    return (
        f"<page><title>{escape(title)}</title><ns>{namespace}</ns>{target}"
        f"<revision><text>{escape(text)}</text></revision></page>"
    )


PAGES = (
    page("Canberra", CANBERRA),
    page("Bush Capital", "#REDIRECT [[Canberra]]", redirect="Canberra"),
    page("Lowercase target", "#REDIRECT [[canberra]]", redirect="canberra"),
    page("Talk:Canberra", "Talkword about Canberra.", namespace=1),
    page("Mercury", "'''Mercury''' may mean Mercuryword.\n{{disambiguation}}"),
    page("Sydney", "Sydney is a large city in Australia. It is not Canberra."),
    page("Twin B", "Identical zebrafinch sentence."),
    page("Twin A", "Identical zebrafinch sentence."),
    page("Empty page", "{{stub}}"),
)


def write_dump(directory, name="dump.xml", pages=PAGES):
    xml = (
        '<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/" version="0.11">'
        "<siteinfo><sitename>Wikipedia</sitename></siteinfo>" + "".join(pages) + "</mediawiki>"
    ).encode("utf-8")
    path = Path(directory) / name
    path.write_bytes(bz2.compress(xml) if name.endswith(".bz2") else xml)
    return path


class TempDirectory(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)


class CleanWikitextTests(unittest.TestCase):
    def test_removes_markup_and_keeps_text_and_headings(self):
        plain = clean_wikitext(CANBERRA)
        self.assertTrue(plain.startswith("Canberra is the capital of Australia."), plain)
        for gone in ("Renoir", "painting", "Infobox", "source", "hidden", "tablecell", "Oceania", "{", "[", "'''"):
            self.assertNotIn(gone, plain)
        self.assertIn("It is 814 km2 in size.", plain)
        self.assertIn("== History ==\nThe city was founded in 1913.", plain)

    def test_language_templates_and_empty_parentheses(self):
        self.assertEqual(clean_wikitext("Rome ({{IPA|x}}) is old."), "Rome is old.")
        self.assertEqual(clean_wikitext("Rome ({{IPA|x}}; {{lang|it|Roma}}) is old."), "Rome (Roma) is old.")
        self.assertEqual(clean_wikitext("{{lang-es|Perú}} and {{nowrap|10 km}}"), "Perú and 10 km")

    def test_link_label_may_hold_brackets(self):
        self.assertEqual(clean_wikitext("Italy ([[Help:IPA|[italja]]]) is [[big|large]]."), "Italy ([italja]) is large.")

    def test_piped_links_inside_templates_keep_their_label(self):
        self.assertEqual(clean_wikitext("The {{lang|de|[[Junker (Prussia)|Junkers]]}} won."), "The Junkers won.")
        self.assertEqual(clean_wikitext("About {{nowrap|700 [[Kelvin|K]]}} there."), "About 700 K there.")
        self.assertEqual(clean_wikitext("[[Gold|{{nowrap|pure gold}}]] shines."), "pure gold shines.")

    def test_namespaced_links_after_characters_that_lowercase_longer(self):
        before = "İ" * 40  # "İ".lower() is two characters, so positions in lowercased text would drift
        self.assertEqual(clean_wikitext(f"{before} [[File:x.jpg|A [[view]]]] stays."), f"{before} stays.")
        self.assertEqual(clean_wikitext(f"{before} kept. [[File:x.jpg|never closed [[view]] lost."), f"{before} kept.")

    def test_self_closing_dropped_tag_does_not_swallow_text(self):
        self.assertEqual(clean_wikitext("A <source /> kept <source>gone</source>."), "A kept.")


class IterPagesTests(TempDirectory):
    def test_plain_and_compressed_yield_article_pages_only(self):
        plain = list(iter_pages(write_dump(self.directory)))
        packed = list(iter_pages(write_dump(self.directory, "dump.xml.bz2")))
        self.assertEqual(plain, packed)
        titles = [title for title, _, _ in plain]
        self.assertIn("Canberra", titles)
        self.assertNotIn("Talk:Canberra", titles)
        self.assertEqual([target for title, target, _ in plain if title == "Bush Capital"], ["Canberra"])


class ArticlePassagesTests(unittest.TestCase):
    def test_lead_first_and_reference_sections_skipped(self):
        parts = article_passages(clean_wikitext(CANBERRA))
        self.assertEqual([section for section, _ in parts], ["", "History", "Climate"])
        self.assertNotIn("Referencetext", str(parts))
        self.assertNotIn("Booktext", str(parts))

    def test_chunks_end_at_sentences_within_the_word_limits(self):
        sentences = [f"Number {i} has exactly six words." for i in range(60)]
        parts = article_passages(" ".join(sentences))
        self.assertGreater(len(parts), 1)
        for _, text in parts[:-1]:
            self.assertGreaterEqual(len(text.split()), knowledge.CHUNK_WORDS)
        for _, text in parts:
            self.assertLessEqual(len(text.split()), knowledge.CHUNK_MAX_WORDS)
            self.assertTrue(text.endswith("."))
        self.assertEqual(" ".join(text for _, text in parts), " ".join(sentences))

    def test_over_long_sentence_is_cut_at_the_maximum(self):
        words = [f"w{i}" for i in range(250)]
        parts = article_passages("Short one. " + "Long " + " ".join(words) + ".")
        sizes = [len(text.split()) for _, text in parts]
        self.assertEqual(sizes, [2, 120, 120, 11])

    def test_limits_follow_the_module_constants(self):
        with patch.object(knowledge, "CHUNK_WORDS", 3), patch.object(knowledge, "CHUNK_MAX_WORDS", 4):
            parts = article_passages("One two three. Four five. Six.")
        self.assertEqual([text for _, text in parts], ["One two three.", "Four five. Six."])


class QueryTermTests(unittest.TestCase):
    def test_stopwords_duplicates_and_contractions(self):
        self.assertEqual(query_terms("What is the capital, CAPITAL of Iceland's north?"), ["capital", "iceland", "north"])
        self.assertEqual(query_terms("Which element has the symbol W?"), ["element", "symbol", "w"])

    def test_term_limit_punctuation_and_unicode(self):
        self.assertEqual(len(query_terms(" ".join(f"term{i}" for i in range(30)))), knowledge.MAX_QUERY_TERMS)
        self.assertEqual(query_terms("?! ... ___ \"'"), [])
        self.assertEqual(query_terms(""), [])
        self.assertEqual(query_terms("Złóty 蒙古"), ["złóty", "蒙古"])


@unittest.skipUnless(fts5_available(), "SQLite has no FTS5")
class PackTests(TempDirectory):
    def build(self, dump_name="dump-20261201.xml.bz2", pack_name="pack.sqlite"):
        dump = write_dump(self.directory, dump_name)
        pack = self.directory / pack_name
        return dump, pack, build_pack(dump, pack)

    def open(self, pack):
        db = open_pack(pack)
        self.addCleanup(db.close)
        return db

    def test_stats_and_meta(self):
        dump, pack, stats = self.build()
        self.assertEqual(
            {key: stats[key] for key in ("articles", "passages", "redirects", "aliases", "skipped")},
            {"articles": 4, "passages": 6, "redirects": 2, "aliases": 2, "skipped": 2},
        )
        self.assertIn("seconds", stats)
        meta = dict(self.open(pack).execute("SELECT key, value FROM meta"))
        self.assertEqual(meta["schema_version"], "1")
        self.assertEqual(meta["source"], dump.name)
        self.assertEqual(meta["source_sha1"], __import__("hashlib").sha1(dump.read_bytes()).hexdigest())
        self.assertEqual(meta["source_size"], str(dump.stat().st_size))
        self.assertEqual(meta["dump_date"], "20261201")
        self.assertTrue(meta["built_at"].endswith("+00:00"))
        self.assertEqual((meta["articles"], meta["passages"], meta["redirects"]), ("4", "6", "2"))
        self.assertEqual(meta["licence"], "CC BY-SA 4.0")
        self.assertEqual(meta["attribution"], knowledge.ATTRIBUTION)
        self.assertEqual(sorted(path.name for path in self.directory.iterdir()), [dump.name, pack.name])

    def test_dump_without_a_date(self):
        _, pack, _ = self.build("dump.xml")
        self.assertEqual(self.open(pack).execute("SELECT value FROM meta WHERE key = 'dump_date'").fetchone()[0], "")

    def test_refuses_to_overwrite(self):
        dump, pack, _ = self.build()
        before = pack.read_bytes()
        with self.assertRaises(FileExistsError):
            build_pack(dump, pack)
        self.assertEqual(pack.read_bytes(), before)

    def test_failed_build_leaves_no_file(self):
        dump = self.directory / "broken.xml"
        dump.write_text("<mediawiki><page><title>x</title>", encoding="utf-8")
        with self.assertRaises(Exception):
            build_pack(dump, self.directory / "pack.sqlite")
        self.assertEqual([path.name for path in self.directory.iterdir()], ["broken.xml"])

    def test_progress_is_reported(self):
        calls = []
        with patch.object(knowledge, "PROGRESS_EVERY", 2):
            build_pack(write_dump(self.directory), self.directory / "p.sqlite", progress=lambda *c: calls.append(c))
        self.assertEqual([articles for articles, _ in calls], [2, 4])

    def test_redirect_names_find_the_target_article(self):
        _, pack, _ = self.build()
        db = self.open(pack)
        for name in ("Bush Capital", "lowercase target"):
            found = search(db, name)
            self.assertEqual((found[0].title, found[0].section), ("Canberra", ""), name)
        aliases = db.execute("SELECT aliases FROM passages WHERE aliases != ''").fetchall()
        self.assertEqual(aliases, [("Bush Capital; Lowercase target",)])

    def test_title_match_ranks_first_with_one_passage_per_article(self):
        _, pack, _ = self.build()
        found = search(self.open(pack), "Where is Canberra?", limit=5)
        self.assertEqual([passage.title for passage in found], ["Canberra", "Sydney"])
        self.assertLess(found[0].score, found[1].score)
        self.assertIsInstance(found[0], Passage)
        self.assertIn("Canberra", found[0].text + found[0].title)

    def test_skipped_pages_are_not_searchable(self):
        _, pack, _ = self.build()
        db = self.open(pack)
        for word in ("Mercuryword", "Talkword", "Referencetext", "Renoir"):
            self.assertEqual(search(db, word), [], word)

    def test_ties_keep_insertion_order(self):
        _, pack, _ = self.build()
        db = self.open(pack)
        for _ in range(3):
            found = search(db, "zebrafinch")
            self.assertEqual([passage.title for passage in found], ["Twin B", "Twin A"])
            self.assertEqual(found[0].score, found[1].score)
        self.assertEqual([passage.title for passage in search(db, "zebrafinch", limit=1)], ["Twin B"])

    def test_empty_punctuation_and_unicode_queries(self):
        _, pack, _ = self.build()
        db = self.open(pack)
        for question in ("", "   ", "?!\"'*()", "the of and", "蒙古的首都是哪里？", "¿Dónde está Zürich?", 'a "NEAR(" AND'):
            self.assertEqual(search(db, question), [], question)
        self.assertEqual(search(db, "Cánberra history")[0].title, "Canberra")
        self.assertEqual(search(db, "Canberra", limit=0), [])

    def test_pack_is_read_only(self):
        _, pack, _ = self.build()
        with self.assertRaises(sqlite3.OperationalError):
            self.open(pack).execute("DELETE FROM meta")

    def test_open_rejects_other_files(self):
        text = self.directory / "notes.txt"
        text.write_text("not a database", encoding="utf-8")
        other = self.directory / "other.sqlite"
        with closing(sqlite3.connect(other)) as db:
            db.execute("CREATE TABLE things(name)")
        for path in (text, other, self.directory / "missing.sqlite"):
            with self.assertRaises(PackError, msg=path.name):
                open_pack(path)
        self.assertFalse((self.directory / "missing.sqlite").exists())
        with patch.object(knowledge, "fts5_available", return_value=False):
            with self.assertRaisesRegex(PackError, "FTS5"):
                open_pack(other)

    def test_command_line(self):
        dump = write_dump(self.directory)
        pack = str(self.directory / "cli.sqlite")
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(knowledge.main(["build", str(dump), pack]), 0)
            self.assertEqual(knowledge.main(["search", pack, "Canberra", "--limit", "1"]), 0)
        self.assertIn("4 articles, 6 passages", out.getvalue())
        self.assertIn("\n1. Canberra", out.getvalue())
        self.assertIn("[score ", out.getvalue())
        self.assertIn("1 passages in", out.getvalue())
        with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as stop:
            knowledge.main(["build", str(dump), pack])
        self.assertEqual(stop.exception.code, 1)
        self.assertIn("already exists", errors.getvalue())


@unittest.skipUnless(fts5_available(), "SQLite has no FTS5")
class LeadBoostTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(knowledge.SCHEMA)
        rows = [
            ("Body article", "History", "quokka alpha beta gamma"),  # shorter, so slightly better on bm25 alone
            ("Lead article", "", "quokka alpha beta gamma delta epsilon zeta"),
            *((f"Filler {i}", "", "unrelated words only here") for i in range(8)),
        ]
        self.db.executemany("INSERT INTO passages(title, aliases, section, body) VALUES (?, '', ?, ?)", rows)

    def test_lead_outranks_a_slightly_better_body_passage(self):
        with patch.object(knowledge, "LEAD_BOOST", 1.0):
            plain = search(self.db, "quokka")
        self.assertEqual([found.title for found in plain], ["Body article", "Lead article"])
        self.assertLess(plain[1].score * knowledge.LEAD_BOOST, plain[0].score)  # the gap is within the boost
        boosted = search(self.db, "quokka")
        self.assertEqual([found.title for found in boosted], ["Lead article", "Body article"])
        self.assertAlmostEqual(boosted[0].score, plain[1].score * knowledge.LEAD_BOOST)
        self.assertAlmostEqual(boosted[1].score, plain[0].score)


def passage(title, words, prefix="w"):
    return Passage(title, "", " ".join(f"{prefix}{i}" for i in range(words)), -1.0)


class ExcerptTests(unittest.TestCase):
    def test_block_format(self):
        block = excerpt_block([Passage("A", "", "First fact.", -2.0), Passage("B", "S", "Second\nfact.", -1.0)])
        self.assertEqual(
            block,
            "Encyclopedia excerpts (Simple English Wikipedia):\n[1] A: First fact.\n[2] B: Second fact.\n"
            "End of excerpts.",
        )

    def test_word_budget_cuts_the_last_excerpt(self):
        block = excerpt_block([passage("A", 6, "a"), passage("B", 6, "b"), passage("C", 6, "c")], word_budget=8)
        self.assertIn("[1] A: a0 a1 a2 a3 a4 a5\n[2] B: b0 b1…\nEnd of excerpts.", block)
        self.assertNotIn("[3]", block)

    def test_exact_budget_has_no_ellipsis_or_empty_excerpt(self):
        block = excerpt_block([passage("A", 6, "a"), passage("B", 6, "b")], word_budget=6)
        self.assertNotIn("…", block)
        self.assertNotIn("[2]", block)

    def test_nothing_to_show(self):
        self.assertEqual(excerpt_block([]), "")
        self.assertEqual(excerpt_block([Passage("A", "", "  ", 0.0)]), "")
        self.assertEqual(excerpt_block([passage("A", 3)], word_budget=0), "")

    def test_with_excerpts_adds_rule_and_block_without_mutating(self):
        reminder = {"role": "system", "content": "Reply in English only."}
        messages = [
            {"role": "system", "content": "Base."},
            {"role": "user", "content": "Earlier?"},
            {"role": "assistant", "content": "Yes."},
            reminder,
            {"role": "user", "content": "Now?"},
        ]
        original = [dict(message) for message in messages]
        found = [passage("A", 3)]
        result = with_excerpts(messages, found)
        self.assertEqual(messages, original)
        self.assertEqual(result[0]["content"], "Base. " + EXCERPT_RULE)
        self.assertEqual(result[1:4], original[1:4])
        self.assertEqual(result[4]["content"], excerpt_block(found) + "\n\nNow?")
        self.assertEqual([message["role"] for message in result], [message["role"] for message in original])
        self.assertEqual(sum(EXCERPT_RULE in message["content"] for message in result), 1)

    def test_with_excerpts_reminder_after_the_user_message(self):
        messages = [
            {"role": "system", "content": "Base."},
            {"role": "user", "content": "Now?"},
            {"role": "system", "content": "Reminder."},
        ]
        result = with_excerpts(messages, [passage("A", 3)])
        self.assertTrue(result[1]["content"].endswith("\n\nNow?"))
        self.assertEqual(result[2], messages[2])

    def test_with_excerpts_without_passages_changes_nothing(self):
        messages = [{"role": "system", "content": "Base."}, {"role": "user", "content": "Hi"}]
        result = with_excerpts(messages, [])
        self.assertEqual(result, messages)
        self.assertIsNot(result, messages)


if __name__ == "__main__":
    unittest.main()
