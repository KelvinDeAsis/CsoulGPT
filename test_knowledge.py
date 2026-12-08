import bz2
import io
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from xml.sax.saxutils import escape, quoteattr

import knowledge
from knowledge import (
    EXCERPT_RULE, NO_PACK, Passage, PackError, article_passages, build_pack, clean_wikitext, excerpt_block, find_pack,
    fit_excerpts, fts5_available, iter_pages, lookup, open_pack, pack_status, query_terms, search, sources_note,
    with_excerpts,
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


class BrokenMarkupTests(unittest.TestCase):
    def test_unclosed_comment_runs_to_the_end(self):
        self.assertEqual(clean_wikitext("Before. <!-- one --> Middle. <!-- never\n== Gone ==\nAfter."), "Before. Middle.")

    def test_unclosed_elements_keep_the_text_after_them(self):
        self.assertEqual(clean_wikitext("A <ref>kept words."), "A kept words.")
        self.assertEqual(clean_wikitext("A <gallery>\nkept words."), "A\nkept words.")
        self.assertEqual(clean_wikitext("A <ref>x</ref> B <ref>kept <math>y</math>."), "A B kept.")
        self.assertEqual(clean_wikitext("<gallery> <pre>gone</pre> kept"), "kept")
        self.assertEqual(clean_wikitext("A <ref name=a kept"), "A <ref name=a kept")
        self.assertEqual(clean_wikitext("<a> b <i unfinished"), "b <i unfinished")
        self.assertEqual(clean_wikitext("See [http://a.org x] or [http://b.org y"), "See x or [http://b.org y")

    def test_references_in_any_case_and_self_closing(self):
        self.assertEqual(clean_wikitext('A<ref name="x" /> B<REF>gone</Ref> C<ref name="a/b">gone</ref>.'), "A B C.")
        self.assertEqual(clean_wikitext("<PRE>gone</pre>kept<ref>one <br/> two</ref>."), "kept.")

    def test_unclosed_file_link_drops_only_its_line(self):
        self.assertEqual(
            clean_wikitext("Start. [[File:a.jpg|thumb|A [[view]]\nNext line [[stays]].\n[[Image:b|open\nLast."),
            "Start.\nNext line stays.\nLast.",
        )
        self.assertEqual(clean_wikitext("[[File:a|one [[File:b|two]]\nEnd."), "End.")
        self.assertEqual(clean_wikitext("[[File:a|a caption\nover lines]]Kept."), "Kept.")

    def test_headings_and_parentheses_with_unusual_spaces(self):
        self.assertEqual(article_passages("==\u2003Old\u2003times ==\u2003\nText."), [("Old\u2003times", "Text.")])
        self.assertEqual(clean_wikitext("Rome (\u2003;\u2003) is old\u2003\u2003."), "Rome is old.")


class FindPackTests(TempDirectory):
    def test_precedence(self):
        folder = self.directory / "packs"
        self.assertIsNone(find_pack(environ={}, folder=folder))
        folder.mkdir()
        self.assertIsNone(find_pack(environ={}, folder=folder))
        for name in ("wiki-20261201.sqlite", "wiki-20260101.sqlite", "zzz.txt", "wiki-20269999.sqlite.tmp"):
            (folder / name).write_bytes(b"")
        (folder / "x-folder.sqlite").mkdir()
        self.assertEqual(find_pack(environ={}, folder=folder), folder / "wiki-20261201.sqlite")
        self.assertEqual(find_pack(environ={"CSOULGPT_PACK": ""}, folder=folder), folder / "wiki-20261201.sqlite")
        environ = {"CSOULGPT_PACK": "from-env.sqlite"}
        self.assertEqual(find_pack(environ=environ, folder=folder), Path("from-env.sqlite"))
        self.assertEqual(find_pack("missing.sqlite", environ, folder), Path("missing.sqlite"))

    def test_defaults(self):
        self.assertEqual(knowledge.DEFAULT_PACK_DIR, Path(knowledge.__file__).resolve().parent / "packs")
        with patch.dict(os.environ, {knowledge.PACK_ENV: "env.sqlite"}):
            self.assertEqual(find_pack(), Path("env.sqlite"))


@unittest.skipUnless(fts5_available(), "SQLite has no FTS5")
class LookupTests(TempDirectory):
    def build(self, name="pack.sqlite"):
        pack = self.directory / name
        build_pack(write_dump(self.directory), pack)
        return pack

    def test_lookup_and_status_with_an_awkward_path(self):
        folder = self.directory / "my packs #1 é 蒙"
        folder.mkdir()
        pack = folder / "wiki 100% #2.sqlite"
        build_pack(write_dump(self.directory), pack)
        self.assertEqual(lookup(pack, "Where is Canberra?")[0].title, "Canberra")
        self.assertEqual(len(lookup(pack, "Where is Canberra?", limit=1)), 1)
        self.assertEqual(pack_status(pack), (True, f"Knowledge pack: {pack} (4 articles)"))

    def test_each_lookup_closes_its_own_connection(self):
        pack = self.build()
        opened = []

        def recording(path):
            opened.append(open_pack(path))
            return opened[-1]

        with patch.object(knowledge, "open_pack", recording):
            lookup(pack, "Canberra")
            lookup(pack, "Sydney")
        self.assertEqual(len(opened), 2)
        for db in opened:
            with self.assertRaises(sqlite3.ProgrammingError):
                db.execute("SELECT 1")

    def test_unusable_packs(self):
        missing = self.directory / "missing.sqlite"
        garbage = self.directory / "garbage.sqlite"
        garbage.write_bytes(b"not a database" * 100)
        unindexed = self.directory / "plain.sqlite"  # passes open_pack, but cannot be searched
        with closing(sqlite3.connect(unindexed)) as db:
            db.executescript(
                "CREATE TABLE passages(title, aliases, section, body); CREATE TABLE meta(key, value);"
                "INSERT INTO meta VALUES ('schema_version', '1');"
            )
        for path, message in (
            (None, NO_PACK), (missing, f"No knowledge pack at {missing}."),
            (garbage, "is not a knowledge pack"), (unindexed, "could not be searched"),
        ):
            with self.subTest(path=path):
                with self.assertRaises(PackError) as caught:
                    lookup(path, "Canberra")
                self.assertIn(message, str(caught.exception))
                available, status = pack_status(path)
                self.assertFalse(available)
                self.assertIn(message, status)

    def test_no_pack_message_names_the_ways_to_give_one(self):
        for part in ("packs folder", "--pack PATH", "CSOULGPT_PACK", '"Offline knowledge" in README.md'):
            self.assertIn(part, NO_PACK)


class SourcesNoteTests(unittest.TestCase):
    def test_notes(self):
        found = [Passage("Canberra", "", "x", -1.0), Passage("Australia", "", "y", -1.0)]
        self.assertEqual(
            sources_note(found), "Articles consulted: Canberra; Australia (Simple English Wikipedia, CC BY-SA 4.0)",
        )
        self.assertEqual(sources_note([]), knowledge.NO_SOURCES_NOTE)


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
        self.assertIn("1 passage in", out.getvalue())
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


@unittest.skipUnless(fts5_available(), "SQLite has no FTS5")
class CoverageBoostTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(knowledge.SCHEMA)
        rows = [
            ("One term", "x", "quokka quokka quokka quokka quokka quokka"),
            ("Both terms", "x", "quokka wombat " + "padding " * 5),
            *((f"Wombat {i}", "x", "wombat " + "other " * 30) for i in range(3)),
            *((f"Filler {i}", "x", "unrelated words only here") for i in range(12)),
        ]
        self.db.executemany("INSERT INTO passages(title, aliases, section, body) VALUES (?, '', ?, ?)", rows)

    def titles(self, boost, question="quokka wombats"):
        with patch.object(knowledge, "COVERAGE_BOOST", boost):
            return search(self.db, question, limit=2)

    def test_matching_more_terms_moves_a_passage_up(self):
        plain = self.titles(0)
        boosted = self.titles(0.5)
        self.assertEqual([found.title for found in plain], ["One term", "Both terms"])
        self.assertEqual([found.title for found in boosted], ["Both terms", "One term"])
        # "wombats" is counted through the index's stemming.
        self.assertAlmostEqual(boosted[0].score, plain[1].score * 1.5)
        self.assertAlmostEqual(boosted[1].score, plain[0].score * 1.25)
        self.assertEqual(search(self.db, "quokka wombats", limit=2), boosted)  # the default is 0.5

    def test_zero_leaves_the_bm25_ranking(self):
        rows = self.db.execute(
            "SELECT title, bm25(passages, ?, ?, ?, ?) AS score FROM passages WHERE passages MATCH ? "
            "ORDER BY score, rowid LIMIT 2",
            (*knowledge.BM25_WEIGHTS, '"quokka" OR "wombats"'),
        ).fetchall()
        self.assertEqual([(found.title, found.score) for found in self.titles(0)], rows)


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

    def test_fit_excerpts_reports_only_the_passages_shown(self):
        found = [passage("A", 6), Passage("Empty", "", " ", 0.0), passage("B", 6), passage("C", 6)]
        block, used = fit_excerpts(found, word_budget=8)
        self.assertEqual([item.title for item in used], ["A", "B"])
        self.assertEqual(block, excerpt_block(found, word_budget=8))
        self.assertEqual(fit_excerpts([]), ("", []))
        self.assertEqual(fit_excerpts(found, word_budget=0), ("", []))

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
