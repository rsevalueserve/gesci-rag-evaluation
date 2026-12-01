import unittest

from rag import config, index_pdf

PAGES = [
    (1, "3 RECRUITMENT AND APPOINTMENT\n3.6 Probation\n3.6.1 Length of Probation\n"
        + "All staff on contracts exceeding 12 months serve a six month probation. " * 3),
    (2, "30 days of the decision the staff member may appeal.\n"
        + "10.1Resignation\nA staff member resigning must give four weeks notice. " * 4),
]


class HeadingTests(unittest.TestCase):
    def test_detects_chapters_and_subsections_of_current_chapter(self):
        self.assertEqual(index_pdf.find_heading("2 DUTIES, RIGHTS AND OBLIGATIONS", None),
                         ("2", "DUTIES, RIGHTS AND OBLIGATIONS"))
        self.assertEqual(index_pdf.find_heading("3.6.1 Length of Probation", "3"),
                         ("3.6.1", "Length of Probation"))
        self.assertEqual(index_pdf.find_heading("10.1Resignation", "10"), ("10.1", "Resignation"))
        self.assertEqual(index_pdf.find_heading("1 1 . INFORMATION AND COMMUNICATION", "10"),
                         ("11", "INFORMATION AND COMMUNICATION"))

    def test_ignores_body_lines_lists_and_other_chapters(self):
        self.assertIsNone(index_pdf.find_heading("30 days of the HR Manager's decision", "9"))
        self.assertIsNone(index_pdf.find_heading("1. Establishing performance guidelines", "7"))
        self.assertIsNone(index_pdf.find_heading("6.1. A personal file shall be opened " + "x" * 80, "1"))
        self.assertIsNone(index_pdf.find_heading("4.2 Salary structure", "3"))


class ChunkSectionsTests(unittest.TestCase):
    def test_chunks_carry_section_metadata_and_header(self):
        chunks = index_pdf.chunk_sections(PAGES)
        by_section = {c["section"]: c for c in chunks}
        self.assertIn("3.6.1", by_section)
        self.assertTrue(by_section["3.6.1"]["text"].startswith(
            "Section 3 RECRUITMENT AND APPOINTMENT\nSection 3.6 Probation\nSection 3.6.1 Length of Probation:"))
        self.assertEqual(by_section["3.6.1"]["page_start"], 1)

    def test_long_sections_are_split_with_overlap(self):
        old = (config.CHUNK_WORDS, config.OVERLAP_WORDS)
        index_pdf.CHUNK_WORDS, index_pdf.OVERLAP_WORDS = 20, 5
        try:
            chunks = [c for c in index_pdf.chunk_sections(PAGES) if c["section"] == "3.6.1"]
        finally:
            index_pdf.CHUNK_WORDS, index_pdf.OVERLAP_WORDS = old
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all("Section 3.6.1 Length of Probation:" in c["text"] for c in chunks))


if __name__ == "__main__":
    unittest.main()
