from __future__ import annotations

import unittest

from dictionnaire.question_span_prep import (
    build_preprocess_result,
    extract_candidate_spans_from_question,
)


class TestQuestionSpanPrep(unittest.TestCase):
    def _kept_norms(self, question: str) -> set[str]:
        result = extract_candidate_spans_from_question(question, min_n=1, max_n=6)
        return {span.normalized_text for span in result.kept_spans}

    def test_constraints_detected_and_excluded(self) -> None:
        q = "Which household family 0001 had a last contact after 2021?"
        pre = build_preprocess_result(q)
        constraint_texts = {c.normalized_text for c in pre.constraint_spans}
        self.assertIn("after 2021", constraint_texts)
        self.assertIn("2021", constraint_texts)
        self.assertNotIn("0001", constraint_texts)

        kept = self._kept_norms(q)
        self.assertIn("household family 0001", kept)
        self.assertIn("family 0001", kept)
        self.assertIn("last contact", kept)
        self.assertNotIn("after 2021", kept)
        self.assertNotIn("2021", kept)
        self.assertNotIn("which household family 0001 had a", kept)
        self.assertNotIn("family 0001 had a last contact", kept)

    def test_contact_person_and_label_with_id_survive(self) -> None:
        q = "Who is the contact person for health state record 005?"
        kept = self._kept_norms(q)
        self.assertIn("contact person", kept)
        self.assertIn("state record 005", kept)
        self.assertIn("record 005", kept)
        self.assertNotIn("health state record 005", kept)
        self.assertNotIn("contact person for health state record 005", kept)
        self.assertNotIn("005?", kept)

    def test_before_2020_excluded(self) -> None:
        q = "Which test visit 012 was before 2020?"
        pre = build_preprocess_result(q)
        constraint_texts = {c.normalized_text for c in pre.constraint_spans}
        self.assertIn("before 2020", constraint_texts)

        kept = self._kept_norms(q)
        self.assertIn("test visit 012", kept)
        self.assertNotIn("before 2020", kept)
        self.assertNotIn("2020", kept)
        self.assertNotIn("before 2020?", kept)

    def test_person_name_like_survives(self) -> None:
        q = "Did adam filali have a first contact before 2021?"
        kept = self._kept_norms(q)
        self.assertIn("adam filali", kept)
        self.assertIn("first contact", kept)
        self.assertNotIn("before 2021", kept)
        self.assertNotIn("who is", kept)

    def test_digit_spans_are_tail_id_and_short(self) -> None:
        q = "Is course 00388 free of charge?"
        kept = self._kept_norms(q)
        self.assertIn("course 00388", kept)
        self.assertIn("00388", kept)
        self.assertNotIn("course 00388 free", kept)
        self.assertNotIn("course 00388 free of", kept)

    def test_class_like_mentions_not_destroyed(self) -> None:
        q1 = "Which symptom was recorded for household 0042?"
        kept1 = self._kept_norms(q1)
        self.assertIn("symptom", kept1)
        self.assertIn("household 0042", kept1)
        self.assertNotIn("symptom was recorded for household 0042", kept1)
        self.assertNotIn("0042?", kept1)

        q2 = "How many person records were created after 2022?"
        kept2 = self._kept_norms(q2)
        self.assertIn("person records", kept2)
        self.assertNotIn("after 2022", kept2)
        self.assertNotIn("2022", kept2)
        self.assertNotIn("person records were created after 2022", kept2)
        self.assertNotIn("many person", kept2)


if __name__ == "__main__":
    unittest.main()
