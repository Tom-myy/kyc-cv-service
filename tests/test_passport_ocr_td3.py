import sys
import types
import unittest
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parents[1]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

if "cv2" not in sys.modules:
    sys.modules["cv2"] = types.ModuleType("cv2")

if "numpy" not in sys.modules:
    numpy_stub = types.ModuleType("numpy")
    numpy_stub.ndarray = object
    sys.modules["numpy"] = numpy_stub

from services.passport_ocr import (  # noqa: E402
    _mrz_check_digit,
    _looks_like_td3_line2,
    _normalize_mrz_line,
    _pick_best_td3_pair,
    _score_td3_line2,
    _select_td3_line2_candidates,
    parse_td3_mrz,
)

def make_td3_line1(names: str) -> str:
    line = f"P<UTO{names}"
    return line + ("<" * (44 - len(line)))


def make_td3_line2(
    passport_number: str = "123456789",
    nationality: str = "FRA",
    birth_date: str = "740812",
    sex: str = "F",
    expiry_date: str = "320415",
    optional_data: str = "<<<<<<<<<<<<<<",
) -> str:
    passport_check = _mrz_check_digit(passport_number)
    birth_check = _mrz_check_digit(birth_date)
    expiry_check = _mrz_check_digit(expiry_date)
    optional_check = _mrz_check_digit(optional_data)
    final_payload = (
        passport_number
        + passport_check
        + birth_date
        + birth_check
        + expiry_date
        + expiry_check
        + optional_data
        + optional_check
    )
    final_check = _mrz_check_digit(final_payload)
    return (
        passport_number
        + passport_check
        + nationality
        + birth_date
        + birth_check
        + sex
        + expiry_date
        + expiry_check
        + optional_data
        + optional_check
        + final_check
    )


VALID_LINE2 = make_td3_line2()


class PassportOcrTd3Tests(unittest.TestCase):
    def test_looks_like_td3_line2_accepts_relaxed_noisy_td3_shape(self):
        valid_line1 = make_td3_line1("ERIKSSON<<ANNA<MARIA")
        invalid_dob = VALID_LINE2[:13] + "74O812" + VALID_LINE2[19:]
        invalid_sex = VALID_LINE2[:20] + "X" + VALID_LINE2[21:]

        self.assertEqual(len(valid_line1), 44)
        self.assertEqual(len(VALID_LINE2), 44)
        self.assertTrue(_looks_like_td3_line2(VALID_LINE2))
        self.assertFalse(_looks_like_td3_line2(valid_line1))
        self.assertTrue(_looks_like_td3_line2(invalid_dob))
        self.assertTrue(_looks_like_td3_line2(invalid_sex))
        self.assertFalse(_looks_like_td3_line2(VALID_LINE2[:-1]))

    def test_score_td3_line2_prefers_structured_candidate_over_noisy_one(self):
        noisy_dob = VALID_LINE2[:13] + "74O812" + VALID_LINE2[19:]
        noisy_sex = VALID_LINE2[:20] + "X" + VALID_LINE2[21:]

        self.assertGreater(_score_td3_line2(VALID_LINE2), _score_td3_line2(noisy_dob))
        self.assertGreater(_score_td3_line2(VALID_LINE2), _score_td3_line2(noisy_sex))

    def test_pick_best_td3_pair_requires_valid_line1_and_line2(self):
        line1_a = make_td3_line1("ERIKSSON<<ANNA<MARIA")
        line1_b = make_td3_line1("DOE<<JANE")

        pair = _pick_best_td3_pair([
            {"text": line1_a, "y": 10.0},
            {"text": line1_b, "y": 12.0},
            {"text": VALID_LINE2, "y": 20.0},
        ])

        self.assertEqual(len(pair), 2)
        self.assertTrue(pair[0].startswith("P<"))
        self.assertEqual(pair[1], VALID_LINE2)
        self.assertTrue(_looks_like_td3_line2(pair[1]))

    def test_pick_best_td3_pair_keeps_imperfect_line2_when_it_is_only_candidate(self):
        line1_a = make_td3_line1("ERIKSSON<<ANNA<MARIA")
        line1_b = make_td3_line1("DOE<<JANE")
        noisy_44 = "L898902C36UTO74O8122X1204159ZE184226B<<<<<10"
        normalized_noisy_44 = _normalize_mrz_line(noisy_44)

        pair = _pick_best_td3_pair([
            {"text": line1_a, "y": 10.0},
            {"text": line1_b, "y": 12.0},
            {"text": noisy_44, "y": 20.0},
        ])

        self.assertEqual(len(pair), 2)
        self.assertTrue(pair[0].startswith("P<"))
        self.assertEqual(pair[1], normalized_noisy_44)

    def test_select_td3_line2_candidates_keeps_ranked_noisy_lines(self):
        line1 = make_td3_line1("ERIKSSON<<ANNA<MARIA")
        noisy_44 = "L898902C36UTO74O8122X1204159ZE184226B<<<<<10"
        near_length_noise = "1234567890<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<"

        candidates = _select_td3_line2_candidates([line1, noisy_44, near_length_noise, VALID_LINE2])

        self.assertEqual(candidates[0], VALID_LINE2)
        self.assertIn(noisy_44, candidates)

    def test_parse_td3_mrz_ignores_non_line2_rows(self):
        line1 = make_td3_line1("ERIKSSON<<ANNA<MARIA")
        extra_line1 = make_td3_line1("DOE<<JANE")

        result = parse_td3_mrz("\n".join([line1, extra_line1, VALID_LINE2]))

        self.assertTrue(result["valid"])
        self.assertEqual(result["line2"]["birth_date"], "740812")
        self.assertEqual(result["line2"]["sex"], "F")

    def test_parse_td3_mrz_corrects_ocr_digits_in_line1_names_only(self):
        noisy_line1 = make_td3_line1("ER1K550N<<ANNA<MAR1A")

        result = parse_td3_mrz("\n".join([noisy_line1, VALID_LINE2]))

        self.assertTrue(result["valid"])
        self.assertEqual(result["line1"]["last_name"], "ERIKSSON")
        self.assertEqual(result["line1"]["first_name"], "ANNA MARIA")
        self.assertEqual(result["line2"]["passport_number"], "123456789")
        self.assertEqual(result["line2"]["birth_date"], "740812")

    def test_parse_td3_mrz_cleans_non_letters_from_line1_names(self):
        noisy_line1 = make_td3_line1("YEVHEN44<<YEVHEN<44<4444<444")

        result = parse_td3_mrz("\n".join([noisy_line1, VALID_LINE2]))

        self.assertEqual(result["line1"]["last_name"], "YEVHEN")
        self.assertEqual(result["line1"]["first_name"], "YEVHEN")

    def test_parse_td3_mrz_keeps_original_name_if_cleanup_becomes_empty(self):
        noisy_line1 = make_td3_line1("7777<<7777")

        result = parse_td3_mrz("\n".join([noisy_line1, VALID_LINE2]))

        self.assertEqual(result["line1"]["last_name"], "7777")
        self.assertEqual(result["line1"]["first_name"], "7777")

    def test_parse_td3_mrz_restores_padding_from_repeated_4_noise(self):
        noisy_line1 = make_td3_line1("ERIKSSON4444ANNA<MARIA")

        result = parse_td3_mrz("\n".join([noisy_line1, VALID_LINE2]))

        self.assertEqual(result["line1"]["last_name"], "ERIKSSON")
        self.assertEqual(result["line1"]["first_name"], "ANNA MARIA")

    def test_parse_td3_mrz_restores_padding_from_mixed_4_and_lt_noise(self):
        noisy_line1 = make_td3_line1("ERIKSSON4<4<ANNA<MARIA")

        result = parse_td3_mrz("\n".join([noisy_line1, VALID_LINE2]))

        self.assertEqual(result["line1"]["last_name"], "ERIKSSON")
        self.assertEqual(result["line1"]["first_name"], "ANNA MARIA")

    def test_parse_td3_mrz_does_not_change_line2_numeric_fields_when_restoring_padding(self):
        line1 = make_td3_line1("ERIKSSON<<ANNA<MARIA")
        line2_with_4 = make_td3_line2(optional_data="11114444<<<<<<")

        result = parse_td3_mrz("\n".join([line1, line2_with_4]))

        self.assertEqual(result["line2"]["optional_data"], "11114444")

    def test_parse_td3_mrz_normalizes_passport_number_after_parsing(self):
        line1 = make_td3_line1("ERIKSSON<<ANNA<MARIA")
        noisy_line2 = "6E723888<" + VALID_LINE2[9:]

        result = parse_td3_mrz("\n".join([line1, noisy_line2]))

        self.assertEqual(result["line2"]["passport_number"], "GE723888")

    def test_parse_td3_mrz_normalizes_optional_data_after_parsing(self):
        line1 = make_td3_line1("ERIKSSON<<ANNA<MARIA")
        noisy_optional_data = "2003032607593<"
        noisy_line2 = VALID_LINE2[:28] + noisy_optional_data + VALID_LINE2[42:]

        result = parse_td3_mrz("\n".join([line1, noisy_line2]))

        self.assertEqual(result["line2"]["optional_data"], "2003032607593")

    def test_parse_td3_mrz_preserves_imperfect_line2_instead_of_dropping_it(self):
        line1 = make_td3_line1("ERIKSSON<<ANNA<MARIA")
        noisy_44 = "L898902C36UTO74O8122X1204159ZE184226B<<<<<10"
        normalized_noisy_44 = _normalize_mrz_line(noisy_44)

        result = parse_td3_mrz("\n".join([line1, noisy_44]))

        self.assertFalse(result["valid"])
        self.assertEqual(result["line2"]["passport_number"], normalized_noisy_44[0:9])
        self.assertEqual(result["line2"]["birth_date"], normalized_noisy_44[13:19])
        self.assertEqual(result["line2"]["sex"], normalized_noisy_44[20])

    def test_pick_best_td3_pair_prefers_repeated_valid_line2(self):
        line1 = make_td3_line1("ERIKSSON<<ANNA<MARIA")
        line2_main = make_td3_line2(birth_date="740812", sex="F")
        line2_alt = make_td3_line2(birth_date="741212", sex="F")

        pair = _pick_best_td3_pair([
            {"text": line1, "y": 10.0, "variant": 1},
            {"text": line2_main, "y": 20.0, "variant": 1},
            {"text": line2_main, "y": 21.0, "variant": 2},
            {"text": line2_alt, "y": 20.5, "variant": 3},
        ])

        self.assertEqual(len(pair), 2)
        self.assertEqual(pair[1], line2_main)

    def test_pick_best_td3_pair_returns_no_result_for_two_line1_rows(self):
        line1_a = make_td3_line1("ERIKSSON<<ANNA<MARIA")
        line1_b = make_td3_line1("DOE<<JANE")

        pair = _pick_best_td3_pair([
            {"text": line1_a, "y": 10.0},
            {"text": line1_b, "y": 20.0},
        ])

        self.assertEqual(pair, [])

    def test_pick_best_td3_pair_returns_no_result_for_two_line2_rows(self):
        line2_a = make_td3_line2(birth_date="740812", sex="F")
        line2_b = make_td3_line2(birth_date="741212", sex="M")

        pair = _pick_best_td3_pair([
            {"text": line2_a, "y": 10.0},
            {"text": line2_b, "y": 20.0},
        ])

        self.assertEqual(pair, [])

    def test_pick_best_td3_pair_rejects_too_similar_line_pair(self):
        line1 = make_td3_line1("ERIKSSON<<ANNA<MARIA")
        fake_line2 = "L8" + line1[2:]

        self.assertEqual(len(fake_line2), 44)
        self.assertTrue(_looks_like_td3_line2(fake_line2))

        pair = _pick_best_td3_pair([
            {"text": line1, "y": 10.0},
            {"text": fake_line2, "y": 20.0},
        ])

        self.assertEqual(pair, [])


if __name__ == "__main__":
    unittest.main()



