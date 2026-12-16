"""
Comprehensive regression tests for all Ni6 tester remark fixes (TC-001 through TC-167).
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import cv2
import pytest

from app.config.verification_config import verification_settings
from app.dto.error_codes import DocumentErrorCode
from app.helper.deepface_helper import DeepfaceHelper
from app.services.document_preprocessing_service import get_document_preprocessing_service
from app.services.extractors.qwen_bank_statement_extractor import QwenBankStatementExtractor
from app.services.extractors.qwen_passport_extractor import QwenPassportExtractor
from app.services.face_extraction_service import FaceExtractionError, FaceExtractionService
from app.services.helpers.address_component_parser import get_address_component_parser
from app.services.sequential_bank_statement_service import SequentialBankStatementService
from app.services.sequential_passport_service import SequentialPassportService
from app.utils.date_parser import parse_date_to_mariadb
from app.utils.string_matching import fuzzy_match_names, normalize_for_matching

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = REPO_ROOT / "scripts" / "test_data"


# ============================================================================
# 1. Error Codes & Config Regression Tests
# ============================================================================

def test_new_error_codes_defined():
    assert DocumentErrorCode.QUALITY_CHECK_FAILED == "QUALITY_CHECK_FAILED"
    assert DocumentErrorCode.PASSPORT_INCOMPLETE == "PASSPORT_INCOMPLETE"
    assert DocumentErrorCode.SELFIE_MULTIPLE_FACES == "SELFIE_MULTIPLE_FACES"
    assert DocumentErrorCode.BANK_STATEMENT_FUTURE_DATE == "BANK_STATEMENT_FUTURE_DATE"
    assert DocumentErrorCode.BANK_STATEMENT_MISSING_DATE == "BANK_STATEMENT_MISSING_DATE"
    assert verification_settings.face_match_threshold == 70.0


# ============================================================================
# 2. Name Matching (Token Order, Salutations, Prefix Truncation)
# ============================================================================

def test_name_matching_swapped_order_and_truncation():
    # Exact match with leading title
    assert fuzzy_match_names("MAUNG SHEIN", "Mr. Maung Shein") >= 0.99
    # Reversed first/last name order MUST pass (TC-133, TC-134)
    assert fuzzy_match_names("MAUNG SHEIN", "Shein Maung") >= 0.99
    # Single complete name token (TC-118, TC-126, TC-130 with trailing MR.)
    assert fuzzy_match_names("MAUNG SHEIN", "Mr. Maung") >= 0.70
    assert fuzzy_match_names("MAUNG SHEIN", "MAUNG MR.") >= 0.70
    assert fuzzy_match_names("MAUNG SHEIN", "Shein") >= 0.70
    # Truncated short prefix MUST fail < 70% (TC-119, TC-123, TC-127, TC-131)
    assert fuzzy_match_names("MAUNG SHEIN", "Mr. Mau") < 0.70
    assert fuzzy_match_names("MAUNG SHEIN", "Maun") < 0.70
    # Completely different holder MUST fail (TC-120, TC-128)
    assert fuzzy_match_names("MAUNG SHEIN", "Mr. Toe") < 0.70
    # Lineage markers stripped cleanly
    assert fuzzy_match_names("MANOGARAN S/O THANABALAN", "MANOGRAN THANABALAN") >= 0.85
    assert normalize_for_matching("MAUNG MR.") == "maung"


# ============================================================================
# 3. Date Parser & Address Country Parser
# ============================================================================

def test_date_parser_two_digit_years_and_incomplete_strings():
    assert str(parse_date_to_mariadb("01/08/26 to 31/08/26")) == "2026-08-31"
    assert str(parse_date_to_mariadb("21/09/26")) == "2026-09-21"
    assert str(parse_date_to_mariadb("30-09-26")) == "2026-09-30"
    # Incomplete year-less or day-less strings must NOT invent today's date (TC-037)
    assert parse_date_to_mariadb("August - August") is None
    assert parse_date_to_mariadb("2026-08") is None


def test_address_parser_preserves_explicit_foreign_country():
    parser = get_address_component_parser()
    # Customer lives in Singapore while bank_country hint is Thailand (TC-055, TC-080)
    res = parser.parse_address("BLK 29 MARINE CRESCENT #11-25 SINGAPORE 440029", country_hint="TH")
    assert res["address_country"]["value"] == "SG"
    assert res["address_postal"]["value"] == "440029"

    # Valid Thai address with province -> address_country = TH (TC-036)
    res_th = parser.parse_address(
        "79 Lam Sai, Wang Noi, Phra Nakhon Si Ayutthaya, 13170", country_hint="TH"
    )
    assert res_th["address_state"]["value"] == "Phra Nakhon Si Ayutthaya"
    assert res_th["address_country"]["value"] == "TH"

    # Erased province ("Phra Nakhon Si 13170") -> unidentifiable country (TC-052, TC-077, TC-156)
    res_erased = parser.parse_address(
        "79 Lam Sai, Wang Noi, Phra Nakhon Si 13170", country_hint="TH"
    )
    assert res_erased["address_state"] is None
    assert res_erased["address_country"] is None

    # Myanmar address with region/state ("Yangon") without postal code -> address_country = MM (TC-136)
    res_mm = parser.parse_address(
        "199/200 မော်တိုင်းရီး, Bang Na Tai, Bang Na Yangon", country_hint="MM"
    )
    assert res_mm["address_state"]["value"] == "Yangon"
    assert res_mm["address_country"]["value"] == "MM"


# ============================================================================
# 4. Bank Statement Extractor & Validations
# ============================================================================

def test_qwen_bank_extractor_response_cleaning():
    ext = QwenBankStatementExtractor.__new__(QwenBankStatementExtractor)
    # 1) Bank footer address must NEVER leak into customer_address (TC-051, TC-076, TC-155)
    raw_missing_cust = """{
        "bank_name": "Krung Thai Bank",
        "bank_country": "TH",
        "bank_address": "35 Sukhumvit Road, Klong Toey Nua, Wattana, Bangkok 10110",
        "account_holder_name": "MAUNG MR.",
        "customer_address": null,
        "account_number": "12****123",
        "currency": "THB",
        "statement_date": "2026-08-21"
    }"""
    parsed = ext._parse_llm_response(raw_missing_cust)
    assert parsed["customer_address"]["value"] is None
    assert parsed["account_holder_name"]["value"] == "MAUNG"
    # Masked account number preserved so downstream validator flags BANK_STATEMENT_ACCOUNT_MASKED
    assert parsed["account_number"]["value"] == "12****123"

    # 2) Even if LLM copies bank_address into customer_address, identical address is nulled
    raw_copied_bank_addr = """{
        "bank_name": "Krung Thai Bank",
        "bank_country": "TH",
        "bank_address": "35 Sukhumvit Road, Wattana, Bangkok 10110",
        "account_holder_name": "AUNG KYAW THURA",
        "customer_address": "35 Sukhumvit Road, Wattana, Bangkok 10110",
        "account_number": "12O0958",
        "currency": "THB",
        "statement_date": "2026-08-21"
    }"""
    parsed2 = ext._parse_llm_response(raw_copied_bank_addr)
    assert parsed2["customer_address"]["value"] is None
    assert parsed2["account_number"]["value"] == "12O0958"


def test_bank_statement_sharpness_gate_on_real_fixtures():
    import fitz

    svc = SequentialBankStatementService.__new__(SequentialBankStatementService)
    from app.core.logger import get_logger
    svc.logger = get_logger()

    # Blurry image & PDF statements must fail sharpness gate (TC-037, TC-062, TC-151)
    for rel in ["user_037/bankstatement.JPG", "user_0151/bankstatement.JPG"]:
        b = (TEST_DATA / rel).read_bytes()
        passed, val = svc._check_bank_statement_sharpness(b, b, is_pdf=False)
        assert not passed and val < 12.0

    b_pdf_blur = (TEST_DATA / "user_062/bankstatement.pdf").read_bytes()
    doc = fitz.open(stream=b_pdf_blur, filetype="pdf")
    img_blur = doc[0].get_pixmap(matrix=fitz.Matrix(2.0, 2.0)).tobytes("jpeg")
    doc.close()
    passed_pdf, val_pdf = svc._check_bank_statement_sharpness(img_blur, b_pdf_blur, is_pdf=True)
    assert not passed_pdf and val_pdf < 12.0

    # Good, dark, and low-resolution readable statements must pass sharpness gate
    for rel, is_pdf in [
        ("user_036/bankstatement.JPEG", False),
        ("user_045/bankstatement.JPG", False),
        ("user_070/bankstatement.pdf", True),
    ]:
        b = (TEST_DATA / rel).read_bytes()
        if is_pdf:
            d = fitz.open(stream=b, filetype="pdf")
            ib = d[0].get_pixmap(matrix=fitz.Matrix(2.0, 2.0)).tobytes("jpeg")
            d.close()
        else:
            ib = b
        ok, val = svc._check_bank_statement_sharpness(ib, b, is_pdf=is_pdf)
        assert ok and val >= 12.0


def test_bank_statement_document_validations():
    @dataclass
    class DummyBankInfo:
        swift_code: str = "KRTHTHBK"
        country: str = "TH"

    dummy_lookup = MagicMock()
    dummy_lookup.lookup_by_name.side_effect = lambda name, country=None: (
        DummyBankInfo() if "krung" in (name or "").lower() else None
    )

    svc = SequentialBankStatementService.__new__(SequentialBankStatementService)
    from app.core.logger import get_logger
    svc.logger = get_logger()

    orig_ref = verification_settings.reference_date
    try:
        verification_settings.reference_date = "2026-09-15"
        with patch(
            "app.core.key_injection.bank_database_lookup.get_bank_database_lookup",
            return_value=dummy_lookup,
        ):
            base = {
                "extraction_method": "qwen3_vl_direct",
                "account_number_extraction_method": "qwen3_vl_direct",
                "bank_name": "Krungthai Bank",
                "bank_country": "TH",
                "account_holder_name": "MAUNG SHEIN",
                "address": "BLK 29 MARINE CRESCENT SINGAPORE 440029",
                "address_country": "SG",
                "account_number": "8830536148",
                "currency": "THB",
                "statement_date": "2026-08-31",
            }
            # 1) Valid statement (including differing address_country SG vs bank_country TH: TC-055/080)
            ok, err, _ = svc.perform_document_specific_validations(dict(base), {})
            assert ok and err is None

            # 2) Missing statement_date -> Fail (TC-056, TC-081, TC-157)
            d_nodate = {**base, "statement_date": None}
            ok, err, _ = svc.perform_document_specific_validations(d_nodate, {})
            assert not ok and "statement_date" in err

            # 3) Future statement_date -> Fail (TC-058, TC-083)
            d_future = {**base, "statement_date": "21/09/26"}
            ok, err, _ = svc.perform_document_specific_validations(d_future, {})
            assert not ok and "future" in err.lower()

            # 4) Stale statement_date (>90 days) -> Fail (TC-057, TC-082, TC-158)
            d_old = {**base, "statement_date": "2026-05-01"}
            ok, err, _ = svc.perform_document_specific_validations(d_old, {})
            assert not ok and "too old" in err.lower()

            # 5) Masked account number -> Fail (TC-048, TC-073, TC-153)
            d_mask = {**base, "account_number": "12****123"}
            ok, err, res = svc.perform_document_specific_validations(d_mask, {})
            assert not ok and "masked" in err.lower()
            assert res["error_code"] == DocumentErrorCode.BANK_STATEMENT_ACCOUNT_MASKED

            # 6) Non-numeric account number ('O' instead of '0') -> Fail (TC-049, TC-074, TC-154)
            d_alpha = {**base, "account_number": "12O0958"}
            ok, err, res = svc.perform_document_specific_validations(d_alpha, {})
            assert not ok and "digits only" in err.lower()
            assert res["error_code"] == DocumentErrorCode.BANK_STATEMENT_ACCOUNT_FORMAT_INVALID

            # 7) Short 3-digit branch code -> Fail (TC-047)
            d_short = {**base, "account_number": "883"}
            ok, err, _ = svc.perform_document_specific_validations(d_short, {})
            assert not ok and "expected 6-20 digits" in err.lower()

            # 8) Unknown bank -> Fail (TC-054, TC-079)
            d_unk = {**base, "bank_name": "ORION NATIONAL BANK"}
            ok, err, _ = svc.perform_document_specific_validations(d_unk, {})
            assert not ok and "not found in swift" in err.lower()
    finally:
        verification_settings.reference_date = orig_ref


# ============================================================================
# 5. Passport Completeness & Single-Line MRZ Rejection
# ============================================================================

def test_passport_completeness_on_real_images():
    svc = SequentialPassportService.__new__(SequentialPassportService)
    from app.core.logger import get_logger
    svc.logger = get_logger()

    def _resized_bytes(path: Path) -> bytes:
        im = cv2.imread(str(path))
        h, w = im.shape[:2]
        if max(h, w) > 1084:
            s = 1084 / max(h, w)
            im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_LANCZOS4)
        _, buf = cv2.imencode(".jpg", im)
        return buf.tobytes()

    # Complete passports (including rotated 90 deg, upside-down 180 deg, VIZ-missing) must pass
    for rel in [
        "user_016/passport.jpeg",
        "user_022/passport.JPG",
        "user_023/passport.JPG",
        "user_025/passport.jpeg",
        "user_027/passport.JPG",
        "user_032/passport.JPG",
    ]:
        ok, reason = svc._check_passport_image_completeness(_resized_bytes(TEST_DATA / rel))
        assert ok, f"Expected {rel} complete, got: {reason}"

    # Cropped upper header (TC-024) must fail
    ok24, r24 = svc._check_passport_image_completeness(_resized_bytes(TEST_DATA / "user_024/passport.jpeg"))
    assert not ok24 and "cropped" in r24.lower()

    # Cropped second MRZ line (TC-035) must fail
    ok35, r35 = svc._check_passport_image_completeness(_resized_bytes(TEST_DATA / "user_035/passport.JPG"))
    assert not ok35 and "2-line mrz" in r35.lower()

    # OCR auto-orientation places 2-band MRZ at the bottom for 90-deg (TC-022) & 180-deg (TC-023)
    import numpy as np
    for rel in ["user_022/passport.JPG", "user_023/passport.JPG"]:
        oriented_bytes = QwenPassportExtractor._orient_passport_for_ocr(_resized_bytes(TEST_DATA / rel))
        arr = np.frombuffer(oriented_bytes, dtype=np.uint8)
        oriented_img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        oh, ow = oriented_img.shape[:2]
        assert ow > oh, f"{rel} should be landscape after OCR orientation"
        bands, _ = QwenPassportExtractor._bottom_mrz_score(oriented_img)
        assert bands >= 2, f"{rel} should have 2 MRZ bands at bottom after OCR orientation, got {bands}"

    # Upright passports (TC-016, TC-030) must remain unchanged
    b30 = _resized_bytes(TEST_DATA / "user_030/passport.JPG")
    assert QwenPassportExtractor._orient_passport_for_ocr(b30) == b30


@pytest.mark.asyncio
async def test_qwen_passport_mrz_single_line_and_viz_recovery():
    ext = QwenPassportExtractor.__new__(QwenPassportExtractor)
    ext.llm_service = MagicMock()

    # 1) Single-line MRZ returning LINE2: NONE must return None (TC-035)
    ext.llm_service.call_vision_llm = AsyncMock(
        return_value={"content": "LINE1: PVMMRMAUNG<SHEIN<<<<<<<<<<<<<<<<<<<<<<<<<<<<\nLINE2: NONE"}
    )
    assert await ext._extract_mrz_lines_llm(b"fake") is None

    # 2) Valid 2-line MRZ recovers missing VIZ name/DOB/country WITHOUT overwriting missing VIZ expiry (TC-027..032)
    ext.llm_service.call_vision_llm = AsyncMock(
        side_effect=[
            {
                "content": (
                    "LINE1: PVMMRMAUNG<SHEIN<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n"
                    "LINE2: MG848684<6MMR9510010M2711162<<<<<<<<<<<<<<<6"
                )
            },
            {
                "content": """{
                    "passport_number": null,
                    "full_name": null,
                    "date_of_birth": null,
                    "nationality": null,
                    "sex": "M",
                    "date_of_expiry": null,
                    "passport_country": null,
                    "has_document_header": true,
                    "has_two_mrz_lines": true
                }"""
            },
        ]
    )
    extracted, _ = await ext.extract_fields(b"fake")
    assert extracted["passport_number"]["value"] == "MG848684"
    assert extracted["full_name"]["value"] == "MAUNG SHEIN"
    assert extracted["passport_country"]["value"] == "MM"
    assert extracted["date_of_birth"]["value"] == "1995-10-01"
    # Missing VIZ expiry stays None so TC-030 fails expiry_check as intended
    assert extracted["date_of_expiry"]["value"] is None


# ============================================================================
# 6. Selfie Quality, Occlusion & Face Matching (>= 70.0% Threshold)
# ============================================================================

@pytest.mark.asyncio
async def test_selfie_and_face_matching_regressions():
    orig_skip = verification_settings.skip_photoholmes
    verification_settings.skip_photoholmes = True
    try:
        svc = FaceExtractionService()
        prep = get_document_preprocessing_service()

        # Passport embedding from preprocessed passport image
        p_prep = await prep.preprocess_document(
            (TEST_DATA / "user_087/passport.jpeg").read_bytes(),
            "passport",
            user_identity_id="u",
        )
        p_res = await svc.extract_face_embedding(p_prep["cropped_image_bytes"], "pk", "u", "passport")
        p_emb = p_res["face_embedding"]

        # Positive selfies: TC-001/087, TC-015, TC-101, TC-102 must pass selfie AND >= 70% face match
        for rel in ["user_001/selfie.JPG", "user_015/selfie.jpeg", "user_0101/selfie.JPG", "user_0102/selfie.JPG"]:
            s_res = await svc.extract_face_embedding((TEST_DATA / rel).read_bytes(), "pk", "u", "selfie")
            assert s_res is not None, f"{rel} should pass selfie extraction"
            match = await DeepfaceHelper.compare_face_embeddings(
                s_res["face_embedding"], p_emb, model_name="Facenet512", use_ensemble=False
            )
            assert match.match_confidence * 100 >= 70.0, f"{rel} matched {match.match_confidence*100:.1f}% < 70%"

        # Wrong person selfie (TC-121): passes selfie extraction, fails face match cleanly without Pydantic error
        wrong_res = await svc.extract_face_embedding(
            (TEST_DATA / "user_0121/selfie.png").read_bytes(), "pk", "u", "selfie"
        )
        assert wrong_res is not None
        wrong_match = await DeepfaceHelper.compare_face_embeddings(
            wrong_res["face_embedding"], p_emb, model_name="Facenet512", use_ensemble=False
        )
        assert 0.0 <= wrong_match.distance_score <= 1.0
        assert wrong_match.match_confidence * 100 < 70.0

        # No-face curtain (TC-006 / TC-092): must return None (NOT Haar false positive)
        none_res = await svc.extract_face_embedding(
            (TEST_DATA / "user_006/selfie.JPG").read_bytes(), "pk", "u", "selfie"
        )
        assert none_res is None

        # Negative selfies that must raise FaceExtractionError (noisy, dark, overexposed, multi-face, hand, mask, angle)
        for rel in [
            "user_002/selfie.JPG",
            "user_003/selfie.JPG",
            "user_004/selfie.JPG",
            "user_005/selfie.JPG",
            "user_007/selfie.JPG",
            "user_008/selfie.JPG",
            "user_010/selfie.JPG",
            "user_011/selfie.JPG",
        ]:
            with pytest.raises(FaceExtractionError):
                await svc.extract_face_embedding((TEST_DATA / rel).read_bytes(), "pk", "u", "selfie")
    finally:
        verification_settings.skip_photoholmes = orig_skip


def test_photoholmes_submodule_shadowing_safe():
    import app.services as services_pkg
    import app.services.comprehensive_photoholmes_service as ph_mod

    assert hasattr(ph_mod, "run_all_methods")
    assert callable(ph_mod.get_comprehensive_photoholmes_service)
    # Even after submodule import shadows package attribute, run_all_methods remains callable
    assert hasattr(services_pkg.comprehensive_photoholmes_service, "run_all_methods")


def test_user_identity_encrypted_json_envelope(monkeypatch):
    import base64
    import json
    from app.repositories.user_identity_repository import UserIdentityRepository

    seed_b64 = base64.b64encode(b"ni6-test-seed-material-32-bytes!").decode("ascii")
    monkeypatch.setenv("SEED", seed_b64)

    payload = {"result": "PASS", "overall_risk_score": 30.0}
    encrypted = UserIdentityRepository._encrypt_json_at_rest(payload)
    envelope = json.loads(encrypted)
    assert isinstance(envelope, dict)
    assert envelope["ciphertext"].startswith("nacl_v2:")
    assert UserIdentityRepository._decrypt_json_at_rest(encrypted) == payload


@pytest.mark.asyncio
async def test_ungrounded_bank_name_ocr_guard():
    import fitz

    ext = QwenBankStatementExtractor.__new__(QwenBankStatementExtractor)

    def _render_pdf_page1(rel: str) -> bytes:
        doc = fitz.open(stream=(TEST_DATA / rel).read_bytes(), filetype="pdf")
        try:
            rect = doc[0].rect
            zoom = min(2.0, 4096.0 / max(float(rect.width), float(rect.height), 1.0))
            return doc[0].get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("jpeg")
        finally:
            doc.close()

    assert await ext._is_ungrounded_bank_name(_render_pdf_page1("user_078/bankstatement.pdf"), "Krungthai Bank") is True
    assert await ext._is_ungrounded_bank_name(_render_pdf_page1("user_061/bankstatement.pdf"), "Krungthai") is False
    assert (
        await ext._is_ungrounded_bank_name(
            _render_pdf_page1("user_0136/bankstatement.pdf"),
            "Krung Bank Public Company Limited",
            bank_abbrev="KTB",
        )
        is False
    )
