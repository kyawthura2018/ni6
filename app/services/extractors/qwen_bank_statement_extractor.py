"""
Qwen3-VL Direct Bank Statement Extractor

Extracts bank statement fields directly from image using Qwen3-VL vision model.
No intermediate OCR, layout caching, or spatial coordinate extraction needed.

Qwen3-VL extracts field values directly from the image.
Confidence scores are added post-extraction for backwards compatibility (1.0).
SWIFT codes are fetched from database based on extracted bank metadata.
"""

import json
import re
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass

from app.core.logger import get_logger
from app.services.llm_service import LLMService
from app.core.key_injection.bank_database_lookup import get_bank_database_lookup, BankInfo
from app.utils.date_parser import parse_date_to_mariadb, format_date_for_display


logger = get_logger()


@dataclass
class ExtractionResult:
    """Result of direct field extraction with confidence scores."""
    extracted_data: Dict[str, Any]  # Field values with metadata
    confidence_data: Dict[str, float]  # Per-field confidence scores
    extraction_method: str = "qwen3_vl_direct"
    raw_response: Optional[str] = None


class QwenBankStatementExtractor:
    """
    Direct bank statement extraction using Qwen3-VL vision model.

    Replaces the complex multi-stage pipeline (DocTR OCR + GLiNER2 + Layout Cache + Spatial Coordinate Extraction)
    with a single vision LLM call that extracts field values directly.

    Flow:
    1. Qwen3-VL extracts bank metadata (bank_name, bank_country, bank_address) + all fields
    2. Post-processing: Add confidence scores (1.0) for backwards compatibility
    3. Look up SWIFT code from database using extracted bank metadata
    4. Return structured data with confidence scores

    JSON Output Format (from LLM):
    {
        "bank_name": "STATE BANK OF INDIA",
        "bank_country": "IN",
        "bank_address": "NEW DELHI MAIN",
        "account_holder_name": "JOHN DOE",
        "customer_address": "123 Main St\\nCity 12345",
        "account_number": "123456789",
        "currency": "INR",
        "statement_date": "01 Jan 2024"
    }

    Post-processed Format (with confidence added):
    {
        "bank_name": {"value": "STATE BANK OF INDIA", "confidence": 1.0},
        "bank_country": {"value": "IN", "confidence": 1.0},
        ...
    }
    """

    # Required fields that must be extracted
    REQUIRED_FIELDS = [
        "bank_name",
        "bank_country",
        "account_holder_name",
        "account_number",
        "currency"
    ]

    # Optional fields that may or may not be present
    OPTIONAL_FIELDS = [
        "bank_address",
        "customer_address",
        "cif_number",
        "ifsc_code",
        "iban",
        "statement_date",
        "statement_period",
        "opening_balance",
        "closing_balance"
    ]

    _GENERIC_BANK_WORDS = {
        "bank", "banking", "public", "company", "limited", "ltd", "plc", "inc",
        "corp", "corporation", "co", "the", "of", "and", "national", "commercial",
        "group", "holdings", "branch", "online", "financial", "services",
        "thai", "thailand", "singapore", "india", "indian", "myanmar", "malaysia",
        "international", "global",
    }

    def __init__(self):
        """Initialize the Qwen3-VL extractor."""
        self.llm_service = LLMService()
        self.bank_lookup = get_bank_database_lookup()

    @staticmethod
    def _detect_upright_retry_bytes(image_bytes: bytes) -> Optional[bytes]:
        """
        Check if a bank statement page appears rotated 90° (landscape A4) or 180° upside-down
        (significantly denser header/table ink in bottom half than top half), and return an
        upright JPEG copy if so; otherwise return None.
        """
        import cv2
        import numpy as np

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]

        def _top_bot_ink(g) -> Tuple[float, float]:
            gh, _ = g.shape[:2]
            top = float((g[int(gh * 0.05):int(gh * 0.48), :] < 200).mean())
            bot = float((g[int(gh * 0.52):int(gh * 0.95), :] < 200).mean())
            return top, bot

        rotated = None
        if w > h * 1.15:
            # Landscape A4 page (rotated 90° CW or CCW, e.g. TC-042 / TC-067)
            cw_gray = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
            ccw_gray = cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)
            cw_top, cw_bot = _top_bot_ink(cw_gray)
            ccw_top, ccw_bot = _top_bot_ink(ccw_gray)
            rot_code = (
                cv2.ROTATE_90_CLOCKWISE
                if (cw_top - cw_bot) >= (ccw_top - ccw_bot)
                else cv2.ROTATE_90_COUNTERCLOCKWISE
            )
            rotated = cv2.rotate(img, rot_code)
            logger.info("Detected 90°-rotated bank statement; retrying upright")
        else:
            top_ink, bot_ink = _top_bot_ink(gray)
            if bot_ink > top_ink * 1.3:
                # 180° upside-down portrait page (e.g. TC-043 / TC-068)
                rotated = cv2.rotate(img, cv2.ROTATE_180)
                logger.info(
                    f"Detected 180° upside-down bank statement "
                    f"(top_ink={top_ink:.4f}, bot_ink={bot_ink:.4f}); retrying upright"
                )

        if rotated is not None:
            ok, enc = cv2.imencode(".jpg", rotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if ok:
                return enc.tobytes()
        return None

    async def _extract_fields_single_orientation(
        self,
        image_bytes: bytes,
        bank_name_hint: Optional[str] = None,
        country_hint: Optional[str] = None,
        max_retries: int = 4
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """Run Qwen3-VL extraction on a single orientation of image_bytes."""
        last_error: Optional[str] = "All extraction attempts failed"
        for attempt in range(max_retries):
            try:
                system_prompt = self._build_system_prompt()
                user_prompt = self._build_user_prompt(bank_name_hint, country_hint)

                # Call vision LLM (temperature=0.0 for deterministic extraction)
                response = await self.llm_service.call_vision_llm(
                    image_bytes=image_bytes,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=0.0,
                    max_tokens=8000
                )

                if "error" in response:
                    last_error = str(response["error"])
                    logger.error(f"Vision LLM extraction failed (attempt {attempt + 1}/{max_retries}): {last_error}")
                    if attempt == max_retries - 1:
                        return {}, last_error
                    continue

                content = response.get("content", "")

                if not content and "thinking" in response:
                    thinking = response.get("thinking", "")
                    logger.warning(f"Content empty, thinking contains: {thinking[:200]}...")

                    if "{" in thinking and "}" in thinking:
                        json_start = thinking.rfind("{")
                        json_end = thinking.rfind("}")
                        if json_start >= 0 and json_end > json_start:
                            potential_json = thinking[json_start:json_end + 1]
                            try:
                                json.loads(potential_json)
                                logger.info(f"Successfully extracted JSON from thinking field ({len(potential_json)} chars)")
                                content = potential_json
                            except json.JSONDecodeError:
                                last_error = "Model does not support valid JSON output. Try qwen2.5-vl:7b model."
                                logger.error("Extracted text from thinking is not valid JSON")
                                if attempt == max_retries - 1:
                                    return {}, last_error
                                continue
                        else:
                            last_error = "Model does not support JSON output. Try qwen2.5-vl:7b model."
                            if attempt == max_retries - 1:
                                return {}, last_error
                            continue
                    else:
                        last_error = "Model does not support JSON output. Try qwen2.5-vl:7b model."
                        logger.error(f"Model returned reasoning without JSON output (attempt {attempt + 1}/{max_retries})")
                        if attempt == max_retries - 1:
                            return {}, last_error
                        continue

                extracted_data = self._parse_llm_response(content)
                return extracted_data, None

            except Exception as e:
                last_error = f"Parse error: {str(e)}"
                logger.error(f"Extraction attempt {attempt + 1}/{max_retries} failed: {str(e)}")
                if attempt == max_retries - 1:
                    return {}, last_error
                continue

        return {}, last_error

    async def extract_fields(
        self,
        image_bytes: bytes,
        bank_name_hint: Optional[str] = None,
        country_hint: Optional[str] = None,
        max_retries: int = 4
    ) -> Tuple[Dict[str, Any], Dict[str, float]]:
        """
        Extract bank statement fields directly from image using Qwen3-VL.

        Args:
            image_bytes: JPEG image data (already preprocessed to meet Qwen3-VL requirements)
            bank_name_hint: Optional bank name hint for better extraction
            country_hint: Optional country code hint for better extraction
            max_retries: Maximum number of extraction attempts with different strategies

        Returns:
            Tuple of (extracted_data, confidence_data)
        """
        logger.info(f"Starting Qwen3-VL direct extraction (hints: bank={bank_name_hint}, country={country_hint})")

        extracted_data, err = await self._extract_fields_single_orientation(
            image_bytes=image_bytes,
            bank_name_hint=bank_name_hint,
            country_hint=country_hint,
            max_retries=max_retries,
        )
        if err and not extracted_data:
            return {}, {"error": err}

        # Orientation retry: if any core customer field (holder, account_number, or customer_address)
        # is missing AND ink geometry shows the page is rotated 90° or 180° upside-down (TC-042/043/067/068),
        # orient upright and retry once.
        holder_val = extracted_data.get("account_holder_name", {}).get("value")
        acct_val = extracted_data.get("account_number", {}).get("value")
        cust_addr_val = extracted_data.get("customer_address", {}).get("value")
        if not (holder_val and acct_val and cust_addr_val):
            try:
                upright_bytes = self._detect_upright_retry_bytes(image_bytes)
                if upright_bytes is not None:
                    rot_data, rot_err = await self._extract_fields_single_orientation(
                        image_bytes=upright_bytes,
                        bank_name_hint=bank_name_hint,
                        country_hint=country_hint,
                        max_retries=2,
                    )
                    if not rot_err and rot_data:
                        rot_score = sum(
                            1 for k in ("account_holder_name", "account_number", "customer_address")
                            if rot_data.get(k, {}).get("value")
                        )
                        orig_score = sum(
                            1 for v in (holder_val, acct_val, cust_addr_val) if v
                        )
                        if rot_score >= orig_score:
                            logger.info(
                                f"Upright orientation retry improved field count ({orig_score} -> {rot_score})"
                            )
                            extracted_data = rot_data
            except Exception as rot_exc:
                logger.warning(f"Orientation retry skipped due to error: {rot_exc}")

        # Post-process: Look up SWIFT code from database based on extracted bank metadata
        bank_name = extracted_data.get("bank_name", {}).get("value")
        bank_country = extracted_data.get("bank_country", {}).get("value")

        bank_info = None
        if bank_name and bank_country:
            logger.info(f"Looking up SWIFT code for bank={bank_name}, country={bank_country}")
            bank_info = self.bank_lookup.lookup_by_name(
                bank_name=bank_name,
                country=bank_country
            )

        if bank_name and await self._is_ungrounded_bank_name(
            image_bytes,
            bank_name,
            bank_abbrev=(bank_info.abbreviation if bank_info else None),
        ):
            logger.warning(
                f"Rejected ungrounded bank_name '{bank_name}' (absent from page OCR text outside emails/URLs)"
            )
            extracted_data["bank_name"] = {
                "value": None,
                "confidence": 0.0,
                "source": "vision_llm_filtered",
            }
            bank_name = None
            bank_info = None

        if bank_info and bank_info.swift_code:
            extracted_data["swift_code"] = {
                "value": bank_info.swift_code,
                "confidence": 1.0,  # Database lookup is authoritative
                "source": "database"
            }
            logger.info(f"Found SWIFT code from database: {bank_info.swift_code}")
        elif bank_name and bank_country:
            logger.debug(f"No SWIFT code found in database for {bank_name}/{bank_country}")

        # Compute confidence scores from extracted data
        confidence_data = self._compute_confidence_scores(extracted_data)

        logger.info(
            f"Qwen3-VL extraction completed: "
            f"{len(extracted_data)} fields extracted, "
            f"avg confidence: {sum(confidence_data.values()) / len(confidence_data) if confidence_data else 0:.2f}"
        )

        return extracted_data, confidence_data

    async def _is_ungrounded_bank_name(
        self,
        image_bytes: bytes,
        bank_name: Optional[str],
        bank_abbrev: Optional[str] = None,
    ) -> bool:
        """
        Return True when an upright, crisp, OCR-legible statement page (>= 60 non-email OCR words)
        contains zero trace of the extracted bank's brand tokens outside email addresses/URLs
        (e.g., when VLM inferred bank_name from a support email domain like '@krungthai.com'
        on a statement whose bank logo and legal name were erased).
        """
        if not bank_name or not image_bytes or len(image_bytes) < 500:
            return False
        try:
            if self._detect_upright_retry_bytes(image_bytes) is not None:
                return False
            raw_tokens = re.findall(r"[a-z0-9]+", bank_name.lower())
            if bank_abbrev:
                raw_tokens.extend(re.findall(r"[a-z0-9]+", bank_abbrev.lower()))
            tokens = []
            for t in raw_tokens:
                if len(t) >= 3 and t not in self._GENERIC_BANK_WORDS and t not in tokens:
                    tokens.append(t)
            if not tokens:
                return False

            from rapidfuzz import fuzz
            from app.helper.doctr.document_text_extractor import DocumentTextExtractor

            ocr_text = await DocumentTextExtractor.extract_text(image_bytes, is_pdf=False, max_pages=1)
            if not ocr_text:
                return False
            cleaned = re.sub(r"\S*@\S+", " ", ocr_text.lower())
            cleaned = re.sub(r"(?:https?://|www\.)\S+", " ", cleaned)
            cleaned = re.sub(r"\b[\w.\-]+\.(?:com|co\.[a-z]{2}|net|org)\b", " ", cleaned)
            words = cleaned.split()
            if len(words) < 60:
                return False

            collapsed = re.sub(r"[^a-z0-9]", "", cleaned)
            for tok in tokens:
                probes = {tok}
                if len(tok) >= 5:
                    probes.add(tok[:5])
                if any(p in cleaned or p in collapsed for p in probes):
                    return False
                if len(tok) >= 4 and fuzz.partial_ratio(tok, cleaned) >= 82:
                    return False

            return True
        except Exception as exc:
            logger.debug(f"Skipping OCR bank_name grounding check: {exc}")
            return False

    def _build_system_prompt(self) -> str:
        """
        Build system prompt for Qwen3-VL direct extraction.

        CRITICAL: Must enforce JSON-only output to avoid reasoning mode.
        """
        return """Extract bank statement information from ONLY the visible text in the image and return ONLY JSON.

Your response must be a single JSON object. No explanations, no thinking.

Format:
{
    "bank_name": "...",
    "bank_country": "...",
    "bank_address": "...",
    "account_holder_name": "...",
    "customer_address": "...",
    "account_number": "...",
    "currency": "...",
    "statement_date": "..."
}

Use null for any field whose value is missing, blank, cropped off, or unreadable. NEVER guess or invent values.

CRITICAL RULES:

1. account_holder_name:
   - Remove salutations/titles (Mr., Mrs., Ms., Dr., Shri, Smt). Extract ONLY the holder's name.
   - Lineage markers ("S/O", "D/O", "W/O", "A/L") belong in account_holder_name, NOT customer_address.
   - If the account holder name is blank or unreadable, return null. Never use placeholder or example names.

2. customer_address vs bank_address:
   - customer_address = the account holder's address printed in the customer/account details section (to the right of or below labels such as "Current Address", "Mailing Address", "Correspondence Address", "Communication Address", "Address", or directly under Account Name / Account Number).
   - Extract ALL lines of customer_address together as a single string, including mixed local script (e.g., Thai) + English street, subdistrict, district, province/state, country, and postal code (e.g., "79 ..., Lam Sai, Wang Noi, Phra Nakhon Si Ayutthaya, 13170" or "BLK 29 MARINE CRESCENT #11-25 SINGAPORE 440029").
   - bank_address = the bank's own head-office, registered-office, or branch address (usually in the bottom page footer or top bank letterhead alongside the bank's legal company name, call-center phone, or email, e.g., "35 Sukhumvit Road, Klong Toey Nua Subdistrict, Wattana District, Bangkok 10110").
   - If the value area next to "Current Address" / "Address" is blank/empty (no customer address text printed there), set customer_address to null. Never copy the page-footer bank_address into customer_address.

3. account_number (VERBATIM TRANSCRIPTION):
   - Extract ONLY the value belonging to the bank account number (next to "Account Number", "Account No.", "A/C No.", or in the customer account header).
   - Transcribe every character EXACTLY/VERBATIM as printed, INCLUDING any letters (such as 'O', 'I', 'A'-'Z') and masking characters ('*', 'X', '#').
   - **NEVER** convert letter 'O' to digit '0' or letter 'I'/'l' to digit '1'. Compare character shapes carefully ('O' is wider/rounder than '0').
   - If the Account Number value is blank/missing, return null. **NEVER** substitute a 3-4 digit Branch Code, Cheque No., Reference No., or transaction description number!

4. bank_name & bank_country:
   - bank_name = ONLY the financial institution's name or brand logo text.
   - **NEVER** put a branch name (e.g., "... BRANCH") into bank_name. If the bank's name and logo are missing/erased, set bank_name to null (do not infer bank_name from an email domain or branch name).
   - bank_country = 2-letter ISO country code (e.g., TH, SG, IN, AE, US, GB, MM, MY) ONLY if identifiable from explicit country/city/address/currency/bank legal entity printed on the document; otherwise null.

5. currency:
   - Extract the 3-letter ISO currency code (e.g., THB, SGD, INR, USD, AED, MMK) ONLY if explicitly printed on the statement.
   - If the "Currency" field is blank and no currency code/symbol is printed, set currency to null (do NOT infer currency from bank_country).

6. statement_date:
   - Extract the statement closing/end date (for a period like "DD/MM/YY to DD/MM/YY", always take the END date after "to") or the "Statement Date" / "Requested Date".
   - NEVER use the start date of a statement period when an end date or requested date is present.
   - If both Statement Period and Statement/Requested Date values are blank/missing, set statement_date to null."""

    def _build_user_prompt(
        self,
        bank_name_hint: Optional[str],
        country_hint: Optional[str]
    ) -> str:
        """
        Build user prompt with bank hints and extraction instructions.

        CRITICAL: Prepend /no_think to bypass Qwen3's CoT generation.

        Args:
            bank_name_hint: Optional bank name hint
            country_hint: Optional country code hint

        Returns:
            User prompt string
        """
        prompt_parts = [
            "/no_think",  # Qwen3 trigger to skip thinking block generation
            "Extract fields from this bank statement image strictly from visible printed values.",
            "Extract customer_address from the customer account section (all lines next to 'Current Address' / 'Mailing Address' / 'Address' or below Account Name, including mixed Thai/English lines), and put the footer/head-office address in bank_address; if the customer address value is blank, set customer_address to null.",
            "Transcribe account_number verbatim (keep any letters like 'O' or masks like '*'); if Account Number is blank, return null (never use Branch Code or Cheque/Transaction numbers)."
        ]

        # Add hints if provided
        if bank_name_hint or country_hint:
            hints = []
            if bank_name_hint:
                hints.append(f"Bank: {bank_name_hint}")
            if country_hint:
                hints.append(f"Country: {country_hint}")

            if hints:
                prompt_parts.append(f"Expected: " + ", ".join(hints))

        prompt_parts.append("Return ONLY JSON with field values. Use null for any missing or blank fields.")

        return " ".join(prompt_parts)

    def _parse_llm_response(self, response_content: str) -> Dict[str, Any]:
        """
        Parse Qwen3-VL JSON response into structured extracted data.

        Handles multiple response formats:
        1. Direct JSON content
        2. JSON in markdown code blocks
        3. JSON embedded in reasoning text (fallback)

        Args:
            response_content: Raw JSON string from LLM

        Returns:
            Parsed extracted data dictionary

        Raises:
            ValueError: If JSON is invalid or doesn't match expected format
        """
        # Clean up response content
        content = response_content.strip()

        # Strategy 1: Extract JSON from markdown code blocks
        if "```json" in content:
            json_match = re.search(r'```json\s*(.*?)\s*```', content, re.DOTALL)
            if json_match:
                content = json_match.group(1)
                logger.debug("Extracted JSON from ```json code block")
        elif "```" in content:
            json_match = re.search(r'```\s*(.*?)\s*```', content, re.DOTALL)
            if json_match:
                content = json_match.group(1)
                logger.debug("Extracted JSON from ``` code block")

        # Strategy 2: Find JSON object boundaries
        if not content.startswith("{"):
            first_brace = content.find("{")
            last_brace = content.rfind("}")
            if first_brace >= 0 and last_brace > first_brace:
                content = content[first_brace:last_brace + 1]
                logger.debug("Extracted JSON using brace boundaries")
            else:
                # Strategy 3: Try to find JSON-like structures in reasoning text
                # Look for patterns like "field_name": "..." or "field_name": {"value": "..."}
                json_pattern = r'(\w+)\s*:\s*(?:"([^"]*)"|\{[^}]*\})'
                matches = re.findall(json_pattern, content)
                if matches and len(matches) >= 3:  # At least 3 fields found
                    # Reconstruct JSON from matches
                    reconstructed = "{"
                    for i, match in enumerate(matches):
                        if i > 0:
                            reconstructed += ","
                        reconstructed += match
                    reconstructed += "}"

                    # Try to add field names by looking for patterns before each match
                    lines = content.split('\n')
                    field_pattern = r'(\w+)\s*:\s*\{'
                    for line in lines:
                        field_match = re.search(field_pattern, line)
                        if field_match:
                            field_name = field_match.group(1)
                            # Add field to reconstructed JSON
                            pass  # Complex reconstruction - skip for now

                    content = reconstructed
                    logger.debug("Extracted JSON using field pattern matching")
                else:
                    raise ValueError(f"Response does not contain valid JSON: {content[:200]}...")

        # Parse JSON
        try:
            parsed = json.loads(content)
            logger.debug(f"Successfully parsed JSON with {len(parsed)} fields")
        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error: {str(e)}\nContent: {content[:500]}")

            # Final fallback: Try to extract any JSON-like structure
            if '{' in content and '}' in content:
                # Try to extract the outermost JSON object
                try:
                    first_brace = content.find('{')
                    last_brace = content.rfind('}')
                    if first_brace >= 0 and last_brace > first_brace:
                        json_candidate = content[first_brace:last_brace + 1]
                        parsed = json.loads(json_candidate)
                        logger.debug("Successfully parsed JSON using fallback extraction")
                    else:
                        raise ValueError("No valid JSON object found")
                except:
                    raise ValueError(f"Invalid JSON: {str(e)}")
            else:
                raise ValueError(f"Invalid JSON: {str(e)}")

        # Validate structure - should have field entries with value/confidence
        if not isinstance(parsed, dict):
            raise ValueError(f"Response is not a JSON object: {type(parsed)}")

        # Normalize structure - ensure each field has value/confidence/source
        extracted_data = {}
        for field_name, field_data in parsed.items():
            if isinstance(field_data, dict):
                # Handle nested format: {"value": ..., "confidence": ..., "source": ...}
                value = field_data.get("value")
                # Add confidence: 1.0 for backwards compatibility
                extracted_data[field_name] = {
                    "value": value,
                    "confidence": 1.0,
                    "source": field_data.get("source", "vision_llm")
                }
            elif field_data is None:
                extracted_data[field_name] = {
                    "value": None,
                    "confidence": 0.0,
                    "source": "vision_llm"
                }
            else:
                # Simple value - wrap in structure with confidence: 1.0
                extracted_data[field_name] = {
                    "value": field_data,
                    "confidence": 1.0,
                    "source": "vision_llm"
                }

        # Clean numeric values (remove spaces, dashes, etc.)
        for field in ["account_number", "opening_balance", "closing_balance"]:
            if field in extracted_data:
                value = extracted_data[field]["value"]
                if value is not None and not isinstance(value, str):
                    value = str(value)
                if value and isinstance(value, str):
                    if field == "account_number":
                        # Remove leading label punctuation (colon/dot) and whitespace/hyphens,
                        # while preserving masking symbols ('*', '#', 'X') and letters ('O', 'A'-'Z')
                        # so downstream validation reports specific mask/format errors instead of "missing".
                        cleaned = re.sub(r'^[:.\s\-]+', '', value)
                        cleaned = re.sub(r'[\s\-]', '', cleaned)
                        extracted_data[field]["value"] = cleaned if cleaned else None
                        if not cleaned:
                            extracted_data[field]["confidence"] = 0.0
                    # Clean balance values: remove commas and spaces
                    elif field in ["opening_balance", "closing_balance"]:
                        cleaned = re.sub(r'[,\s]', '', value)
                        extracted_data[field]["value"] = cleaned

        # Clean account_holder_name: remove salutations/titles
        if "account_holder_name" in extracted_data:
            value = extracted_data["account_holder_name"]["value"]
            if value and isinstance(value, str):
                cleaned = self._remove_salutations(value)
                extracted_data["account_holder_name"]["value"] = cleaned

        # Normalize statement_date to ISO format
        if "statement_date" in extracted_data:
            value = extracted_data["statement_date"]["value"]
            if value and isinstance(value, str):
                parsed_date = parse_date_to_mariadb(value)
                if parsed_date:
                    normalized = format_date_for_display(parsed_date)  # Returns YYYY-MM-DD
                    extracted_data["statement_date"]["value"] = normalized
                    logger.debug(f"Normalized statement_date: '{value}' -> '{normalized}'")

        # Guard against bank_address leaking into customer_address:
        # Never copy bank_address into customer_address when customer_address is missing,
        # and clear customer_address if the model duplicated bank_address verbatim.
        bank_addr = extracted_data.get("bank_address", {}).get("value")
        customer_addr = extracted_data.get("customer_address", {}).get("value")

        if bank_addr and customer_addr:
            norm_bank = re.sub(r'[\s,.\-]+', '', str(bank_addr)).lower()
            norm_cust = re.sub(r'[\s,.\-]+', '', str(customer_addr)).lower()
            if norm_bank and (norm_cust == norm_bank or norm_cust in norm_bank):
                logger.warning(
                    "Rejected customer_address matching bank_address (customer address missing on document)"
                )
                extracted_data["customer_address"] = {
                    "value": None,
                    "confidence": 0.0,
                    "source": "vision_llm_filtered"
                }

        return extracted_data

    def _compute_confidence_scores(self, extracted_data: Dict[str, Any]) -> Dict[str, float]:
        """
        Compute per-field confidence scores from extracted data.

        Simple format: field_name -> confidence_float

        Args:
            extracted_data: Extracted data with confidence metadata

        Returns:
            Dictionary mapping field names to confidence scores (0.0-1.0)
        """
        confidence_scores = {}

        for field_name, field_data in extracted_data.items():
            if isinstance(field_data, dict):
                conf = field_data.get("confidence", 0.0)
                value = field_data.get("value")

                # Adjust confidence based on value presence
                if value is None or value == "":
                    conf = 0.0
                elif isinstance(value, str) and len(value.strip()) == 0:
                    conf = 0.0

                confidence_scores[field_name] = float(conf)

        return confidence_scores

    def _remove_salutations(self, name: str) -> str:
        """
        Remove salutations and titles from account holder name.

        Handles English, Indian, and international titles with/without dots.

        Args:
            name: Raw name that may contain titles

        Returns:
            Name with titles removed
        """
        if not name:
            return name

        # Common salutations/titles to remove (with and without dots)
        # Pattern matches word boundaries and optional dots
        titles_pattern = r'\b(?:MR|MRS|MS|MISS|DR|PROF|SIR|MADAM|SHRI|SMT|KUM|MME|HERR|FRAU|SIGNOR|SIGNORA)\.?\s*'

        # Remove titles from beginning or end of string (e.g., "MR. MAUNG" or "MAUNG MR.")
        cleaned = re.sub(f'^{titles_pattern}', '', name, flags=re.IGNORECASE)
        trailing_titles_pattern = r'\s+\b(?:MR|MRS|MS|MISS|DR|PROF|SIR|MADAM|SHRI|SMT|KUM|MME|HERR|FRAU|SIGNOR|SIGNORA)\.?\s*$'
        cleaned = re.sub(trailing_titles_pattern, '', cleaned, flags=re.IGNORECASE)

        # Strip any remaining leading/trailing whitespace and dots
        cleaned = cleaned.strip().strip('.')

        return cleaned


# Singleton instance
_instance = None


def get_qwen_bank_statement_extractor() -> QwenBankStatementExtractor:
    """Get the singleton Qwen3-VL extractor instance."""
    global _instance
    if _instance is None:
        _instance = QwenBankStatementExtractor()
    return _instance
