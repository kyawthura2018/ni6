from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime, timezone
import hmac
from mysql.connector.errors import Error as MySQLError
from app.core import logger
from .base_repository import BaseRepository


ALLOWED_OTP_COLUMNS = frozenset({
    'email',
    'mobile_number',
    'country_code',
    'public_key',
    'encrypted_secret_share',
    'device_id',
    'api_url',
    'random_number',
    'otp_id',
    'delivery_method',
    'expires_at',
    'attempts',
    'max_attempts',
    'is_verified',
})


def _validate_otp_columns(data: Dict[str, Any]) -> None:
    """Reject any SQL column name not in ALLOWED_OTP_COLUMNS (prevents SQLi via dict keys)."""
    for col in data.keys():
        if col not in ALLOWED_OTP_COLUMNS:
            raise ValueError(f"Disallowed OTP column: {col}")


class OTPRepository(BaseRepository):
    def __init__(self):
        super().__init__('otp')

    def create_otp(self, otp_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Create or update OTP record scoped strictly by public_key (when provided)
        so one client key cannot overwrite another key's pending OTP via mobile_number.
        """
        from app.core.db.database import get_db_connection_context

        _validate_otp_columns(otp_data)

        max_retries = 3
        for attempt in range(max_retries):
            try:
                with get_db_connection_context() as conn:
                    base_fields: List[str] = []
                    if otp_data.get('public_key'):
                        existing_otp = self.get_unverified_otp_by_public_key(otp_data['public_key'])
                        if existing_otp:
                            logger.debug(f"Updating existing OTP for public_key: {otp_data['public_key'][:16]}...")
                            return self.update_otp_by_public_key(otp_data['public_key'], otp_data)

                        base_fields = [
                            'public_key', 'random_number', 'otp_id', 'delivery_method',
                            'expires_at', 'attempts', 'max_attempts', 'is_verified'
                        ]
                        insert_values = [
                            otp_data.get('public_key'), otp_data.get('random_number'),
                            otp_data.get('otp_id'), otp_data.get('delivery_method'),
                            otp_data.get('expires_at'), otp_data.get('attempts', 0),
                            otp_data.get('max_attempts', 3), otp_data.get('is_verified', False),
                        ]
                        optional_fields = ['mobile_number', 'country_code', 'encrypted_secret_share', 'device_id', 'api_url']
                        for field in optional_fields:
                            if field in otp_data and otp_data.get(field) is not None:
                                base_fields.append(field)
                                insert_values.append(otp_data[field])

                        fields_str = ', '.join(base_fields)
                        placeholders = ', '.join(['%s'] * len(base_fields))
                        query = f"INSERT INTO otp ({fields_str}) VALUES ({placeholders})"
                    elif otp_data.get('mobile_number'):
                        mobile = otp_data['mobile_number']
                        base_fields = [
                            'mobile_number', 'random_number', 'otp_id', 'delivery_method',
                            'expires_at', 'attempts', 'max_attempts', 'is_verified'
                        ]
                        insert_values = [
                            otp_data.get('mobile_number'), otp_data.get('random_number'),
                            otp_data.get('otp_id'), otp_data.get('delivery_method'),
                            otp_data.get('expires_at'), otp_data.get('attempts', 0),
                            otp_data.get('max_attempts', 3), otp_data.get('is_verified', False),
                        ]
                        optional_fields = ['country_code', 'encrypted_secret_share', 'device_id', 'api_url']
                        for field in optional_fields:
                            if field in otp_data and otp_data.get(field) is not None:
                                base_fields.append(field)
                                insert_values.append(otp_data[field])

                        fields_str = ', '.join(base_fields)
                        placeholders = ', '.join(['%s'] * len(base_fields))
                        query = f"INSERT INTO otp ({fields_str}) VALUES ({placeholders})"
                    else:
                        if self._record_exists('email', otp_data['email']):
                            logger.debug(f"Updating existing OTP for email: {otp_data['email']}")
                            return self.update_otp(otp_data['email'], otp_data)

                        query = """
                            INSERT INTO otp (email, random_number)
                            VALUES (%s, %s)
                        """
                        insert_values = [otp_data['email'], otp_data['random_number']]

                    with conn.cursor(dictionary=True, buffered=True) as cursor:
                        cursor.execute(query, tuple(insert_values))
                        conn.commit()

                        if otp_data.get('public_key'):
                            select_fields = ', '.join([f for f in base_fields if f != 'id'] + ['id', 'created_at'])
                            select_query = f"""
                                SELECT {select_fields}
                                FROM otp WHERE public_key = %s
                                ORDER BY id DESC LIMIT 1
                            """
                            cursor.execute(select_query, (otp_data['public_key'],))
                        elif otp_data.get('mobile_number'):
                            select_fields = ', '.join([f for f in base_fields if f != 'id'] + ['id', 'created_at'])
                            select_query = f"""
                                SELECT {select_fields}
                                FROM otp WHERE mobile_number = %s
                                ORDER BY id DESC LIMIT 1
                            """
                            cursor.execute(select_query, (otp_data['mobile_number'],))
                        else:
                            select_query = """
                                SELECT id, email, random_number, created_at
                                FROM otp WHERE email = %s
                                ORDER BY id DESC LIMIT 1
                            """
                            cursor.execute(select_query, (otp_data['email'],))

                        result = cursor.fetchone()
                        logger.info(f"Created OTP record: {result.get('id') if result else None}")
                        return result

            except ValueError:
                raise
            except (MySQLError, Exception) as e:
                logger.error(f"Error creating OTP (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt == max_retries - 1:
                    logger.error(f"Failed to create OTP after {max_retries} attempts")
                    return None
                import time
                time.sleep(0.1)
        return None

    def get_otp_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        """
        Get OTP by email (legacy method).
        """
        from app.core.db.database import get_db_connection_context

        query = """
            SELECT id, email, random_number, created_at, updated_at
            FROM otp
            WHERE email = %s
        """
        try:
            with get_db_connection_context() as conn:
                with conn.cursor(dictionary=True) as cursor:
                    cursor.execute(query, (email,))
                    result = cursor.fetchone()
                    if result:
                        logger.debug(f"Found OTP for email: {email}")
                    return result
        except MySQLError as e:
            masked_email = f"{email[0]}***@{email.split('@')[1]}" if '@' in email else "***"
            logger.error(f"Error fetching OTP for email {masked_email}: {type(e).__name__}")
            return None

    def get_otp_by_mobile_number(self, mobile_number: str) -> Optional[Dict[str, Any]]:
        """
        Get OTP by mobile number.

        Args:
            mobile_number: Mobile number with country code

        Returns:
            OTP record or None if not found
        """
        from app.core.db.database import get_db_connection_context

        query = """
            SELECT id, mobile_number, country_code, public_key, encrypted_secret_share,
                   device_id, api_url, random_number, otp_id, delivery_method, expires_at, attempts, max_attempts,
                   is_verified, created_at, updated_at
            FROM otp
            WHERE mobile_number = %s
        """
        max_retries = 3
        for attempt in range(max_retries):
            try:
                with get_db_connection_context() as conn:
                    with conn.cursor(dictionary=True) as cursor:
                        cursor.execute(query, (mobile_number,))
                        result = cursor.fetchone()
                        if result:
                            logger.debug(f"Found OTP for mobile_number: {mobile_number}")
                        return result
            except MySQLError as e:
                masked_number = f"+******{mobile_number[-4:]}" if mobile_number and len(mobile_number) > 4 else mobile_number
                logger.error(f"Error fetching OTP for mobile_number {masked_number} (attempt {attempt + 1}/{max_retries}): {type(e).__name__}")
                if attempt == max_retries - 1:
                    logger.error(f"Failed to fetch OTP after {max_retries} attempts")
                    return None
                # Brief delay before retry
                import time
                time.sleep(0.1)
        return None

    def get_valid_otp_by_mobile_number(self, mobile_number: str) -> Optional[Dict[str, Any]]:
        """
        Get unexpired and unverified OTP by mobile number.

        Args:
            mobile_number: Mobile number with country code

        Returns:
            OTP record if valid (unexpired and unverified) or None
        """
        from app.core.db.database import get_db_connection_context

        query = """
            SELECT id, mobile_number, random_number, otp_id, delivery_method,
                   expires_at, attempts, max_attempts, is_verified, created_at, updated_at
            FROM otp
            WHERE mobile_number = %s
              AND is_verified = FALSE
              AND (expires_at IS NULL OR expires_at > UTC_TIMESTAMP())
        """
        max_retries = 3
        for attempt in range(max_retries):
            try:
                with get_db_connection_context() as conn:
                    with conn.cursor(dictionary=True) as cursor:
                        cursor.execute(query, (mobile_number,))
                        result = cursor.fetchone()
                        if result:
                            logger.debug(f"Found valid OTP for mobile_number: {mobile_number}")
                        return result
            except MySQLError as e:
                masked_number = f"+******{mobile_number[-4:]}" if mobile_number and len(mobile_number) > 4 else mobile_number
                logger.error(f"Error fetching valid OTP for mobile_number {masked_number} (attempt {attempt + 1}/{max_retries}): {type(e).__name__}")
                if attempt == max_retries - 1:
                    logger.error(f"Failed to fetch valid OTP after {max_retries} attempts")
                    return None
                # Brief delay before retry
                import time
                time.sleep(0.1)
        return None

    def get_otp_by_public_key(self, public_key: str) -> Optional[Dict[str, Any]]:
        """Get OTP by client public key."""
        from app.core.db.database import get_db_connection_context

        query = """
            SELECT id, email, mobile_number, country_code, public_key, encrypted_secret_share,
                   device_id, api_url, random_number, otp_id, delivery_method, expires_at, attempts, max_attempts,
                   is_verified, created_at, updated_at
            FROM otp
            WHERE public_key = %s
            ORDER BY created_at DESC LIMIT 1
        """
        try:
            with get_db_connection_context() as conn:
                with conn.cursor(dictionary=True) as cursor:
                    cursor.execute(query, (public_key,))
                    result = cursor.fetchone()
                    if result:
                        logger.debug(f"Found OTP for public_key: {public_key[:16]}...")
                    return result
        except MySQLError as e:
            logger.error(f"Error fetching OTP for public_key {public_key[:16]}...: {e}")
            return None

    def consume_otp_for_public_key(
        self,
        public_key: str,
        submitted_otp: str,
    ) -> Tuple[bool, Optional[str], Optional[str], Optional[Dict[str, Any]]]:
        """
        Atomically validate and mark an OTP as verified for `public_key` under FOR UPDATE lock.

        Returns (success, error_message, error_code, otp_row).
        """
        from app.core.db.database import get_db_connection_context
        from app.dto import DocumentErrorCode

        try:
            with get_db_connection_context() as conn:
                with conn.cursor(dictionary=True, buffered=True) as cursor:
                    cursor.execute(
                        """
                        SELECT id, mobile_number, country_code, public_key, random_number,
                               expires_at, attempts, max_attempts, is_verified
                        FROM otp
                        WHERE public_key = %s
                        ORDER BY created_at DESC LIMIT 1
                        FOR UPDATE
                        """,
                        (public_key,),
                    )
                    otp_row = cursor.fetchone()
                    if not otp_row:
                        conn.rollback()
                        return False, "OTP validation failed - no OTP found for this public key", DocumentErrorCode.SELFIE_OTP_NOT_FOUND, None

                    if otp_row.get("is_verified"):
                        conn.rollback()
                        return False, "OTP validation failed - OTP already verified", DocumentErrorCode.SELFIE_OTP_ALREADY_VERIFIED, None

                    if otp_row.get("expires_at"):
                        expires_at = otp_row["expires_at"]
                        if expires_at.tzinfo is None:
                            expires_at = expires_at.replace(tzinfo=timezone.utc)
                        if datetime.now(timezone.utc) > expires_at:
                            conn.rollback()
                            return False, "OTP validation failed - OTP expired", DocumentErrorCode.SELFIE_OTP_EXPIRED, None

                    attempts = otp_row.get("attempts") or 0
                    max_attempts = otp_row.get("max_attempts") or 3
                    if attempts >= max_attempts:
                        conn.rollback()
                        return False, "OTP validation failed - maximum verification attempts exceeded", DocumentErrorCode.SELFIE_OTP_INCORRECT, None

                    expected_otp = str(otp_row.get("random_number") or "")
                    if not hmac.compare_digest(expected_otp, str(submitted_otp or "")):
                        cursor.execute(
                            "UPDATE otp SET attempts = attempts + 1, updated_at = CURRENT_TIMESTAMP WHERE id = %s",
                            (otp_row["id"],),
                        )
                        conn.commit()
                        return False, "OTP validation failed - incorrect OTP", DocumentErrorCode.SELFIE_OTP_INCORRECT, None

                    cursor.execute(
                        "UPDATE otp SET is_verified = TRUE, attempts = attempts + 1, updated_at = CURRENT_TIMESTAMP WHERE id = %s",
                        (otp_row["id"],),
                    )
                    conn.commit()
                    otp_row["is_verified"] = True
                    return True, None, None, otp_row
        except MySQLError as e:
            logger.error(f"Error consuming OTP for public_key {public_key[:16]}...: {e}")
            return False, "OTP validation failed", DocumentErrorCode.PROCESSING_ERROR, None

    def get_unverified_otp_by_public_key(self, public_key: str) -> Optional[Dict[str, Any]]:
        """
        Get unverified OTP by client public key.

        Args:
            public_key: Client's public key (hex string)

        Returns:
            OTP record or None if not found
        """
        from app.core.db.database import get_db_connection_context

        query = """
            SELECT id, email, mobile_number, country_code, public_key, encrypted_secret_share,
                   device_id, api_url, random_number, otp_id, delivery_method, expires_at, attempts, max_attempts,
                   is_verified, created_at, updated_at
            FROM otp
            WHERE public_key = %s AND is_verified = FALSE
            ORDER BY created_at DESC LIMIT 1
        """
        try:
            with get_db_connection_context() as conn:
                with conn.cursor(dictionary=True) as cursor:
                    cursor.execute(query, (public_key,))
                    result = cursor.fetchone()
                    if result:
                        logger.debug(f"Found unverified OTP for public_key: {public_key[:16]}...")
                    return result
        except MySQLError as e:
            logger.error(f"Error fetching unverified OTP for public_key {public_key[:16]}...: {e}")
            return None

    def update_otp(self, identifier: str, update_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Update OTP record by email or mobile number.

        Args:
            identifier: Email or mobile number
            update_data: Dict of fields to update

        Returns:
            Updated OTP record or None if failed
        """
        from app.core.db.database import get_db_connection_context

        if not update_data:
            return None

        _validate_otp_columns(update_data)

        # Determine if identifier is email or mobile number
        identifier_field = 'mobile_number' if identifier.startswith('+') else 'email'

        # Build SET clause with special handling for encrypted_secret_share
        # Use MySQL's conditional assignment to preserve existing value when new value is NULL
        set_items = []
        update_values = []
        for k, v in update_data.items():
            if k == 'encrypted_secret_share':
                # Only update encrypted_secret_share if new value is NOT NULL
                # This prevents broadcasts from clearing the secret share
                set_items.append(f"{k} = CASE WHEN %s IS NOT NULL THEN %s ELSE {k} END")
                update_values.extend([v, v])
            else:
                set_items.append(f"{k} = %s")
                update_values.append(v)
        set_clause = ", ".join(set_items)
        update_values.append(identifier)  # For WHERE clause

        # Include new columns in returning fields
        returning_fields = "id, email, mobile_number, country_code, public_key, encrypted_secret_share, device_id, api_url, random_number, otp_id, delivery_method, expires_at, attempts, max_attempts, is_verified, created_at, updated_at"

        query = f"""
            UPDATE otp
            SET {set_clause}, updated_at = CURRENT_TIMESTAMP
            WHERE {identifier_field} = %s
        """

        try:
            with get_db_connection_context() as conn:
                with conn.cursor(dictionary=True) as cursor:
                    cursor.execute(query, tuple(update_values))
                    conn.commit()
                    # Fetch the updated record (MariaDB doesn't support UPDATE ... RETURNING)
                    select_query = f"""
                        SELECT {returning_fields}
                        FROM otp
                        WHERE {identifier_field} = %s
                    """
                    cursor.execute(select_query, (identifier,))
                    result = cursor.fetchone()
                    if result:
                        logger.debug(f"Updated OTP record: {result.get('id')}")
                    return result
        except MySQLError as e:
            logger.error(f"Error updating OTP for {identifier_field} {identifier}: {e}")
            return None

    def update_otp_by_public_key(self, public_key: str, update_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Update OTP record by public key.

        Args:
            public_key: Client's public key (hex string)
            update_data: Dict of fields to update

        Returns:
            Updated OTP record or None if failed
        """
        from app.core.db.database import get_db_connection_context

        if not update_data:
            return None

        _validate_otp_columns(update_data)

        # Build SET clause with special handling for encrypted_secret_share
        set_items = []
        update_values = []
        for k, v in update_data.items():
            if k == 'encrypted_secret_share':
                set_items.append(f"{k} = CASE WHEN %s IS NOT NULL THEN %s ELSE {k} END")
                update_values.extend([v, v])
            else:
                set_items.append(f"{k} = %s")
                update_values.append(v)
        set_clause = ", ".join(set_items)
        update_values.append(public_key)  # For WHERE clause

        returning_fields = "id, email, mobile_number, country_code, public_key, encrypted_secret_share, device_id, api_url, random_number, otp_id, delivery_method, expires_at, attempts, max_attempts, is_verified, created_at, updated_at"

        query = f"""
            UPDATE otp
            SET {set_clause}, updated_at = CURRENT_TIMESTAMP
            WHERE public_key = %s
        """

        try:
            with get_db_connection_context() as conn:
                with conn.cursor(dictionary=True) as cursor:
                    cursor.execute(query, tuple(update_values))
                    conn.commit()
                    # Fetch the updated record
                    select_query = f"""
                        SELECT {returning_fields}
                        FROM otp
                        WHERE public_key = %s
                    """
                    cursor.execute(select_query, (public_key,))
                    result = cursor.fetchone()
                    if result:
                        logger.debug(f"Updated OTP record by public_key: {result.get('id')}")
                    return result
        except MySQLError as e:
            logger.error(f"Error updating OTP for public_key {public_key[:16]}...: {e}")
            return None

    def increment_otp_attempts(self, identifier: str) -> bool:
        """
        Increment OTP attempt counter.

        Args:
            identifier: Email or mobile number

        Returns:
            True if successful
        """
        from app.core.db.database import get_db_connection_context

        identifier_field = 'mobile_number' if identifier.startswith('+') else 'email'
        query = f"""
            UPDATE otp
            SET attempts = attempts + 1, updated_at = CURRENT_TIMESTAMP
            WHERE {identifier_field} = %s
        """

        try:
            with get_db_connection_context() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(query, (identifier,))
                    conn.commit()
                    success = cursor.rowcount > 0
                    if success:
                        logger.debug(f"Incremented OTP attempts for {identifier_field}: {identifier}")
                    return success
        except MySQLError as e:
            logger.error(f"Error incrementing OTP attempts for {identifier_field} {identifier}: {e}")
            return False

    def mark_otp_verified(self, identifier: str) -> bool:
        """
        Mark OTP as verified.

        Args:
            identifier: Email or mobile number

        Returns:
            True if successful
        """
        from app.core.db.database import get_db_connection_context

        identifier_field = 'mobile_number' if identifier.startswith('+') else 'email'
        query = f"""
            UPDATE otp
            SET is_verified = TRUE, updated_at = CURRENT_TIMESTAMP
            WHERE {identifier_field} = %s
        """

        try:
            with get_db_connection_context() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(query, (identifier,))
                    conn.commit()
                    success = cursor.rowcount > 0
                    if success:
                        logger.info(f"Marked OTP as verified for {identifier_field}: {identifier}")
                    return success
        except MySQLError as e:
            logger.error(f"Error marking OTP as verified for {identifier_field} {identifier}: {e}")
            return False

    def mark_otp_verified_by_public_key(self, public_key: str) -> bool:
        """
        Mark OTP as verified by public_key.

        Args:
            public_key: The public key identifier

        Returns:
            True if successful
        """
        from app.core.db.database import get_db_connection_context

        query = """
            UPDATE otp
            SET is_verified = TRUE, updated_at = CURRENT_TIMESTAMP
            WHERE public_key = %s
        """

        try:
            with get_db_connection_context() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(query, (public_key,))
                    conn.commit()
                    success = cursor.rowcount > 0
                    if success:
                        logger.info(f"Marked OTP as verified for public_key: {public_key[:16]}...")
                    return success
        except MySQLError as e:
            logger.error(f"Error marking OTP as verified for public_key {public_key[:16]}...: {e}")
            return False

    def delete_otp(self, identifier: str) -> bool:
        """
        Delete OTP record by email or mobile number.

        Args:
            identifier: Email or mobile number

        Returns:
            True if successful
        """
        identifier_field = 'mobile_number' if identifier.startswith('+') else 'email'
        return self._delete_record(identifier_field, identifier)

    def delete_otp_by_public_key(self, public_key: str) -> bool:
        """
        Delete OTP record by public key.

        Args:
            public_key: Client's public key

        Returns:
            True if successful
        """
        from app.core.db.database import get_db_connection_context

        query = """
            DELETE FROM otp
            WHERE public_key = %s
        """
        try:
            with get_db_connection_context() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(query, (public_key,))
                    conn.commit()
                    deleted = cursor.rowcount > 0
                    if deleted:
                        logger.info(f"Deleted OTP for public_key: {public_key[:16]}...")
                    return deleted
        except MySQLError as e:
            logger.error(f"Error deleting OTP by public_key: {e}")
            return False

    def otp_exists(self, identifier: str) -> bool:
        """
        Check if OTP exists for email or mobile number.

        Args:
            identifier: Email or mobile number

        Returns:
            True if exists
        """
        identifier_field = 'mobile_number' if identifier.startswith('+') else 'email'
        return self._record_exists(identifier_field, identifier)

    def cleanup_expired_otps(self) -> int:
        """
        Clean up expired OTP records.

        Returns:
            Number of records deleted
        """
        from app.core.db.database import get_db_connection_context

        query = """
            DELETE FROM otp
            WHERE expires_at IS NOT NULL AND expires_at < UTC_TIMESTAMP()
        """

        try:
            with get_db_connection_context() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(query)
                    deleted_count = cursor.rowcount
                    conn.commit()
                    if deleted_count > 0:
                        logger.info(f"Cleaned up {deleted_count} expired OTP records")
                    return deleted_count
        except MySQLError as e:
            logger.error(f"Error cleaning up expired OTPs: {e}")
            return 0

    def get_otp_by_otp_code(self, otp_code: str) -> Optional[Dict[str, Any]]:
        """
        Get OTP by the actual OTP code (random_number).

        This method is used for secret share recovery where the user provides
        the actual OTP code they received via SMS.

        Args:
            otp_code: The actual OTP code received by user (random_number)

        Returns:
            OTP record or None if not found
        """
        from app.core.db.database import get_db_connection_context

        query = """
            SELECT id, mobile_number, country_code, public_key, encrypted_secret_share,
                   device_id, api_url, random_number, otp_id, delivery_method, expires_at, attempts, max_attempts,
                   is_verified, created_at, updated_at
            FROM otp
            WHERE random_number = %s
              AND is_verified = FALSE
              AND (expires_at IS NULL OR expires_at > UTC_TIMESTAMP())
        """
        try:
            with get_db_connection_context() as conn:
                with conn.cursor(dictionary=True) as cursor:
                    cursor.execute(query, (otp_code,))
                    result = cursor.fetchone()
                    if result:
                        logger.debug(f"Found valid OTP for code: {otp_code[:4]}***")
                    else:
                        logger.debug(f"No valid OTP found for code: {otp_code[:4]}***")
                    return result
        except MySQLError as e:
            logger.error(f"Error fetching OTP for code {otp_code[:4]}***: {type(e).__name__}")
            return None

    def get_otp_by_code(self, otp_code: str) -> Optional[Dict[str, Any]]:
        """
        Alias for get_otp_by_otp_code().

        Get OTP by the actual OTP code (random_number).

        This method is used for temp key recovery flow where we traverse:
        OTP code -> mobile_number -> identity_id -> face_biometrics

        Args:
            otp_code: The actual OTP code received by user (random_number)

        Returns:
            OTP record or None if not found
        """
        return self.get_otp_by_otp_code(otp_code)

    def get_all_unverified_otps(self) -> List[Dict[str, Any]]:
        """
        Get all unverified OTPs (regardless of expiry).

        This is used for startup sync with peer instances.
        IMPORTANT: Does NOT filter by expiry because a down instance may come back
        up after an OTP expired and still needs to verify against it.
        Expiry should only be checked during OTP verification, not during sync.

        Returns:
            List of unverified OTP records
        """
        from app.core.db.database import get_db_connection_context

        query = """
            SELECT id, mobile_number, country_code, email, public_key, encrypted_secret_share,
                   random_number, otp_id, delivery_method, expires_at, attempts, max_attempts,
                   is_verified, created_at, updated_at
            FROM otp
            WHERE is_verified = FALSE
        """
        try:
            with get_db_connection_context() as conn:
                with conn.cursor(dictionary=True) as cursor:
                    cursor.execute(query)
                    results = cursor.fetchall()
                    logger.debug(f"Found {len(results)} unverified OTPs for sync")
                    return results
        except MySQLError as e:
            logger.error(f"Error fetching all unverified OTPs: {type(e).__name__}")
            return []

    def validate_otp_for_job(
        self,
        job_id: str,
        mobile_number: str,
        otp_code: str
    ) -> Dict[str, Any]:
        """
        Validate OTP using job timestamp instead of current time.

        This approach handles instance downtime gracefully:
        - OTP validity is based on when the JOB was created, not current time
        - When instance comes back up, it validates based on job.created_at timestamp
        - This works even if the instance was down when OTP "expired"

        Args:
            job_id: The job ID to get created_at timestamp from
            mobile_number: Mobile number for OTP lookup
            otp_code: OTP code to verify

        Returns:
            Dict with validation result:
            {
                'valid': bool,
                'message': str,
                'otp_status': str,
                'job_created_at': datetime,
                'otp_created_at': datetime
            }
        """
        from app.core.db.database import get_db_connection_context
        from datetime import timedelta

        # Get job to find created_at timestamp
        job_query = """
            SELECT created_at FROM document_analysis_jobs WHERE id = %s
        """
        job_created_at = None

        try:
            with get_db_connection_context() as conn:
                with conn.cursor(dictionary=True) as cursor:
                    cursor.execute(job_query, (job_id,))
                    job_result = cursor.fetchone()
                    if job_result:
                        job_created_at = job_result['created_at']
        except MySQLError as e:
            logger.error(f"Error fetching job {job_id}: {e}")
            return {
                'valid': False,
                'message': 'Failed to fetch job for validation',
                'otp_status': 'error'
            }

        if not job_created_at:
            return {
                'valid': False,
                'message': 'Job not found',
                'otp_status': 'job_not_found'
            }

        # Get OTP by mobile number (don't check expiry here)
        otp = self.get_otp_by_mobile_number(mobile_number)
        if not otp:
            return {
                'valid': False,
                'message': 'No OTP found for this mobile number',
                'otp_status': 'not_found',
                'job_created_at': job_created_at
            }

        # Check if already verified
        if otp.get('is_verified'):
            return {
                'valid': False,
                'message': 'OTP has already been used',
                'otp_status': 'already_used',
                'job_created_at': job_created_at,
                'otp_created_at': otp.get('created_at')
            }

        # Check attempts limit
        attempts = otp.get('attempts', 0)
        max_attempts = otp.get('max_attempts', 3)
        if attempts >= max_attempts:
            return {
                'valid': False,
                'message': 'Maximum verification attempts exceeded',
                'otp_status': 'max_attempts_exceeded',
                'job_created_at': job_created_at,
                'otp_created_at': otp.get('created_at')
            }

        # Verify OTP code
        if otp.get('random_number') != otp_code:
            # Increment attempts counter
            self.increment_otp_attempts(mobile_number)
            return {
                'valid': False,
                'message': 'Invalid OTP code',
                'otp_status': 'invalid_code',
                'job_created_at': job_created_at,
                'otp_created_at': otp.get('created_at'),
            }

        # Validate using job timestamp instead of current time
        # OTP is valid if job was created within validity window of OTP creation
        otp_created_at = otp.get('created_at')
        valid_window_seconds = 300  # 5 minutes

        # Calculate time difference between job creation and OTP creation
        # Handle naive datetime
        if otp_created_at and job_created_at:
            if otp_created_at.tzinfo is None:
                otp_created_at = otp_created_at.replace(tzinfo=job_created_at.tzinfo)
            time_diff = abs((job_created_at - otp_created_at).total_seconds())

            if time_diff > valid_window_seconds:
                return {
                    'valid': False,
                    'message': f'Job timestamp outside OTP validity window ({time_diff}s > {valid_window_seconds}s)',
                    'otp_status': 'window_exceeded',
                    'job_created_at': job_created_at,
                    'otp_created_at': otp_created_at,
                    'time_diff_seconds': time_diff
                }

        # OTP is valid - mark as verified but don't delete
        self.mark_otp_verified(mobile_number)

        return {
            'valid': True,
            'message': 'OTP validated successfully using job timestamp',
            'otp_status': 'verified',
            'job_created_at': job_created_at,
            'otp_created_at': otp_created_at,
            'otp_id': otp.get('otp_id'),
            'expires_at': otp.get('expires_at')
        }

    def validate_otp_with_signed_timestamp(
        self,
        client_timestamp: int,
        mobile_number: str,
        otp_code: str
    ) -> Dict[str, Any]:
        """
        Validate OTP using signed client timestamp instead of database timestamp.

        The signed timestamp is cryptographically bound to the request via ECDSA,
        making it tamper-resistant and more secure than database timestamps.

        This method is preferred over validate_otp_for_job() because:
        1. The timestamp is signed by the client (cannot be forged)
        2. It represents when the client actually made the request
        3. Not dependent on database job records

        Args:
            client_timestamp: Unix timestamp from signed request (cryptographically verified)
            mobile_number: Mobile number for OTP lookup
            otp_code: OTP code to verify

        Returns:
            Dict with validation result:
            {
                'valid': bool,
                'message': str,
                'otp_status': str,
                'client_timestamp': datetime,
                'otp_created_at': datetime
            }
        """
        from datetime import datetime

        # Convert unix timestamp to datetime
        client_datetime = datetime.fromtimestamp(client_timestamp)

        # Get OTP by mobile number
        otp = self.get_otp_by_mobile_number(mobile_number)
        if not otp:
            return {
                'valid': False,
                'message': 'No OTP found for this mobile number',
                'otp_status': 'not_found',
                'client_timestamp': client_datetime
            }

        # Check if already verified
        if otp.get('is_verified'):
            return {
                'valid': False,
                'message': 'OTP has already been used',
                'otp_status': 'already_used',
                'client_timestamp': client_datetime,
                'otp_created_at': otp.get('created_at')
            }

        # Check attempts limit
        attempts = otp.get('attempts', 0)
        max_attempts = otp.get('max_attempts', 3)
        if attempts >= max_attempts:
            return {
                'valid': False,
                'message': 'Maximum verification attempts exceeded',
                'otp_status': 'max_attempts_exceeded',
                'client_timestamp': client_datetime,
                'otp_created_at': otp.get('created_at')
            }

        # Verify OTP code
        if otp.get('random_number') != otp_code:
            self.increment_otp_attempts(mobile_number)
            return {
                'valid': False,
                'message': 'Invalid OTP code',
                'otp_status': 'invalid_code',
                'client_timestamp': client_datetime,
                'otp_created_at': otp.get('created_at'),
            }

        # Validate using signed client timestamp
        otp_created_at = otp.get('created_at')
        valid_window_seconds = 300  # 5 minutes

        if otp_created_at and client_datetime:
            if otp_created_at.tzinfo is None:
                otp_created_at = otp_created_at.replace(tzinfo=client_datetime.tzinfo)
            time_diff = abs((client_datetime - otp_created_at).total_seconds())

            if time_diff > valid_window_seconds:
                return {
                    'valid': False,
                    'message': f'Client timestamp outside OTP validity window ({time_diff}s > {valid_window_seconds}s)',
                    'otp_status': 'window_exceeded',
                    'client_timestamp': client_datetime,
                    'otp_created_at': otp_created_at,
                    'time_diff_seconds': time_diff
                }

        # OTP is valid - mark as verified
        self.mark_otp_verified(mobile_number)

        return {
            'valid': True,
            'message': 'OTP validated successfully using signed client timestamp',
            'otp_status': 'verified',
            'client_timestamp': client_datetime,
            'otp_created_at': otp_created_at,
            'otp_id': otp.get('otp_id'),
            'expires_at': otp.get('expires_at')
        }

    def get_otp_without_expiry_check(self, mobile_number: str) -> Optional[Dict[str, Any]]:
        """
        Get OTP by mobile number WITHOUT checking expiry.

        This is used for validation where expiry is checked separately
        based on job timestamp rather than current time.

        Args:
            mobile_number: Mobile number with country code

        Returns:
            OTP record or None if not found
        """
        from app.core.db.database import get_db_connection_context

        query = """
            SELECT id, mobile_number, country_code, public_key, encrypted_secret_share,
                   device_id, api_url, random_number, otp_id, delivery_method, expires_at, attempts, max_attempts,
                   is_verified, created_at, updated_at
            FROM otp
            WHERE mobile_number = %s
        """
        try:
            with get_db_connection_context() as conn:
                with conn.cursor(dictionary=True) as cursor:
                    cursor.execute(query, (mobile_number,))
                    result = cursor.fetchone()
                    if result:
                        logger.debug(f"Found OTP (no expiry check) for mobile_number: {mobile_number}")
                    return result
        except MySQLError as e:
            masked_number = f"+******{mobile_number[-4:]}" if mobile_number and len(mobile_number) > 4 else mobile_number
            logger.error(f"Error fetching OTP for mobile_number {masked_number}: {type(e).__name__}")
            return None
