from fastapi import APIRouter, status, Body, Request, HTTPException
from app import limiter
from app.dto.otp import SignedOTPRequest, EncryptedOTPResponse
from app.services.otp_service import OTPService
from app.core.logger import get_logger

router = APIRouter(tags=["OTP"])
logger = get_logger()


@router.post(
    "/api/otp/",
    response_model=EncryptedOTPResponse,
    status_code=status.HTTP_200_OK,
)
@limiter.limit("10/10minutes")
async def request_signed_otp(
    request: Request,
    payload: SignedOTPRequest = Body(...),
):
    """
    Request OTP with signature verification and encrypted response.

    **SECURE ENDPOINT** - Creates user_identity and user_keys records.

    **Security Features:**
    - ECDSA signature verification (proves key ownership)
    - Creates user_identity_index and user_keys records
    - Returns encrypted OTP (hybrid encryption)

    **Rate Limiting:** 10 requests per 10 minutes per client IP

    **Request Body:**
    - client_public_key: Client's public key (hex)
    - mobile_number: Mobile number WITHOUT country code/prefix (e.g., '5551234567'). Optional - if not provided, OTP is only returned in encrypted response.
    - country_code: ISO country code (e.g., 'US', 'SG', 'GB'). Required if mobile_number is provided.
    - secret_share: Shamir secret share (format: '{index}:{base64}')
    - otp_length: OTP length (default 6)
    - timestamp: Unix timestamp for replay protection
    - signature: ECDSA signature of "otp:{timestamp}"
    - target_server_public_key: Server public key for response encryption
    - generate_otp: Whether to generate OTP (default: true). Set to false for instances that should only store secret shares.

    **Response (200 OK):**
    Encrypted envelope containing:
    - otp: The generated OTP code
    - otp_id: Unique identifier for this OTP
    - expires_at: Expiration timestamp
    - sent_at: When OTP was sent
    - user_identity_id: Created user identity ID

    **Authentication:**
    - Sign the message "otp:{timestamp}" with your private key
    - Timestamp must be within 5 minutes (replay protection)

    **Decryption:**
    - Client must decrypt response using their private key
    - Use hybrid crypto: ECDH for key exchange, AES-256-GCM for payload
    """
    try:
        # Create OTP service
        otp = OTPService()

        # Process signed OTP request
        result = await otp.process_signed_request(
            client_public_key=payload.client_public_key,
            mobile_number=payload.mobile_number,
            country_code=payload.country_code,
            secret_share=payload.secret_share,
            secret_share_encrypted=payload.secret_share_encrypted,
            timestamp=payload.timestamp,
            signature_r=payload.signature.r,
            signature_s=payload.signature.s,
            target_server_public_key=payload.target_server_public_key,
            otp_length=payload.otp_length,
            generate_otp=payload.generate_otp,
            gesture_mode=payload.gesture_mode,
            device_id=payload.device_id,
            api_url=payload.api_url
        )

        if result['success']:
            if payload.mobile_number:
                logger.info(
                    f"Signed OTP request processed for {payload.mobile_number}, "
                    f"user_identity_id: {result.get('user_identity_id')}"
                )
            else:
                logger.info(
                    f"Signed OTP request processed for {payload.client_public_key[:16]}..., "
                    f"user_identity_id: {result.get('user_identity_id')}"
                )
            return EncryptedOTPResponse(**result['encrypted_response'])
        else:
            raise HTTPException(
                status_code=400,
                detail=result['error']
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing signed OTP request: {type(e).__name__}: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Failed to process OTP request"
        )


@router.post(
    "/api/otp/recovery",
    response_model=EncryptedOTPResponse,
    status_code=status.HTTP_200_OK,
)
@limiter.limit("10/10minutes")
async def request_recovery_otp(
    request: Request,
    payload: SignedOTPRequest = Body(...),
):
    """
    Generate and send OTP for recovery flow (temporary key).

    This endpoint does NOT insert into user_keys table. It's used for
    secret share recovery where a temporary key is used for OTP verification.

    Differences from /api/otp/:
    - No user_identity creation
    - No user_keys insertion
    - No user_identity_id in response
    - No secret_share needed (can be omitted from request)

    Request model: SignedOTPRequest
    Response model: EncryptedOTPResponse
    """
    try:
        # Create OTP service
        otp = OTPService()

        # Process recovery OTP request (no user_keys insert)
        result = await otp.process_recovery_request(
            client_public_key=payload.client_public_key,
            mobile_number=payload.mobile_number,
            country_code=payload.country_code,
            timestamp=payload.timestamp,
            signature_r=payload.signature.r,
            signature_s=payload.signature.s,
            target_server_public_key=payload.target_server_public_key,
            otp_length=payload.otp_length,
            generate_otp=payload.generate_otp,
            gesture_mode=payload.gesture_mode
        )

        if result['success']:
            if payload.mobile_number:
                logger.info(
                    f"Recovery OTP request processed for {payload.mobile_number}"
                )
            else:
                logger.info(
                    f"Recovery OTP request processed for {payload.client_public_key[:16]}..."
                )
            return EncryptedOTPResponse(**result['encrypted_response'])
        else:
            raise HTTPException(
                status_code=400,
                detail=result['error']
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing recovery OTP request: {type(e).__name__}")
        raise HTTPException(
            status_code=500,
            detail="Failed to process recovery OTP request"
        )
