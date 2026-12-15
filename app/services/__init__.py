from app.utils import unique_random_generator

from app.core import key_pair, scalsa20_crypto
from app.core.logger import get_logger

from .key_service import KeyService
from .otp_service import OTPService
from .verification_state_service import VerificationStateService
from .ecies_encryption_service import get_ecies_encryption_service, ECIESEncryptionService
from app.repositories import (
    user_key_repository,
    otp_repository,
)

_services_logger = get_logger()


class _ComprehensivePhotoHolmesServiceLazy:
    """Lazy proxy so importing app.services does not eagerly initialize PhotoHolmes models."""

    _instance = None

    @classmethod
    def _get_instance(cls):
        if cls._instance is None:
            from .comprehensive_photoholmes_service import ComprehensivePhotoHolmesService
            cls._instance = ComprehensivePhotoHolmesService()
        return cls._instance

    def __getattr__(self, name):
        return getattr(self._get_instance(), name)


comprehensive_photoholmes_service = _ComprehensivePhotoHolmesServiceLazy()

key_service = KeyService(
    user_key_repository,
    key_pair,
    scalsa20_crypto,
)

# Initialize OTP broadcast service for HTTP-based inter-instance communication
otp_broadcast_service = None
try:
    from .otp_broadcast_service import otp_broadcast_service as broadcast_svc
    otp_broadcast_service = broadcast_svc
    _services_logger.info("OTP broadcast service initialized")
except Exception as e:
    _services_logger.warning(f"OTP broadcast service not available: {e}")
    otp_broadcast_service = None

otp_service = OTPService(
    unique_random_generator,
    otp_repository,
    otp_broadcast_service=otp_broadcast_service,
)

__all__ = [
    "comprehensive_photoholmes_service",
    "key_service",
    "otp_service",
    "otp_broadcast_service",
    "VerificationStateService",
    "get_ecies_encryption_service",
    "ECIESEncryptionService",
]
