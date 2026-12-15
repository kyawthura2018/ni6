from enum import Enum


class Endpoint(str, Enum):
    API_PREFIX = "/api"

    HEALTH = f"{API_PREFIX}/health"

    GET_KEY = f"{API_PREFIX}/key/public-key"
    CREATE_KEY = f"{API_PREFIX}/key/create"
    OTP_NUMBER = f"{API_PREFIX}/otp/random-number/{{length}}"
