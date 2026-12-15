"""Factory for face recognition backend (DeepFace)."""

from typing import Optional
from app.core.logger import get_logger
from app.helper.face_recognition_base import FaceRecognitionBase

_face_recognition_backend: Optional[FaceRecognitionBase] = None
_backend_name: Optional[str] = None


def get_face_recognition_backend() -> FaceRecognitionBase:
    """Get the DeepFace recognition backend instance."""
    global _face_recognition_backend, _backend_name

    if _face_recognition_backend is None:
        from app.helper.deepface_helper import DeepfaceHelper
        _face_recognition_backend = DeepfaceHelper()
        _backend_name = 'deepface'
        get_logger().info("Using DeepFace backend for face recognition")

    return _face_recognition_backend


def get_backend_name() -> str:
    """Get the name of the currently configured backend."""
    global _backend_name

    if _backend_name is None:
        get_face_recognition_backend()

    return _backend_name


def get_model_name() -> str:
    """
    Get the model name for database storage.

    Returns:
        Model name (e.g., 'deepface_vgg-face')
    """
    backend = get_face_recognition_backend()
    return backend.get_model_name()
