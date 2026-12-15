import os as _os
_os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
_repo_deepface_home = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "deepface")
if _os.path.isdir(_os.path.join(_repo_deepface_home, ".deepface")):
    _os.environ.setdefault("DEEPFACE_HOME", _repo_deepface_home)

from .logger import get_logger
from .db.database import get_db_connection, Database
from .key.secp256k1 import KeyPair
from .key.scalsa20_crypto import Scalsa20Crypto


class _PsccnetFunctionsLazy:
    _functions = None

    @classmethod
    def _load_functions(cls):
        if cls._functions is None:
            from .psccnet_model import psccnet_get_model_sync, psccnet_get_device_sync
            cls._functions = {
                'psccnet_get_model_sync': psccnet_get_model_sync,
                'psccnet_get_device_sync': psccnet_get_device_sync,
            }
        return cls._functions

    def __getattr__(self, name):
        return self._load_functions()[name]


_psccnet_functions = _PsccnetFunctionsLazy()
psccnet_get_model_sync = lambda *args, **kwargs: _psccnet_functions.psccnet_get_model_sync(*args, **kwargs)
psccnet_get_device_sync = lambda *args, **kwargs: _psccnet_functions.psccnet_get_device_sync(*args, **kwargs)


class _AdaptiveGetModelLazy:
    _func = None

    @classmethod
    def _load_func(cls):
        if cls._func is None:
            from .adaptive_model import adaptive_get_model as _func
            cls._func = _func
        return cls._func

    def __call__(self, *args, **kwargs):
        return self._load_func()(*args, **kwargs)


adaptive_get_model = _AdaptiveGetModelLazy()


class _DoctrModelLazy:
    _class = None

    @classmethod
    def _load_class(cls):
        if cls._class is None:
            from .doctr_model import DoctrModel as _DoctrModelClass
            cls._class = _DoctrModelClass
        return cls._class

    def __getattr__(self, name):
        return getattr(self._load_class(), name)

    def __call__(self, *args, **kwargs):
        return self._load_class()(*args, **kwargs)


DoctrModel = _DoctrModelLazy()

logger = get_logger()
key_pair = KeyPair()
scalsa20_crypto = Scalsa20Crypto()

_doctr_model_instance = None


def get_doctr_model():
    """Get lazy-loaded Doctr model instance."""
    global _doctr_model_instance
    if _doctr_model_instance is None:
        _doctr_model_instance = DoctrModel().get_model()
    return _doctr_model_instance


__all__ = [
    "logger",
    "get_doctr_model",
    "adaptive_get_model",
    "psccnet_get_model_sync",
    "psccnet_get_device_sync",
    "get_db_connection",
    "key_pair",
    "scalsa20_crypto",
    "Database",
]
