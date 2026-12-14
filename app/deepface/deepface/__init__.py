# Add the parent directory to sys.path so 'from deepface.xxx' imports work
# This allows the forked deepface to use its original absolute imports
import sys
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
_deepface_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.isdir(os.path.join(_deepface_parent, ".deepface")):
    os.environ.setdefault("DEEPFACE_HOME", _deepface_parent)
if _deepface_parent not in sys.path:
    sys.path.insert(0, _deepface_parent)

__version__ = "0.0.97"
