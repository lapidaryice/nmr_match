"""Bootstrap script for frozen PyInstaller executable."""
import sys
import os

# Add the source tree to sys.path
_root = os.path.dirname(os.path.abspath(__file__))
_src = os.path.join(_root, "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

from nmr_match.ui.main_window import main
main()
