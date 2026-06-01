"""Bootstrap script for frozen PyInstaller executable."""
import sys
import os

# In frozen mode, PyInstaller handles module imports automatically.
# In dev mode, we need to add src/ to sys.path.
if not getattr(sys, 'frozen', False):
    _root = os.path.dirname(os.path.abspath(__file__))
    _src = os.path.join(_root, "src")
    if os.path.isdir(_src) and _src not in sys.path:
        sys.path.insert(0, _src)

from nmr_match.ui.main_window import main
main()
