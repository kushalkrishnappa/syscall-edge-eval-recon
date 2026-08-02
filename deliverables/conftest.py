"""Put the deliverables/ project root on sys.path for `import src`.

pytest imports this conftest before collecting tests, and (in the default
"prepend" import mode) inserts this file's directory at the front of sys.path.
The explicit insert below makes the intent obvious and keeps `from src import
...` working regardless of the working directory the test run is launched from.
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
