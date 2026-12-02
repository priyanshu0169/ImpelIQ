"""The admin dashboard package."""

import os

# Gradio phones home (usage analytics, version checks) unless told not to. This is an
# internal admin tool that may see client content, so it stays quiet. Set before
# gradio is imported by dashboard.py.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
