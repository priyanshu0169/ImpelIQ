"""The ASGI entry point:  uvicorn shopsage.api.main:app"""

from shopsage.api.app import create_app

app = create_app()
