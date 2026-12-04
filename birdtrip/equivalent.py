"""Serve the Equivalent static app on its own hostname, sharing this Fly machine."""
from pathlib import Path

from starlette.middleware.exceptions import ExceptionMiddleware
from starlette.staticfiles import StaticFiles


class EquivalentHost:
    def __init__(self, app, directory: str | Path, hostname: str):
        self.app = app
        self.hostname = hostname.lower()
        self.static = ExceptionMiddleware(StaticFiles(directory=directory, html=True))

    async def __call__(self, scope, receive, send):
        if scope['type'] == 'http':
            host = next((v.decode('latin-1') for k, v in scope['headers']
                         if k.lower() == b'host'), '')
            host = host.split(':', 1)[0].rstrip('.').lower()
            if host == self.hostname:
                await self.static(scope, receive, send)
                return
        await self.app(scope, receive, send)
