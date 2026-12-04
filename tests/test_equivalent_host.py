from pathlib import Path

from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from birdtrip.equivalent import EquivalentHost

ROOT = Path(__file__).resolve().parent.parent


def client():
    app = Starlette(routes=[Route('/', lambda request: PlainTextResponse('birdtrip'))])
    app.add_middleware(EquivalentHost, directory=ROOT / 'frontend-equivalent',
                       hostname='equivalent.zachmcd.nyc')
    return TestClient(app)


def test_converter_host_and_assets():
    c = client()
    h = {'host': 'equivalent.zachmcd.nyc'}
    r = c.get('/?mode=im&time=36000', headers=h)
    assert r.status_code == 200 and 'Race time converter' in r.text
    for asset in ['app.js', 'model.js', 'data.js', 'style.css']:
        assert c.get('/' + asset, headers=h).status_code == 200
    assert c.get('/data.js', headers=h).text == (ROOT / 'frontend-equivalent/data.js').read_text()


def test_birdtrip_hosts_preserved():
    c = client()
    for host in ['zachmcd.nyc', 'www.zachmcd.nyc', 'birdtrip-zmcda.fly.dev']:
        assert c.get('/', headers={'host': host}).text == 'birdtrip'
    assert c.get('/', headers={'host': 'EQUIVALENT.ZACHMCD.NYC:443'}).status_code == 200


def test_missing_files_are_404_and_traversal_cannot_read_server_code():
    c = client()
    for path in ['/missing.js', '/%2e%2e/birdtrip/api.py', '/.env']:
        assert c.get(path, headers={'host': 'equivalent.zachmcd.nyc'}).status_code == 404
