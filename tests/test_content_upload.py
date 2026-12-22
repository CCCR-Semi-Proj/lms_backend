from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.backend.admin.router import parse_content_upload, require_admin


def test_upload_parses_multipart_and_preserves_json():
    app = FastAPI()
    app.dependency_overrides[require_admin] = lambda: object()

    @app.post("/upload")
    def upload(result=Depends(parse_content_upload)):
        body, pdf = result
        return {"body": body.model_dump(), "pdf": pdf.decode("ascii") if pdf else None}

    client = TestClient(app)
    response = client.post("/upload", data={"unitId": "u1"}, files={"file": ("test.pdf", b"%PDF-test")})
    assert response.status_code == 200
    assert response.json()["pdf"] == "%PDF-test"
    assert response.json()["body"]["fileName"] == "test.pdf"
    response = client.post("/upload", data={"unitId": "u1"}, files={"file": ("test.md", b"# Hello")})
    assert response.json()["body"]["body"] == "# Hello"
    response = client.post("/upload", json={"unitId": "u1", "fileName": "x.md", "body": "hello"})
    assert response.json()["body"]["body"] == "hello"
    assert client.post("/upload", data={"unitId": "u1"}, files={"file": ("x.pdf", b"bad")}).status_code == 400
