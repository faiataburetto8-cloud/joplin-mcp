import base64
import io
import socket
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from conftest import override_config
from joplin_mcp.tools import images

NOTE = "1" * 32
RESOURCE = "2" * 32


def png():
    f = io.BytesIO()
    Image.new("RGB", (2, 2), "red").save(f, format="PNG")
    return f.getvalue()


def mock_client():
    client = MagicMock()
    client.get_note.return_value = SimpleNamespace(
        parent_id="3" * 32, body="original", updated_time=1,
        deleted_time=0, markup_language=1)
    client.get_resources.return_value = SimpleNamespace(items=[], has_more=False)
    client.add_resource.return_value = RESOURCE
    return client


@pytest.mark.parametrize("address", ["127.0.0.1", "10.0.0.1", "169.254.169.254",
                                    "100.64.0.1", "192.168.0.1", "::1", "fc00::1",
                                    "::ffff:127.0.0.1", "224.0.0.1"])
def test_private_address_denied(address):
    with patch.object(socket, "getaddrinfo", return_value=[
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 443))]):
        with pytest.raises(ValueError, match="public"):
            images._resolve_public("example.org")


@pytest.mark.parametrize("url", ["http://example.org/a", "file:///etc/passwd",
                                 "https://user:pw@example.org/a", "https://example.org:8443/a",
                                 "https://localhost/a", "https://example.org/a#x"])
def test_unsafe_urls(url):
    with patch.object(images, "_resolve_public") as resolve:
        with pytest.raises(ValueError):
            images._download(url)
        resolve.assert_not_called()


def test_validation():
    assert images._image_type(png()) == "png"
    with pytest.raises(ValueError):
        images._image_type(b"not an image")
    with pytest.raises(ValueError):
        images._decode("not base64!")
    with patch.object(images, "MAX_PIXELS", 1):
        with pytest.raises(ValueError, match="megapixels"):
            images._image_type(png())


@pytest.mark.asyncio
async def test_attach_and_deduplicate():
    c = mock_client()
    data = png()
    encoded = base64.b64encode(data).decode()
    with override_config(tools={"attach_image": True}), patch.object(images, "get_joplin_client", return_value=c):
        result = await images.attach_image.fn(NOTE, image_base64=encoded, replace_text="original")
        assert RESOURCE in result
        c.modify_note.assert_called_once_with(NOTE, body=f"![Image](:/{RESOURCE})")
        from hashlib import sha256
        c.get_note.return_value.body = f"![Image](:/{RESOURCE})"
        c.get_resources.return_value.items = [SimpleNamespace(id=RESOURCE, title=f"image-{sha256(data).hexdigest()}.png", size=len(data))]
        c.get_resource_file.return_value = data
        assert "Already attached" in await images.attach_image.fn(NOTE, image_base64=encoded)
        assert c.add_resource.call_count == 1


@pytest.mark.asyncio
async def test_disabled_or_denied():
    c = mock_client()
    with override_config(tools={"attach_image": False}), patch.object(images, "get_joplin_client", return_value=c):
        with pytest.raises(ValueError, match="explicitly enabled"):
            await images.attach_image.fn(NOTE, image_url="https://example.org/image")
        c.get_note.assert_not_called()
    with override_config(tools={"attach_image": True, "edit_note": False}):
        with pytest.raises(ValueError, match="explicitly enabled"):
            await images.attach_image.fn(NOTE, image_url="https://example.org/image")
    with override_config(tools={"attach_image": True}, notebook_allowlist=[]), patch.object(images, "get_joplin_client", return_value=c), patch.object(images, "validate_notebook_access", side_effect=ValueError("denied")), patch.object(images, "_download") as download:
        with pytest.raises(ValueError, match="denied"):
            await images.attach_image.fn(NOTE, image_url="https://example.org/image")
        download.assert_not_called()
        c.add_resource.assert_not_called()


@pytest.mark.asyncio
async def test_replace_missing_no_upload():
    c = mock_client()
    with override_config(tools={"attach_image": True}), patch.object(images, "get_joplin_client", return_value=c):
        with pytest.raises(ValueError, match="exactly once"):
            await images.attach_image.fn(NOTE, image_base64=base64.b64encode(png()).decode(), replace_text="missing")
        c.add_resource.assert_not_called()
