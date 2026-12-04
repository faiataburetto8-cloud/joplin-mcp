"""Opt-in image attachment tool. No arbitrary local file or private URL access."""
import asyncio
import base64
import binascii
import hashlib
import http.client
import io
import ipaddress
import re
import socket
import ssl
import tempfile
import time
from pathlib import Path
from typing import Annotated, Literal, Optional
from urllib.parse import urlsplit, urlunsplit, quote

from PIL import Image
from pydantic import Field

from joplin_mcp import note_view
from joplin_mcp.config import get_config
from joplin_mcp.fastmcp_server import (
    JoplinIdType, create_tool, get_joplin_client, validate_joplin_id,
)
from joplin_mcp.notebook_utils import validate_notebook_access

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 20_000_000
FORMATS = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp", "GIF": "gif"}
LOCK = asyncio.Lock()


def _resolve_public(host):
    addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    if not addresses:
        raise ValueError("Image host has no addresses")
    for family, _, _, _, addr in addresses:
        ip = ipaddress.ip_address(addr[0])
        if not ip.is_global or ip.is_multicast or ip.is_reserved:
            raise ValueError("Image host must resolve only to public addresses")
        if getattr(ip, "ipv4_mapped", None) is not None:
            raise ValueError("Mapped IPv6 addresses are not accepted")
    return addresses[0]


class _PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host, address):
        super().__init__(host, 443, timeout=10, context=ssl.create_default_context())
        self.address = address

    def connect(self):
        family, socktype, proto, _, addr = self.address
        raw = socket.socket(family, socktype, proto)
        try:
            raw.settimeout(self.timeout)
            raw.connect(addr)
            self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
        except BaseException:
            raw.close()
            raise


def _download(url):
    if len(url) > 4096 or any(ord(c) <= 32 or ord(c) == 127 for c in url):
        raise ValueError("Invalid image URL")
    parts = urlsplit(url)
    if (parts.scheme != "https" or not parts.hostname or parts.username is not None
            or parts.password is not None or parts.port not in (None, 443)
            or parts.fragment or "\\" in url):
        raise ValueError("Only public HTTPS image URLs on port 443 are supported")
    host = parts.hostname.encode("idna").decode("ascii")
    if "." not in host or host.endswith("."):
        raise ValueError("A public image hostname is required")
    address = _resolve_public(host)
    conn = _PinnedHTTPS(host, address)
    deadline = time.monotonic() + 30
    try:
        path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
        if parts.query:
            path += "?" + quote(parts.query, safe="/%:@!$&'()*+,;=?-._~")
        conn.request("GET", path, headers={"User-Agent": "JoplinMCP-ImageAttachment/1.0 (based on https://github.com/alondmnt/joplin-mcp)",
                                           "Accept": "image/*", "Accept-Encoding": "identity"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("Image server did not return HTTP 200; redirects are not followed")
        if response.getheader("Content-Encoding", "identity").lower() != "identity":
            raise ValueError("Encoded HTTP responses are not accepted")
        length = response.getheader("Content-Length")
        if length is not None and int(length) > MAX_BYTES:
            raise ValueError("Image exceeds 8 MiB")
        data = bytearray()
        while True:
            if time.monotonic() > deadline:
                raise ValueError("Image download timed out")
            chunk = response.read1(min(65536, MAX_BYTES + 1 - len(data)))
            if not chunk:
                return bytes(data)
            data.extend(chunk)
            if len(data) > MAX_BYTES:
                raise ValueError("Image exceeds 8 MiB")
    finally:
        conn.close()


def _decode(data):
    if len(data) > ((MAX_BYTES + 2) // 3) * 4:
        raise ValueError("Image exceeds 8 MiB")
    try:
        return base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError("Invalid base64 image data") from None


def _image_type(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Image must contain at most 8 MiB")
    try:
        with Image.open(io.BytesIO(data), formats=list(FORMATS)) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Image exceeds 20 megapixels")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Animated images are not supported")
            fmt = FORMATS[image.format]
            image.verify()
        with Image.open(io.BytesIO(data), formats=list(FORMATS)) as image:
            image.load()
        return fmt
    except (OSError, SyntaxError, KeyError, Image.DecompressionBombError):
        raise ValueError("Invalid or unsupported image (PNG, JPEG, WebP or GIF)") from None


def _note(client, note_id, config):
    note = client.get_note(note_id, fields="id,parent_id,body,updated_time,deleted_time,markup_language")
    if config.has_notebook_allowlist:
        validate_notebook_access(note.parent_id, allowlist_entries=config.notebook_allowlist)
    if getattr(note, "deleted_time", 0):
        raise ValueError("Cannot attach to a deleted note")
    if getattr(note, "markup_language", 1) not in (None, 1):
        raise ValueError("Only Markdown notes are supported")
    return note


def _find_existing(client, note_id, title, digest, body):
    for page in range(1, 101):
        result = client.get_resources(note_id=note_id, fields="id,title,size", page=page, limit=100)
        for resource in result.items:
            if resource.title == title and getattr(resource, "size", MAX_BYTES + 1) <= MAX_BYTES:
                rid = validate_joplin_id(resource.id)
                if f":/{rid}" in body and hashlib.sha256(client.get_resource_file(rid)).hexdigest() == digest:
                    return rid
        if not result.has_more:
            return None
    raise ValueError("Too many existing resources to check safely")


@create_tool("attach_image", "Attach image")
async def attach_image(
    note_id: Annotated[JoplinIdType, Field(description="Target Markdown note ID")],
    image_url: Annotated[Optional[str], Field(description="Direct public HTTPS image URL; no redirects")] = None,
    image_base64: Annotated[Optional[str], Field(description="Raw base64 image bytes, alternatively to URL")] = None,
    alt_text: Annotated[str, Field(description="Image description", max_length=200)] = "Image",
    position: Literal["beginning", "end"] = "end",
    replace_text: Annotated[Optional[str], Field(description="Replace this exact unique text instead of appending/prepending")] = None,
) -> str:
    """Store an image as a Joplin resource and embed it in a Markdown note.

    Supply exactly one source. Supports PNG, JPEG, WebP and static GIF up to
    8 MiB/20 MP. No local filesystem paths, private addresses, or redirects.
    Same-image retries on a note are deduplicated. Public URL source is recorded
    without query parameters, which can contain credentials.
    """
    config = get_config()
    if not config.is_tool_enabled("attach_image") or not config.is_tool_enabled("edit_note"):
        raise ValueError("Image attachment requires explicitly enabled attach_image and edit_note")
    note_id = validate_joplin_id(note_id)
    if (image_url is None) == (image_base64 is None):
        raise ValueError("Provide exactly one of image_url or image_base64")
    if replace_text == "":
        raise ValueError("Replacement text must not be empty")
    client = get_joplin_client()
    async with LOCK:
        initial = _note(client, note_id, config)
        data = await asyncio.to_thread(_download, image_url) if image_url is not None else _decode(image_base64)
        ext = await asyncio.to_thread(_image_type, data)
        digest = hashlib.sha256(data).hexdigest()
        title = f"image-{digest}.{ext}"
        note = _note(client, note_id, config)
        if (note.body, note.parent_id, note.updated_time) != (initial.body, initial.parent_id, initial.updated_time):
            raise ValueError("Note changed during image retrieval; retry")
        body = note.body or ""
        existing = _find_existing(client, note_id, title, digest, body)
        if existing:
            return f"ATTACH_IMAGE: Already attached (resource_id: {existing})"
        if replace_text is not None and body.count(replace_text) != 1:
            raise ValueError("Replacement text must occur exactly once")
        alt = re.sub(r"[\x00-\x1f\x7f<>\[\]\\!`*_]", " ", alt_text).strip() or "Image"
        with tempfile.TemporaryDirectory(prefix="joplin-image-") as directory:
            path = Path(directory) / title
            path.write_bytes(data)
            rid = validate_joplin_id(client.add_resource(str(path), title=title))
        # Do not delete the resource on a failed/ambiguous note update: the
        # request could have succeeded on the server before a timeout.
        try:
            latest = _note(client, note_id, config)
            if (latest.body, latest.parent_id, latest.updated_time) != (note.body, note.parent_id, note.updated_time):
                raise ValueError("Note changed before attachment; resource may remain unattached")
            markdown = f"![{alt}](:/{rid})"
            if image_url:
                parts = urlsplit(image_url)
                source = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
                markdown += "\n\nSource: <" + quote(source, safe=":/%.-_~") + ">"
            if replace_text is not None:
                new_body = body.replace(replace_text, markdown, 1)
            elif position == "beginning":
                new_body = markdown + "\n\n" + body
            else:
                new_body = body + "\n\n" + markdown
            note_view.modify_note(client, note_id, body=new_body)
        except Exception:
            raise ValueError(f"Note update not confirmed; check resource {rid} before retrying") from None
        return f"ATTACH_IMAGE: Attached image (resource_id: {rid})"
