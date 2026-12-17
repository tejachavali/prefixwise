"""The `image_reencoded` detail (#380): a changed block that is the same once each image in it is replaced by its
format and size in pixels. A client re-encoded or recompressed an image it resends; the cause stays what the
change is (an earlier message rewritten: history_edit).

The images are built here byte for byte (the runtime and the test extra have no image library): real PNGs,
compressed at two zlib levels, are the same picture in other bytes, as a client that decodes and re-encodes an
image sends it. The GIF, WebP and JPEG cases are headers in the layout their specifications give (GIF89a, the
WebP container's VP8, VP8L and VP8X chunks, JPEG's markers up to its frame header), enough for the size reader.

Covers the size reader, the fingerprint (the pictured hash, keyed and memoised like the others, only on a block
with an image), the classifier, the record on the wire to and from a 0.19.0 collector, and the proxy end to end.
"""

import base64
import copy
import json
import random
import struct
import zlib
from dataclasses import fields

import pytest
from test_details import a_usage, body, proxy, turn

from prefixwise.classifier import (IMAGE_NOTE, IMAGE_REENCODED, WHITESPACE_ONLY, MissCause, RequestSnapshot, classify,
                                   first_divergence)
from prefixwise.collector import Collector
from prefixwise.fingerprint import BlockFingerprint, Fingerprinter, image_shape, pictured_text
from prefixwise.fixes import DETAIL_ADVICE
from prefixwise.findings import DETAIL_FIX, DETAIL_PLAIN
from prefixwise.ledger import Ledger
from prefixwise.pricing import PriceTable
from prefixwise.proxy import extract_blocks
from prefixwise.records import PICTURED_TAG, RecordError, TurnRecord


def png(w=40, h=30, level=9, seed=1):
    """A real PNG of w x h random RGB pixels, its data compressed at zlib `level`."""
    rnd = random.Random(seed)
    raw = b"".join(b"\x00" + bytes(rnd.randrange(256) for _ in range(w * 3)) for _ in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, level)) + chunk(b"IEND", b""))


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


FILL = bytes(random.Random(7).randrange(256) for _ in range(2000))  # (so the base64 is 1 KB or more)


def gif(w, h):
    return b"GIF89a" + struct.pack("<HH", w, h) + b"\xf7\x00\x00" + FILL


def webp(chunk, w, h):
    if chunk == b"VP8 ":
        payload = b"\x00\x00\x00" + b"\x9d\x01\x2a" + struct.pack("<HH", w, h)
    elif chunk == b"VP8L":
        payload = b"\x2f" + struct.pack("<I", (w - 1) | (h - 1) << 14)
    else:  # VP8X: flags, reserved, then canvas width and height less one, 24 bits each
        payload = b"\x00\x00\x00\x00" + (w - 1).to_bytes(3, "little") + (h - 1).to_bytes(3, "little")
    body_ = b"WEBP" + chunk + struct.pack("<I", len(payload)) + payload + FILL
    return b"RIFF" + struct.pack("<I", len(body_)) + body_


def jpeg(w, h, exif=0):
    """SOI, JFIF APP0, `exif` bytes of APP1 segments (EXIF sits there, before the frame header; a segment holds at
    most 65,533), a quantization table, the baseline frame header (SOF0) with the size, then the start of scan."""
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    app1 = b"".join(b"\xff\xe1" + struct.pack(">H", n + 2) + bytes(n)
                    for n in [65533] * (exif // 65533) + ([exif % 65533] if exif % 65533 else []))
    dqt = b"\xff\xdb" + struct.pack(">H", 67) + b"\x00" + bytes(range(64))
    sof = b"\xff\xc0" + struct.pack(">HBHHB", 17, 8, h, w, 3) + b"\x01\x22\x00\x02\x11\x01\x03\x11\x01"
    return b"\xff\xd8" + app0 + app1 + dqt + sof + b"\xff\xda" + FILL


# -- the size reader --------------------------------------------------------------------

def test_the_size_reader_reads_each_format_from_its_bytes():
    cases = {
        b64(png(40, 30)): "png:40x30",
        "data:image/png;base64," + b64(png(7, 300)): "png:7x300",
        b64(gif(640, 480)): "gif:640x480",
        b64(webp(b"VP8 ", 1024, 768)): "webp:1024x768",
        b64(webp(b"VP8L", 300, 200)): "webp:300x200",
        b64(webp(b"VP8X", 5000, 4000)): "webp:5000x4000",
        b64(jpeg(1920, 1080)): "jpeg:1920x1080",
        b64(jpeg(1920, 1080, exif=60000)): "jpeg:1920x1080",  # the frame header after a 60 kB EXIF block
        base64.urlsafe_b64encode(jpeg(800, 600)).decode().rstrip("="): "jpeg:800x600",
    }
    for data, shape in cases.items():
        assert image_shape(data) == shape, shape


def test_the_format_comes_from_the_bytes_not_the_media_type():
    assert image_shape("data:image/jpeg;base64," + b64(png(40, 30))) == "png:40x30"


def test_data_that_is_not_an_image_so_read_has_no_shape():
    assert image_shape(b64(FILL)) is None  # random bytes
    assert image_shape(b64(b"%PDF-1.7\n" + FILL)) is None  # a document
    assert image_shape(b64(gif(0, 480))) is None  # no size
    assert image_shape(b64(jpeg(800, 600, exif=250_000))) is None  # its frame header past what is read
    assert image_shape("not base64 at all!" * 100) is None
    assert image_shape(b64(b"\xff\xd8\xff\xda" + FILL)) is None  # a scan before any frame header


# -- the fingerprint ------------------------------------------------------------------

def image_message(data, text="what is in this picture?"):
    return {"role": "user", "content": [{"type": "text", "text": text},
                                        {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                                     "data": data}}]}


def test_only_a_block_with_an_image_has_a_pictured_hash():
    fp = Fingerprinter()
    assert fp.fingerprint_block("messages", 0, {"role": "user", "content": "hi " * 500}).pictured == ""
    assert fp.fingerprint_block("messages", 0, image_message(b64(FILL))).pictured == ""  # data, not an image
    a = fp.fingerprint_block("messages", 0, image_message(b64(png(level=9))))
    b = fp.fingerprint_block("messages", 0, image_message(b64(png(level=1))))
    assert a.canonical != b.canonical and a.masked != b.masked  # the cause rules see a change
    assert a.pictured == b.pictured and len(a.pictured) == 64 and a.pictured != a.canonical
    for other in (png(40, 31), png(41, 30)):  # another size
        assert fp.fingerprint_block("messages", 0, image_message(b64(other))).pictured != a.pictured
    assert fp.fingerprint_block("messages", 0, image_message(b64(png()), text="what else?")).pictured != a.pictured


def test_pictured_text_keeps_data_that_is_not_an_image():
    data = b64(FILL)
    text = json.dumps({"a": b64(png()), "b": data})
    out = pictured_text(text)
    assert out is not None and data in out and b64(png()) not in out and "png:40x30" in out
    assert pictured_text(json.dumps({"b": data})) is None


def test_the_pictured_hash_is_keyed_and_memoised():
    msg = image_message(b64(png()))
    plain = Fingerprinter().fingerprint_block("messages", 0, msg)
    k1 = Fingerprinter(hmac_key=b"k1").fingerprint_block("messages", 0, msg)
    k2 = Fingerprinter(hmac_key=b"k2").fingerprint_block("messages", 0, msg)
    assert len({plain.pictured, k1.pictured, k2.pictured}) == 3
    fp = Fingerprinter()
    first = fp.fingerprint_block("messages", 0, msg)
    assert len(fp._masked_cache[first.canonical, False]) == 5  # (masked, kinds, unspaced, first_at, pictured)
    assert fp.fingerprint_block("messages", 0, msg).pictured == first.pictured


# -- the classifier, on consecutive turns ------------------------------------------------

def chat(image, user="thanks, go on", system="You are a careful agent."):
    """An OpenAI chat body: a system prompt, a user message with an image, the reply, a new user turn."""
    return {"model": "gpt-5.6", "messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                     {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}}]},
        {"role": "assistant", "content": "a chart of sales"},
        {"role": "user", "content": user}]}


def snapshot(b, fp=None):
    fp = fp or Fingerprinter()
    return RequestSnapshot(model=b["model"], provider="openai", blocks=fp.fingerprint_blocks(extract_blocks(b, "openai")),
                           prompt_tokens=6000, cached_tokens=0, gap_seconds=10.0)


BEFORE = b64(png(level=9))


def test_an_image_resent_in_other_bytes_gets_the_detail_and_keeps_its_cause():
    c = classify(snapshot(chat(BEFORE)), snapshot(chat(b64(png(level=1)))))
    assert c.cause is MissCause.HISTORY_EDIT and c.legit is False and c.detail == IMAGE_REENCODED
    assert c.evidence.endswith(IMAGE_NOTE)
    # (the same with a per-install key: both turns keyed alike)
    fp = Fingerprinter(hmac_key=b"k")
    assert classify(snapshot(chat(BEFORE), fp), snapshot(chat(b64(png(level=1))), fp)).detail == IMAGE_REENCODED


def test_a_resized_or_reformatted_image_gets_no_detail():
    for after in (png(40, 31), png(80, 60), gif(40, 30)):
        c = classify(snapshot(chat(BEFORE)), snapshot(chat(b64(after))))
        assert c.cause is MissCause.HISTORY_EDIT and c.detail is None and IMAGE_NOTE not in c.evidence


def test_an_image_resent_in_other_bytes_beside_another_change_gets_no_detail():
    reencoded = b64(png(level=1))
    after = chat(reencoded)
    after["messages"][2]["content"] = "a chart of costs"  # the reply edited too
    assert classify(snapshot(chat(BEFORE)), snapshot(after)).detail is None
    c = classify(snapshot(chat(BEFORE)), snapshot(chat(reencoded, system="You are a sloppy agent.")))
    assert c.cause is MissCause.SYSTEM_EDIT and c.detail is None


def test_a_new_picture_of_the_same_format_and_size_also_gets_it():
    """Nothing decodes the picture: another one of the same format and size reads like a re-encoded one. The note
    and the fix ask; neither says the picture is the same (the fix says what it is if it is a new one)."""
    c = classify(snapshot(chat(BEFORE)), snapshot(chat(b64(png(seed=2)))))
    assert c.detail == IMAGE_REENCODED and IMAGE_NOTE.endswith("?)")
    assert "new one" in DETAIL_ADVICE[IMAGE_REENCODED] and IMAGE_REENCODED in DETAIL_PLAIN and IMAGE_REENCODED in DETAIL_FIX


def test_a_whitespace_change_is_still_whitespace_only():
    c = classify(snapshot(chat(BEFORE)), snapshot(chat(BEFORE, system="You are a careful agent.\n")))
    assert c.detail == WHITESPACE_ONLY


def test_first_divergence_says_only_image_bytes_changed():
    fp = Fingerprinter()
    a = fp.fingerprint_blocks(extract_blocks(chat(BEFORE), "openai"))
    b = fp.fingerprint_blocks(extract_blocks(chat(b64(png(level=1))), "openai"))
    assert first_divergence(a, b)["kind"] == "only image bytes changed, same format and size (re-encoded?)"


# -- the proxy, end to end ----------------------------------------------------------------

def anthropic_turns(before, after):
    """Two turns of one conversation whose second resends the first turn's image in `after`'s bytes. (The first
    has a reply in it: a single-message request before another is another conversation, not this one's start.)"""
    opening = [{"role": "user", "content": "look at this"}, {"role": "assistant", "content": "send it"}]
    first = body([*opening, image_message(before)])
    second = body([*opening, image_message(after), {"role": "assistant", "content": "a chart"},
                   {"role": "user", "content": "next"}])
    return first, second


def _records(bodies, key=None):
    p = proxy([a_usage(write5=6000), a_usage(write5=6100)])
    if key:
        p.fingerprinter = Fingerprinter(hmac_key=key)
    seen, real = [], p.collector.ingest
    p.collector.ingest = lambda rec: seen.append(rec) or real(rec)
    for b in bodies:
        turn(p, b)
    return p, seen


def test_through_the_proxy_the_row_has_the_detail():
    p, _ = _records(anthropic_turns(BEFORE, b64(png(level=1))))
    row = p.ledger.recent(1)[0]
    assert row["cause"] == "history_edit" and row["detail"] == IMAGE_REENCODED and IMAGE_NOTE in row["evidence"]


# -- the record on the wire ------------------------------------------------------------

def test_a_0_19_0_collector_accepts_the_record_and_the_detail_survives_the_wire():
    from test_records import _rows
    old_keys = {f.name for f in fields(BlockFingerprint)} - {"pictured"}
    for key in (None, b"k"):
        direct, recs = _records(anthropic_turns(BEFORE, b64(png(level=1))), key)
        again = Collector(Ledger(), PriceTable.load())
        for rec in recs:
            wire = json.loads(json.dumps(rec.to_dict()))
            tagged = [b for b in wire["blocks"] if any(k.startswith(PICTURED_TAG) for k in b["volatile"])]
            assert len(tagged) == 1 and set(tagged[0]) <= old_keys  # only the image's block, never as a key
            back = TurnRecord.from_dict(wire)
            assert [b.pictured for b in back.blocks] == [b.pictured for b in rec.blocks]
            assert [b.volatile for b in back.blocks] == [b.volatile for b in rec.blocks]  # the tag is taken out
            again.ingest(back)
        assert _rows(again.ledger) == _rows(direct.ledger)
        assert again.ledger.recent(1)[0]["detail"] == IMAGE_REENCODED


def test_a_new_collector_reads_an_old_edges_records_without_the_detail():
    direct, recs = _records(anthropic_turns(BEFORE, b64(png(level=1))))
    again = Collector(Ledger(), PriceTable.load())
    for rec in recs:
        wire = json.loads(json.dumps(rec.to_dict()))
        for b in wire["blocks"]:  # as an edge of 0.19.0 sends it
            b["volatile"] = [k for k in b["volatile"] if not k.startswith(PICTURED_TAG)]
        again.ingest(TurnRecord.from_dict(wire))
    old, new = again.ledger.recent(1)[0], direct.ledger.recent(1)[0]
    assert old["cause"] == new["cause"] == "history_edit" and old["avoidable_tokens"] == new["avoidable_tokens"]
    assert new["detail"] == IMAGE_REENCODED and old["detail"] is None


def test_the_collector_refuses_a_malformed_pictured_hash():
    _, [rec] = _records(anthropic_turns(BEFORE, BEFORE)[:1])
    good = json.loads(json.dumps(rec.to_dict()))
    i = next(i for i, b in enumerate(good["blocks"]) if any(k.startswith(PICTURED_TAG) for k in b["volatile"]))
    for bad in ([PICTURED_TAG + "short"], [PICTURED_TAG], [PICTURED_TAG + "a" * 64, PICTURED_TAG + "b" * 64],
                [PICTURED_TAG + "A" * 64]):
        d = copy.deepcopy(good)
        d["blocks"][i]["volatile"] = bad
        with pytest.raises(RecordError):
            TurnRecord.from_dict(d)
    d = copy.deepcopy(good)
    d["blocks"][i]["pictured"] = "a" * 64  # (a key of its own)
    with pytest.raises(RecordError):
        TurnRecord.from_dict(d)
