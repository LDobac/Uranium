import struct

import pytest

from uranium import replay as rp
from uranium.replay import chk, cmd, container, header, mpq


def _block(frame: int, body: bytes) -> bytes:
    return struct.pack("<IB", frame, len(body)) + body


def _header(frames: int = 100) -> bytearray:
    h = bytearray(container.HEADER_SIZE)
    h[1:5] = struct.pack("<I", frames)
    h[0xA1 + 4] = 0
    h[0xA1 + 8] = header.KIND_HUMAN
    h[0xA1 + 9] = header.RACE_TERRAN
    h[0xA1 + 11] = ord("p")
    return h


def test_crc32_openbw_variant_040_r1():
    assert container.crc32(b"123456789") == 0xCBF43926 ^ 0xFFFFFFFF


def test_legacy_writer_round_trip_040_r1():
    h = bytes(i & 0xFF for i in range(container.HEADER_SIZE))
    commands = bytes((i * 7) & 0xFF for i in range(20000))
    f = container.write_legacy(h, commands, b"\x01\x02\x03")
    assert container.detect(f) == container.Format.LEGACY
    s = container.read(f)
    assert (s.header, s.commands, s.map, s.unit_limit) == (h, commands, b"\x01\x02\x03", None)


def test_truncated_and_bad_files_040_r1():
    with pytest.raises(rp.ReplayError, match="too short"):
        container.read(b"\0" * 10)
    f = container.write_legacy(bytes(container.HEADER_SIZE), b"abc", b"map")
    with pytest.raises(rp.ReplayError, match="truncated"):
        container.read(f[:-2])
    bad = bytearray(container.write_legacy(bytes(container.HEADER_SIZE), b"", b""))
    bad[12:16] = b"XXXX"
    with pytest.raises(rp.ReplayError, match="checksum"):
        container.read(bytes(bad))
    good = container.write_legacy(bytes(container.HEADER_SIZE), b"abc", b"map")
    flipped = bytearray(good)
    flipped[-1] ^= 1
    with pytest.raises(rp.ReplayError, match="map section: section checksum mismatch"):
        container.read(bytes(flipped))


def test_map_title_cp949_and_utf8_040_r15():
    assert header.decode_title(bytes([0xC5, 0xF5, 0xC8, 0xA5]) + b" 1.3") == "투혼 1.3"
    assert header.decode_title(bytes([0xC5, 0xF5, 0xC8])) == "투"
    assert header.decode_title("\x07투혼 \x051.4".encode()) == "\x07투혼 \x051.4"
    utf8 = "| 서킷브레이커".encode()
    assert header.decode_title(utf8[:-1]) == "| 서킷브레이"
    assert header.decode_title(b"| iCCup | Fighting Spirit ") == "| iCCup | Fighting Spirit "
    assert "�" in header.decode_title(b"\xff\xff\xff")
    h = bytearray(container.HEADER_SIZE)
    h[0x61:0x65] = bytes([0xC5, 0xF5, 0xC8, 0xA5])
    assert header.parse(bytes(h)).map_name == "투혼"


def test_parse_and_reencode_blocks_040_r1():
    raw = _block(10, bytes([0, 0x09, 2, 0x34, 0x12, 0x35, 0x12, 0, 0x14, 1, 0, 2, 0, 0xFF, 0xFF, 0xE4, 0, 0]))
    raw += _block(11, bytes([1, 0x13, 1, 3, 1, 0x57, 1]))
    blocks = cmd.parse(raw)
    assert len(blocks) == 2
    assert blocks[0].cmds[0].op == cmd.SELECT
    assert blocks[0].cmds[0].data == bytes([2, 0x34, 0x12, 0x35, 0x12])
    assert [c.op for c in blocks[1].cmds] == [cmd.HOTKEY, cmd.LEAVE_GAME]
    assert cmd.encode(blocks) == raw
    sl = _block(4, bytes([0, 0x06]) + struct.pack("<I", 3) + b"abc")
    assert cmd.parse(sl)[0].cmds[0].data == struct.pack("<I", 3) + b"abc"


def test_unknown_or_overrunning_opcode_is_error_013_r2():
    with pytest.raises(rp.ReplayError, match="unknown opcode"):
        cmd.parse(_block(1, bytes([0, 0x77, 0])))
    with pytest.raises(rp.ReplayError, match="runs past its block"):
        cmd.parse(_block(1, bytes([0, 0x14, 1, 2])))


def test_scr_commands_convert_to_legacy_013_r6():
    sel = cmd.Cmd(5, 0, cmd.SELECT_121, bytes([2, 0x34, 0x12, 0, 0, 0x35, 0x12, 0, 0]))
    assert cmd.to_legacy(sel, None) == cmd.Cmd(5, 0, cmd.SELECT, bytes([2, 0x34, 0x12, 0x35, 0x12]))
    rc = cmd.Cmd(5, 0, cmd.RIGHT_CLICK_121, bytes([1, 0, 2, 0, 0xAA, 0xBB, 0, 0, 0xE4, 0, 1]))
    assert cmd.to_legacy(rc, None).data == bytes([1, 0, 2, 0, 0xAA, 0xBB, 0xE4, 0, 1])
    assert cmd.to_legacy(rc, None).op == cmd.RIGHT_CLICK
    to = cmd.Cmd(5, 0, cmd.TARGETED_ORDER_121, bytes([1, 0, 2, 0, 0xAA, 0xBB, 0, 0, 0xE4, 0, 0x0E, 0]))
    assert len(cmd.to_legacy(to, None).data) == cmd.FIXED_SIZE[cmd.TARGETED_ORDER]
    un = cmd.Cmd(5, 0, cmd.UNLOAD_121, bytes([0xAA, 0xBB, 0, 0]))
    assert cmd.to_legacy(un, None) == cmd.Cmd(5, 0, cmd.UNLOAD, bytes([0xAA, 0xBB]))
    assert cmd.to_legacy(cmd.Cmd(5, 0, cmd.UNLOAD_121, bytes([0xAA, 0xBB, 1, 0])), None).data == bytes([0xAA, 0xBB])


def test_extended_limit_tags_map_to_legacy_013_r6():
    assert cmd.map_tag(0x2CC3, 3400) == 0x0E1F
    assert cmd.map_tag(0x2CC3, None) == 0x2CC3
    assert cmd.map_tag(0x2CC3, 1700) == 0x2CC3
    assert cmd.map_tag(0xFFFF, 3400) == 0xFFFF
    assert cmd.map_tag(0x0005, 3400) == 0x0005
    assert cmd.map_tag(0x1_0C64, 3400) == (3172 - 1700) | 8 << 11
    assert cmd.map_tag(0x0D48, 3400) == 1700
    with pytest.raises(rp.ReplayError):
        cmd.map_tag(0x1FFF, 4000)
    sel = cmd.Cmd(1, 0, cmd.SELECT_121, bytes([1, 0xC3, 0x2C, 0, 0]))
    assert cmd.to_legacy(sel, 3400).data == bytes([1, 0x1F, 0x0E])


def test_opcode_classes_match_openbw_actions_013_r2():
    assert cmd.openbw(cmd.SELECT) == cmd.OpenBw.SUPPORTED
    assert cmd.openbw(cmd.TARGETED_ORDER) == cmd.OpenBw.SUPPORTED
    assert cmd.openbw(cmd.LEAVE_GAME) == cmd.OpenBw.SUPPORTED
    assert cmd.openbw(0x10) == cmd.OpenBw.DROP_NO_EFFECT
    assert cmd.openbw(0x55) == cmd.OpenBw.DROP_NO_EFFECT
    assert cmd.openbw(0x1D) == cmd.OpenBw.UNHANDLED
    assert (cmd.FIXED_SIZE[0x5D], cmd.openbw(0x5D)) == (4, cmd.OpenBw.DROP_NO_EFFECT)


def _sec(name: bytes, body: bytes) -> bytes:
    return name + struct.pack("<i", len(body)) + body


def _strx(strings: list[bytes]) -> bytes:
    n = len(strings)
    offs, data = [], b""
    for s in strings:
        offs.append(4 + 4 * n + len(data))
        data += s + b"\0"
    return struct.pack("<I", n) + b"".join(struct.pack("<I", o) for o in offs) + data


def _openbw_strings(b: bytes) -> list[bytes]:
    n = struct.unpack_from("<H", b)[0]
    out = []
    for i in range(n):
        o = struct.unpack_from("<H", b, 2 + 2 * i)[0]
        out.append(b[o:b.index(b"\0", o)])
    return out


def test_scr_ver_and_strx_become_openbw_chk_013_r6():
    strings = [b"KnockOut 1.4", b"", b"Force 1", b"KnockOut 1.4"]
    m = _sec(b"VER ", struct.pack("<H", 206)) + _sec(b"DIM ", bytes([128, 0, 128, 0])) + _sec(b"STRx", _strx(strings)) + _sec(b"SPRP", bytes([1, 0, 3, 0]))
    secs = chk.sections(chk.to_legacy(m))
    assert [n for n, _ in secs] == [b"VER ", b"DIM ", b"STR ", b"SPRP"]
    assert secs[0][1] == struct.pack("<H", 205)
    assert _openbw_strings(secs[2][1]) == strings
    legacy = _sec(b"VER ", struct.pack("<H", 205)) + _sec(b"STR ", bytes([1, 0, 4, 0, ord("a"), 0]))
    assert chk.to_legacy(legacy) == legacy
    v64 = _sec(b"VER ", struct.pack("<H", 64)) + _sec(b"STRx", _strx([b"x"]))
    assert chk.sections(chk.to_legacy(v64))[0][1] == struct.pack("<H", 63)


def test_strx_replaces_stale_str_bad_offsets_and_garbage_013_r6():
    b = struct.pack("<III", 2, 12, 9999) + b"ok\0"
    m = _sec(b"VER ", struct.pack("<H", 206)) + _sec(b"STR ", bytes([0, 0])) + _sec(b"STRx", b)
    secs = chk.sections(chk.to_legacy(m))
    strs = [s for n, s in secs if n == b"STR "]
    assert len(strs) == 1 and _openbw_strings(strs[0]) == [b"ok", b""]
    g = _sec(b"VER ", struct.pack("<H", 206)) + _sec(b"STRx", _strx([b"x"])) + b"JUNKJUNK\xff\xff"
    assert chk.to_legacy(g).endswith(b"JUNKJUNK\xff\xff")


def test_mpq_hash_and_decrypt_040_r1():
    assert mpq.hash_name("(hash table)", 3) == 0xC3AF3770
    assert mpq.hash_name("(block table)", 3) == 0xEC83B3A3
    plain = bytes(range(64))
    t = mpq.crypt_table()
    k, seed, words = 0x12345678, 0xEEEEEEEE, []
    for i in range(16):
        seed = (seed + t[0x400 + (k & 0xFF)]) & mpq.M32
        v = struct.unpack_from("<I", plain, 4 * i)[0]
        words.append(v ^ ((k + seed) & mpq.M32))
        k = ((((~k) << 0x15) + 0x11111111) & mpq.M32) | (k >> 0x0B)
        seed = (v + seed + (seed << 5) + 3) & mpq.M32
    assert mpq.decrypt(struct.pack("<16I", *words), 0x12345678) == plain


def test_conversion_round_trip_013_r7():
    h = bytes(_header())
    blocks = [cmd.Block(3, (cmd.Cmd(3, 0, cmd.SELECT_121, bytes([1, 7, 0, 0, 0])), cmd.Cmd(3, 0, cmd.TRAIN, bytes([7, 0])), cmd.Cmd(3, 5, cmd.TRAIN, bytes([7, 0]))))]
    rep = rp.Replay(rp.Format.MODERN_121, header.parse(h), h, blocks, b"\x09" * 10, None)
    back = rp.parse(rep.to_legacy_file())
    assert back.format == rp.Format.LEGACY
    assert list(back.cmds()) == [cmd.to_legacy(c, None) for c in rep.cmds() if c.player == 0]
    assert back.map == rep.map
    assert len(back.active_players()) == 1
    assert back.player_stats()[0].cmds == 2
    rep.roundtrip_check()
    bad = rp.Replay(rp.Format.MODERN_121, header.parse(h), h, [cmd.Block(3, (cmd.Cmd(3, 0, 0x1D, b""),))], b"", None)
    with pytest.raises(rp.ReplayError, match="not handled by OpenBW"):
        bad.to_legacy_file()


def test_player_stats_apm_040_r1():
    h = bytes(_header(frames=2000))
    cmds = tuple(cmd.Cmd(f, 0, cmd.TRAIN if f % 2 else cmd.HOTKEY, bytes([7, 0])) for f in range(100, 1530, 10))
    rep = rp.Replay(rp.Format.LEGACY, header.parse(h), h, [cmd.Block(c.frame, (c,)) for c in cmds], b"", None)
    s = rep.player_stats()[0]
    assert (s.cmds, s.last_cmd_frame, s.train_build) == (143, 1520, 0)
    assert s.apm == int(143 / (1520 * 42 / 60000) + 0.5)


@pytest.mark.cpp
def test_legacy_implode_chunks_040_r1():
    aiai = bytes([0x00, 0x04, 0x82, 0x24, 0x25, 0x8F, 0x80, 0x7F])
    body = struct.pack("<II", container.crc32(b"AIAIAIAIAIAIA"), 1) + struct.pack("<I", len(aiai)) + aiai
    r = container._Reader(body, container.Format.LEGACY)
    assert r.section(13, "t") == b"AIAIAIAIAIAIA"


def test_cmddump_json_050_r9():
    from uranium import replay
    from uranium.replay import cmd, container, header

    h = bytearray(container.HEADER_SIZE)
    h[1:5] = (100).to_bytes(4, "little")
    h[0xA1 + 4] = 0
    h[0xA1 + 8] = 2
    h[0xA1 + 9] = header.RACE_TERRAN
    h[0xA1 + 11] = ord("p")
    blocks = [cmd.Block(3, (cmd.Cmd(3, 0, cmd.BUILD, bytes([0x1E, 0x10, 0x00, 0x20, 0x00, 0x7D, 0x00])),))]
    rep = replay.Replay(container.Format.LEGACY, header.parse(bytes(h)), bytes(h), blocks, b"", None)
    assert rep.cmddump("g1.rep") == {"rep": "g1.rep", "frames": 100, "players": [{"id": 0, "race": 1}], "cmds": [[3, 0, cmd.BUILD, "1e100020007d00"]]}


def test_cmddump_cli_error_line_is_json(tmp_path, capsys):
    import json

    from uranium.__main__ import main

    bad = tmp_path / "sub" / "a.rep"
    bad.parent.mkdir()
    bad.write_bytes(b"x")
    assert main(["cmddump", str(bad)]) == 1
    assert json.loads(capsys.readouterr().out)["error"] == "unreadable replay"
