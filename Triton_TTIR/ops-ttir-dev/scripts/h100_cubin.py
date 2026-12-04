"""Identify the executable sections of 64-bit, little-endian CUDA ELF images."""

import hashlib
import struct


def cubin_text(binary):
    """Dictionary of kernel section name -> exact native instruction byte SHA256."""
    if (
        binary[:6] != b"\x7fELF\x02\x01"
        or struct.unpack_from("<H", binary, 18)[0] != 190
    ):
        raise ValueError("Expected a 64-bit little-endian CUDA ELF")
    table = struct.unpack_from("<Q", binary, 40)[0]
    stride, count, names = struct.unpack_from("<HHH", binary, 58)
    # ELF64_Shdr: sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size.
    entries = [
        struct.unpack_from("<IIQQQQ", binary, table + i * stride) for i in range(count)
    ]
    strings = entries[names][4]
    result = {}
    for name, _, flags, _, offset, size in entries:
        if flags & 4:  # SHF_EXECINSTR
            start = strings + name
            section = binary[start : binary.index(b"\0", start)].decode()
            result[section] = hashlib.sha256(binary[offset : offset + size]).hexdigest()
    if not result:
        raise ValueError("CUDA ELF has no executable section")
    return result


def index_binaries(cache):
    """Index this run’s compiler products by their full ELF hash."""
    result = {}
    for path in cache.rglob("*.cubin"):
        binary = path.read_bytes()
        digest = hashlib.sha256(binary).hexdigest()
        if digest not in result:
            result[digest] = cubin_text(binary)
    return result
