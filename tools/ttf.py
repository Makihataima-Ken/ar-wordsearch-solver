"""Minimal TrueType reader and rasterizer written from scratch.

Reads the `cmap`, `loca` and `glyf` tables with `struct`, flattens the quadratic
outlines to polygons and fills them with cv2.fillPoly (even-odd rule keeps holes).
Used offline to build letter templates and by the tests to draw synthetic sheets.
No font or text library is involved.
"""

import os
import struct

import cv2
import numpy as np

_SS = 4            # supersampling factor for anti-aliased rendering
_CURVE_STEPS = 8   # line segments per quadratic curve


def font_path(name: str) -> str:
    """Full path of a system font file such as 'arialbd.ttf'."""
    return os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", name)


class Font:
    def __init__(self, path: str):
        with open(path, "rb") as f:
            self._d = f.read()
        d = self._d
        num_tables = struct.unpack_from(">H", d, 4)[0]
        self._tables = {}
        for i in range(num_tables):
            tag, _, off, length = struct.unpack_from(">4sIII", d, 12 + 16 * i)
            self._tables[tag.decode("latin1")] = (off, length)
        head = self._tables["head"][0]
        self.units_per_em = struct.unpack_from(">H", d, head + 18)[0]
        self._long_loca = struct.unpack_from(">h", d, head + 50)[0] == 1
        self._num_glyphs = struct.unpack_from(">H", d, self._tables["maxp"][0] + 4)[0]
        self._cmap = self._read_cmap()
        self._cap_height = max(c[:, 1].max() for c in self.outline("H"))

    # ---- character map -------------------------------------------------
    def _read_cmap(self) -> dict[int, int]:
        d, base = self._d, self._tables["cmap"][0]
        n = struct.unpack_from(">H", d, base + 2)[0]
        subtables = {}
        for i in range(n):
            platform, encoding, off = struct.unpack_from(">HHI", d, base + 4 + 8 * i)
            subtables[(platform, encoding)] = base + off
        for key in ((3, 10), (0, 4), (3, 1), (0, 3)):
            if key in subtables:
                fmt = struct.unpack_from(">H", d, subtables[key])[0]
                if fmt == 12:
                    return self._cmap12(subtables[key])
                if fmt == 4:
                    return self._cmap4(subtables[key])
        raise ValueError("no supported cmap subtable")

    def _cmap4(self, off: int) -> dict[int, int]:
        d = self._d
        seg = struct.unpack_from(">H", d, off + 6)[0] // 2
        p = off + 14
        end = struct.unpack_from(f">{seg}H", d, p)
        start = struct.unpack_from(f">{seg}H", d, p + 2 * seg + 2)
        delta = struct.unpack_from(f">{seg}h", d, p + 4 * seg + 2)
        ro_pos = p + 6 * seg + 2
        range_off = struct.unpack_from(f">{seg}H", d, ro_pos)
        out = {}
        for i in range(seg):
            for c in range(start[i], end[i] + 1):
                if c == 0xFFFF:
                    continue
                if range_off[i] == 0:
                    gid = (c + delta[i]) & 0xFFFF
                else:
                    pos = ro_pos + 2 * i + range_off[i] + 2 * (c - start[i])
                    gid = struct.unpack_from(">H", d, pos)[0]
                    if gid:
                        gid = (gid + delta[i]) & 0xFFFF
                if gid:
                    out[c] = gid
        return out

    def _cmap12(self, off: int) -> dict[int, int]:
        d = self._d
        n = struct.unpack_from(">I", d, off + 12)[0]
        out = {}
        for i in range(n):
            first, last, gid = struct.unpack_from(">III", d, off + 16 + 12 * i)
            for c in range(first, last + 1):
                out[c] = gid + c - first
        return out

    # ---- glyph outlines ------------------------------------------------
    def _glyph_range(self, gid: int) -> tuple[int, int]:
        d, loca, glyf = self._d, self._tables["loca"][0], self._tables["glyf"][0]
        if self._long_loca:
            a, b = struct.unpack_from(">II", d, loca + 4 * gid)
        else:
            a, b = (2 * v for v in struct.unpack_from(">HH", d, loca + 2 * gid))
        return glyf + a, glyf + b

    def _glyph_contours(self, gid: int, depth: int = 0) -> list[np.ndarray]:
        d = self._d
        a, b = self._glyph_range(gid)
        if a == b or depth > 4:
            return []
        n_contours = struct.unpack_from(">h", d, a)[0]
        p = a + 10
        if n_contours < 0:
            return self._composite(p, depth)
        ends = struct.unpack_from(f">{n_contours}H", d, p)
        p += 2 * n_contours
        p += 2 + struct.unpack_from(">H", d, p)[0]          # skip hinting instructions
        n_pts = ends[-1] + 1
        flags = []
        while len(flags) < n_pts:
            f = d[p]
            p += 1
            flags.append(f)
            if f & 8:                                        # repeat flag
                flags.extend([f] * d[p])
                p += 1
        coords = np.zeros((n_pts, 2))
        for axis, short_bit, same_bit in ((0, 2, 16), (1, 4, 32)):
            v = 0
            for i, f in enumerate(flags):
                if f & short_bit:
                    dv = d[p]
                    p += 1
                    v += dv if f & same_bit else -dv
                elif not f & same_bit:
                    v += struct.unpack_from(">h", d, p)[0]
                    p += 2
                coords[i, axis] = v
        on = [bool(f & 1) for f in flags]
        out, first = [], 0
        for e in ends:
            if e - first >= 2:
                out.append(_flatten(coords[first:e + 1], on[first:e + 1]))
            first = e + 1
        return out

    def _composite(self, p: int, depth: int) -> list[np.ndarray]:
        d, out = self._d, []
        while True:
            flags, gid = struct.unpack_from(">HH", d, p)
            p += 4
            if flags & 1:
                dx, dy = struct.unpack_from(">hh", d, p)
                p += 4
            else:
                dx, dy = struct.unpack_from(">bb", d, p)
                p += 2
            m = np.eye(2)
            if flags & 0x08:
                m *= struct.unpack_from(">h", d, p)[0] / 16384
                p += 2
            elif flags & 0x40:
                sx, sy = struct.unpack_from(">hh", d, p)
                m = np.diag([sx / 16384, sy / 16384])
                p += 4
            elif flags & 0x80:
                m = np.array(struct.unpack_from(">4h", d, p)).reshape(2, 2).T / 16384
                p += 8
            offset = np.array([dx, dy], float) if flags & 2 else np.zeros(2)
            for c in self._glyph_contours(gid, depth + 1):
                out.append(c @ m.T + offset)
            if not flags & 0x20:
                return out

    def outline(self, ch: str) -> list[np.ndarray]:
        """Closed contours of a character in font units, y pointing up."""
        gid = self._cmap.get(ord(ch))
        if gid is None or gid >= self._num_glyphs:
            raise KeyError(ch)
        return self._glyph_contours(gid)

    # ---- rasterization -------------------------------------------------
    def render(self, ch: str, cap_px: int) -> tuple[np.ndarray, int]:
        """Tight ink mask (ink = 255) with capital height `cap_px`, and rows below the baseline."""
        contours = self.outline(ch)
        if not contours:
            raise KeyError(ch)
        scale = cap_px * _SS / self._cap_height
        pts = np.vstack(contours)
        x_min, y_max = pts[:, 0].min(), pts[:, 1].max()
        polys = []
        for c in contours:
            q = np.empty_like(c)
            q[:, 0] = (c[:, 0] - x_min) * scale + _SS
            q[:, 1] = (y_max - c[:, 1]) * scale + _SS
            polys.append(np.round(q).astype(np.int32))
        w = int(max(q[:, 0].max() for q in polys)) + 2 * _SS
        h = int(max(q[:, 1].max() for q in polys)) + 2 * _SS
        w, h = -(-w // _SS) * _SS, -(-h // _SS) * _SS
        big = np.zeros((h, w), np.uint8)
        cv2.fillPoly(big, polys, 255)
        img = cv2.resize(big, (w // _SS, h // _SS), interpolation=cv2.INTER_AREA)
        ys, xs = np.nonzero(img > 40)
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        baseline_row = (y_max * scale + _SS) / _SS            # in the uncropped small image
        descent = int(round(ys.max() + 0.5 - baseline_row))   # fillPoly also paints the boundary row
        return img, max(descent, 0)


def _flatten(points: np.ndarray, on: list[bool]) -> np.ndarray:
    """TrueType contour (on/off-curve points) -> polygon vertices."""
    n = len(points)
    pts = []
    for i in range(n):
        pts.append((points[i], on[i]))
        j = (i + 1) % n
        if not on[i] and not on[j]:                           # implied on-curve midpoint
            pts.append(((points[i] + points[j]) / 2, True))
    start = next(i for i, (_, o) in enumerate(pts) if o)
    pts = pts[start:] + pts[:start]
    out = [pts[0][0]]
    m, i = len(pts), 1
    ts = np.linspace(0, 1, _CURVE_STEPS + 1)[1:, None]
    while i <= m:
        p, o = pts[i % m]
        if o:
            out.append(p)
            i += 1
        else:
            a, b = out[-1], pts[(i + 1) % m][0]
            out.extend((1 - ts) ** 2 * a + 2 * ts * (1 - ts) * p + ts ** 2 * b)
            i += 2
    return np.array(out[:-1])
