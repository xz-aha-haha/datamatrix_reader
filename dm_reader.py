import cv2
import numpy as np
from pylibdmtx import pylibdmtx


class DMReader:

    _DEFAULTS = {
        "decode_timeout_ms": 800,
        "max_roi_candidates": 4,
        "roi_upscale_px": 420,
        "heavy_blur_kernel": 7,
        "morph_close_kernel": 3,
        "grid_sizes": (20, 22, 18, 24, 16, 14, 12),
        "grid_module_px": 12,
        "enable_grid_strategy": True,
    }

    def __init__(self, config=None):
        cfg = config or {}
        for key, default in self._DEFAULTS.items():
            setattr(self, key, cfg.get(key, default))

    def evaluate(self, frame):
        if frame is None:
            return ""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

        for strategy in (self._strategy_direct,
                         self._strategy_flatten,
                         self._strategy_roi,
                         self._strategy_grid):
            if strategy is self._strategy_grid and not self.enable_grid_strategy:
                continue
            result = strategy(gray)
            if result:
                return result
        return ""


    def _decode(self, img):
        for variant in (img, cv2.bitwise_not(img)):
            res = pylibdmtx.decode(variant, timeout=self.decode_timeout_ms, max_count=1)
            if res:
                return res[0].data.decode("utf-8", errors="replace")
        return None

    @staticmethod
    def _flatten(gray, sigma=None):
        g = gray.astype(np.float32)
        if sigma is None:
            sigma = max(g.shape) / 12.0
        bg = cv2.GaussianBlur(g, (0, 0), sigma)
        f = g / (bg + 1e-3)
        lo, hi = np.percentile(f, 2), np.percentile(f, 98)
        return (np.clip((f - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)


    def _strategy_direct(self, gray):
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        median = cv2.medianBlur(gray, 5)
        for base in (blurred, median):
            for block in (31, 51, 71):
                for c in (2, 3, 5):
                    adapt = cv2.adaptiveThreshold(
                        base, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                        cv2.THRESH_BINARY, block, c)
                    r = self._decode(adapt)
                    if r:
                        return r
        return None

    def _strategy_flatten(self, gray):
        flat = self._flatten(gray)
        r = self._decode(flat)
        if r:
            return r
        sm = cv2.GaussianBlur(flat, (3, 3), 0)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.morph_close_kernel, self.morph_close_kernel))
        for block in (31, 51, 71):
            for c in (-6, -3, 3, 6):
                adapt = cv2.adaptiveThreshold(
                    sm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY, block, c)
                r = self._decode(cv2.morphologyEx(adapt, cv2.MORPH_CLOSE, kernel))
                if r:
                    return r
        return None

    def _square_candidates(self, gray):
        h, w = gray.shape
        flat = self._flatten(gray)
        blurred = cv2.GaussianBlur(flat, (5, 5), 0)
        boxes = []

        def add(bx):
            x, y, bw, bh = bx
            for (px, py, pw, ph) in boxes:
                if abs(px - x) < pw * 0.4 and abs(py - y) < ph * 0.4:
                    return
            boxes.append(bx)

        for th in range(90, 200, 15):
            for mode in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
                _, thr = cv2.threshold(blurred, th, 255, mode)
                k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
                thr = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, k)
                cnts, _ = cv2.findContours(thr, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in cnts:
                    area = cv2.contourArea(cnt)
                    if area < 1500 or area > 0.6 * h * w:
                        continue
                    approx = cv2.approxPolyDP(cnt, 0.04 * cv2.arcLength(cnt, True), True)
                    if len(approx) == 4:
                        x, y, bw, bh = cv2.boundingRect(approx)
                        if 0.6 < bw / bh < 1.6:
                            add((x, y, bw, bh))

        adapt = cv2.adaptiveThreshold(
            cv2.GaussianBlur(flat, (3, 3), 0), 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 6)
        for ks in (9, 15):
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (ks, ks))
            m = cv2.morphologyEx(adapt, cv2.MORPH_CLOSE, k)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in cnts:
                area = cv2.contourArea(cnt)
                if area < 1500 or area > 0.6 * h * w:
                    continue
                (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
                if min(rw, rh) >= 1 and max(rw, rh) / min(rw, rh) < 1.4 \
                        and area / (rw * rh) > 0.6:
                    add(cv2.boundingRect(cnt))

        boxes.sort(key=lambda b: -b[2] * b[3])
        return boxes[:self.max_roi_candidates]

    def _strategy_roi(self, gray):
        h, w = gray.shape
        s = self.roi_upscale_px
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.morph_close_kernel, self.morph_close_kernel))
        for (x, y, bw, bh) in self._square_candidates(gray):
            pw, ph = int(bw * 0.25), int(bh * 0.25)
            crop = gray[max(0, y - ph):min(h, y + bh + ph),
                        max(0, x - pw):min(w, x + bw + pw)]
            resized = cv2.resize(crop, (s, s), interpolation=cv2.INTER_CUBIC)
            flat = self._flatten(resized, sigma=s / 10.0)
            r = self._decode(flat)
            if r:
                return r
            heavy = cv2.GaussianBlur(
                flat, (self.heavy_blur_kernel, self.heavy_blur_kernel), 0)
            for block in (51, 71, 91):
                for c in (-6, -3, 2, 5, 8):
                    adapt = cv2.adaptiveThreshold(
                        heavy, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                        cv2.THRESH_BINARY, block, c)
                    r = self._decode(cv2.morphologyEx(adapt, cv2.MORPH_CLOSE, kernel))
                    if r:
                        return r
        return None


    @staticmethod
    def _otsu_separation(vals):
        v = vals[np.isfinite(vals)]
        if v.size < 10:
            return 0.0
        thr, _ = cv2.threshold(np.clip(v, 0, 255).astype(np.uint8), 0, 255,
                               cv2.THRESH_OTSU)
        a, b = v[v <= thr], v[v > thr]
        if a.size == 0 or b.size == 0:
            return 0.0
        wa = a.size / v.size
        return wa * (1 - wa) * (a.mean() - b.mean()) ** 2

    @staticmethod
    def _sample_cells(smoothed, x0, y0, px, py, n):
        cs = np.arange(n, dtype=np.float32) + 0.5
        gx = (x0 + cs * px)[None, :].repeat(n, 0).astype(np.float32)
        gy = (y0 + cs * py)[:, None].repeat(n, 1).astype(np.float32)
        return cv2.remap(smoothed, gx, gy, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    def _grid_fit_and_decode(self, flat, x, y, bw, bh):
        for n in self.grid_sizes:
            p0x, p0y = bw / float(n), bh / float(n)
            if p0x < 2.5 or p0y < 2.5:
                continue
            half = max(1, int(min(p0x, p0y) * 0.55 / 2))
            sm = cv2.blur(flat.astype(np.float32), (2 * half + 1, 2 * half + 1))

            best_score, best_geom = 0.0, None
            for dp in np.linspace(-0.05, 0.05, 5):
                px, py = p0x * (1 + dp), p0y * (1 + dp)
                for ox in np.linspace(-p0x / 2, p0x / 2, 5):
                    for oy in np.linspace(-p0y / 2, p0y / 2, 5):
                        s = self._otsu_separation(
                            self._sample_cells(sm, x + ox, y + oy, px, py, n))
                        if s > best_score:
                            best_score, best_geom = s, (x + ox, y + oy, px, py)
            if best_geom is None:
                continue

            x0, y0, px, py = best_geom
            for step in (1.0, 0.5, 0.25):
                improved = True
                while improved:
                    improved = False
                    for d in ((step, 0, 0, 0), (-step, 0, 0, 0),
                              (0, step, 0, 0), (0, -step, 0, 0),
                              (0, 0, 2 * step / n, 0), (0, 0, -2 * step / n, 0),
                              (0, 0, 0, 2 * step / n), (0, 0, 0, -2 * step / n)):
                        cand = (x0 + d[0], y0 + d[1], px + d[2], py + d[3])
                        s = self._otsu_separation(self._sample_cells(sm, *cand, n))
                        if s > best_score:
                            best_score = s
                            x0, y0, px, py = cand
                            improved = True

            means = self._sample_cells(sm, x0, y0, px, py, n)
            thr, _ = cv2.threshold(np.clip(means, 0, 255).astype(np.uint8),
                                   0, 255, cv2.THRESH_OTSU)
            r = self._decode_synthetic((means > thr).astype(np.uint8))
            if r:
                return r
        return None

    def _decode_synthetic(self, bits):
        mp = self.grid_module_px
        n = bits.shape[0]
        big = cv2.resize((bits * 255).astype(np.uint8), (n * mp, n * mp),
                         interpolation=cv2.INTER_NEAREST)
        qz = 4 * mp
        canvas = np.full((n * mp + 2 * qz,) * 2, 255, np.uint8)
        canvas[qz:qz + n * mp, qz:qz + n * mp] = 255 - big
        return self._decode(canvas)

    def _strategy_grid(self, gray):
        h, w = gray.shape
        for (x, y, bw, bh) in self._square_candidates(gray):
            pw, ph = int(bw * 0.3), int(bh * 0.3)
            crop = gray[max(0, y - ph):min(h, y + bh + ph),
                        max(0, x - pw):min(w, x + bw + pw)]
            flat = self._flatten(crop, sigma=max(crop.shape) / 10.0)

            for inv in (True, False):
                mode = cv2.THRESH_BINARY_INV if inv else cv2.THRESH_BINARY
                th = cv2.adaptiveThreshold(
                    cv2.GaussianBlur(flat, (3, 3), 0), 255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C, mode, 41, 6 if inv else -6)
                num, lab, stats, _ = cv2.connectedComponentsWithStats(th)
                if num < 2:
                    continue
                big = 1 + int(np.argmax(stats[1:, 4]))
                cnts, _ = cv2.findContours((lab == big).astype(np.uint8) * 255,
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cnts:
                    continue
                (cx, cy), (rw, rh), ang = cv2.minAreaRect(cnts[0])
                if rw < rh:
                    ang += 90.0
                M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
                rot = cv2.warpAffine(flat, M, (flat.shape[1], flat.shape[0]),
                                     flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                rth = cv2.warpAffine(th, M, (th.shape[1], th.shape[0]),
                                     flags=cv2.INTER_NEAREST)
                ys, xs = np.nonzero(rth)
                if xs.size < 100:
                    continue
                bx1, bx2 = np.percentile(xs, [1, 99]).astype(int)
                by1, by2 = np.percentile(ys, [1, 99]).astype(int)
                if bx2 - bx1 < 20 or by2 - by1 < 20:
                    continue
                r = self._grid_fit_and_decode(rot, bx1, by1, bx2 - bx1, by2 - by1)
                if r:
                    return r
        return None