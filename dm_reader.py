import cv2
from pylibdmtx import pylibdmtx


class DMReader:

    _DEFAULTS = {
        "heavy_blur_kernel": 7,
        "morph_close_kernel": 3,
    }

    def __init__(self, config=None):
        cfg = config or {}
        for key, default in self._DEFAULTS.items():
            setattr(self, key, cfg.get(key, default))

    def evaluate(self, frame):

        if frame is None:
            return ""

        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        result = self._strategy_direct(gray)
        if result:
            return result

        result = self._strategy_light(gray)
        if result:
            return result

        return ""

    def _strategy_direct(self, gray):
        variants = []
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        median = cv2.medianBlur(gray, 5)

        for base in [blurred, median]:
            for block in [31, 51, 71]:
                for c in [2, 3, 5]:
                    adapt = cv2.adaptiveThreshold(
                        base, 255,
                        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                        cv2.THRESH_BINARY, block, c
                    )
                    variants.append(adapt)
                    variants.append(cv2.bitwise_not(adapt))

        for variant in variants:
            results = pylibdmtx.decode(variant, timeout=1000)
            if results:
                return results[0].data.decode('utf-8', errors='replace')
        return None

    def _strategy_light(self, gray):
        bbox = self._find_light_square(gray)
        if bbox is None:
            return None

        x, y, bw, bh = bbox
        h, w = gray.shape

        pad_w = int(bw * 0.3)
        pad_h = int(bh * 0.3)

        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(w, x + bw + pad_w)
        y2 = min(h, y + bh + pad_h)

        crop = gray[y1:y2, x1:x2]
        resized = cv2.resize(crop, (400, 400), interpolation=cv2.INTER_CUBIC)
        heavy_blur = cv2.GaussianBlur(resized, (self.heavy_blur_kernel, self.heavy_blur_kernel), 0)

        for block in [51, 61, 71, 81]:
            for c_val in [2, 3, 5, 8]:
                adapt = cv2.adaptiveThreshold(
                    heavy_blur, 255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY, block, c_val
                )

                kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE,
                    (self.morph_close_kernel, self.morph_close_kernel)
                )
                closed = cv2.morphologyEx(adapt, cv2.MORPH_CLOSE, kernel)

                for variant in [closed, cv2.bitwise_not(closed)]:
                    results = pylibdmtx.decode(variant, timeout=1000)
                    if results:
                        return results[0].data.decode('utf-8', errors='replace')

        return None

    def _find_light_square(self, gray):
        """Ищет светлую квадратную рамку. Возвращает bbox (x, y, w, h) или None."""
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        best_bbox = None
        max_area = 0

        for th_val in range(120, 190, 10):
            _, thresh = cv2.threshold(blurred, th_val, 255, cv2.THRESH_BINARY)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 3000:
                    continue

                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)

                if len(approx) != 4:
                    continue

                x, y, bw, bh = cv2.boundingRect(approx)
                aspect_ratio = float(bw) / bh

                if aspect_ratio < 0.6 or aspect_ratio > 1.6:
                    continue

                if area > max_area:
                    max_area = area
                    best_bbox = (x, y, bw, bh)

        return best_bbox