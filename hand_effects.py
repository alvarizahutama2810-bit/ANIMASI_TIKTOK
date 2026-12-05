import os
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

import math
import random
import time
import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_selfie = mp.solutions.selfie_segmentation

DISPLAY_WIDTH = 480
PROCESS_WIDTH = 640
MODEL_COMPLEXITY = 1
HOLD_TIME = 0.10
WIN = "HAND GESTURE DETECTION"

HEART_SPAWN_EVERY = 2
HEART_MAX_PARTICLES = 70

TIPS = [4, 8, 12, 16, 20]
PIPS = [2, 6, 10, 14, 18]

FINGER_NAMES = [
    "Jempol",
    "Telunjuk",
    "Tengah",
    "Manis",
    "Kelingking"
]


def open_camera():
    backends = [
        cv2.CAP_DSHOW,
        cv2.CAP_MSMF,
        cv2.CAP_ANY
    ]

    for index in range(6):
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)

            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                ok, frame = cap.read()

                if ok and frame is not None:
                    return cap

                cap.release()

    return None


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def hand_size(lm):
    return dist(lm[0], lm[9]) + 1e-6


def fingers_up(lm):
    up = [
        dist(lm[4], lm[17]) >
        dist(lm[3], lm[17])
    ]

    for tip, pip in zip(TIPS[1:], PIPS[1:]):
        up.append(
            dist(lm[tip], lm[0]) >
            dist(lm[pip], lm[0])
        )

    return up


def is_thumb_down(lm, up):
    size = hand_size(lm)

    folded = not any(up[1:])

    pointing = lm[4].y > lm[3].y > lm[2].y

    below = lm[4].y > lm[5].y + 0.35 * size

    vertical = (
        abs(lm[4].y - lm[2].y) >
        abs(lm[4].x - lm[2].x)
    )

    separated = dist(lm[4], lm[8]) > 0.5 * size

    return folded and pointing and below and vertical and separated


def is_finger_heart(lm, up):
    close = dist(lm[4], lm[8]) < 0.45 * hand_size(lm)

    folded = not (
        up[2] or up[3] or up[4]
    )

    return close and folded


def is_rock(lm, up):
    return (
        up[1]
        and up[4]
        and not up[2]
        and not up[3]
    )


def two_hand_heart(hands):
    if len(hands) < 2:
        return None

    a, b = hands[0], hands[1]

    ref = (hand_size(a) + hand_size(b)) / 2

    if (
        dist(a[4], b[4]) < 0.8 * ref
        and dist(a[8], b[8]) < 0.8 * ref
    ):
        cx = (
            a[4].x + b[4].x +
            a[8].x + b[8].x
        ) / 4

        cy = (
            a[4].y + b[4].y +
            a[8].y + b[8].y
        ) / 4

        return cx, cy

    return None


_t = np.linspace(0, 2 * math.pi, 48)

HEART_UNIT = np.stack([
    16 * np.sin(_t) ** 3,
    -(
        13 * np.cos(_t)
        - 5 * np.cos(2 * _t)
        - 2 * np.cos(3 * _t)
        - np.cos(4 * _t)
    )
], axis=1) / 16.0

PALETTE = [
    ((203, 182, 255), (140, 100, 230)),
    ((180, 140, 255), (120, 70, 220)),
    ((230, 190, 255), (170, 110, 230)),
    ((190, 205, 255), (120, 135, 235)),
    ((210, 170, 255), (150, 90, 225))
]

DARK = (60, 30, 50)


def draw_heart(img, cx, cy, size, fill, outline):
    if size < 2:
        return

    pts = (
        HEART_UNIT * size +
        np.array([cx, cy])
    ).astype(np.int32)

    cv2.fillPoly(img, [pts], fill, cv2.LINE_AA)

    cv2.polylines(
        img,
        [pts],
        True,
        outline,
        max(1, int(size / 9)),
        cv2.LINE_AA
    )

    cv2.ellipse(
        img,
        (int(cx - size * 0.5), int(cy - size * 0.35)),
        (
            max(1, int(size * 0.2)),
            max(1, int(size * 0.11))
        ),
        -35,
        0,
        360,
        (255, 255, 255),
        -1,
        cv2.LINE_AA
    )

    if size >= 15:
        eye = max(1, int(size * 0.09))
        ey = int(cy + size * 0.08)

        for sx in (-1, 1):
            cv2.circle(
                img,
                (
                    int(cx + sx * size * 0.55),
                    int(cy + size * 0.30)
                ),
                max(1, int(size * 0.11)),
                (150, 150, 255),
                -1,
                cv2.LINE_AA
            )

            ex = int(cx + sx * size * 0.32)

            cv2.circle(
                img,
                (ex, ey),
                eye,
                DARK,
                -1,
                cv2.LINE_AA
            )

        cv2.ellipse(
            img,
            (int(cx), int(cy + size * 0.28)),
            (
                max(1, int(size * 0.10)),
                max(1, int(size * 0.07))
            ),
            0,
            0,
            180,
            DARK,
            max(1, int(size / 18)),
            cv2.LINE_AA
        )


def draw_sparkle(img, cx, cy, size, color):
    k = 0.28

    pts = np.array([
        [cx, cy - size],
        [cx + size * k, cy - size * k],
        [cx + size, cy],
        [cx + size * k, cy + size * k],
        [cx, cy + size],
        [cx - size * k, cy + size * k],
        [cx - size, cy],
        [cx - size * k, cy - size * k]
    ]).astype(np.int32)

    cv2.fillPoly(img, [pts], color, cv2.LINE_AA)


class Hearts:

    def __init__(self):
        self.particles = []

    def spawn(self, cx, cy, count, scale):
        for _ in range(count):
            fill, outline = random.choice(PALETTE)

            self.particles.append({
                "kind": random.choice(["heart", "heart", "spark"]),
                "x": cx + random.uniform(-60, 60) * scale,
                "y": cy + random.uniform(-60, 60) * scale,
                "vx": random.uniform(-1.2, 1.2) * scale,
                "vy": random.uniform(-4, -2) * scale,
                "size": random.uniform(8, 20) * scale,
                "life": random.randint(30, 60),
                "phase": random.uniform(0, 6.28),
                "fill": fill,
                "outline": outline
            })

    def update_draw(self, frame, big_points, scale, now):
        alive = []

        for p in self.particles:
            p["x"] += p["vx"] + math.sin(p["phase"]) * 1.2 * scale
            p["y"] += p["vy"]
            p["phase"] += 0.2
            p["life"] -= 1

            if p["life"] > 0:
                size = p["size"] * min(1.0, p["life"] / 20)

                if p["kind"] == "heart":
                    draw_heart(
                        frame,
                        p["x"],
                        p["y"],
                        size,
                        p["fill"],
                        p["outline"]
                    )
                else:
                    draw_sparkle(
                        frame,
                        p["x"],
                        p["y"],
                        size,
                        (255, 255, 255)
                    )

                alive.append(p)

        self.particles = alive

        for bx, by in big_points:
            pulse = 1 + 0.12 * math.sin(now * 9)

            size = 28 * scale * pulse
            cy = by - 65 * scale

            draw_heart(
                frame,
                bx,
                cy,
                size,
                (203, 182, 255),
                (140, 100, 230)
            )

            for k in range(2):
                a = now * 3 + k * 3.14

                draw_sparkle(
                    frame,
                    bx + math.cos(a) * 55 * scale,
                    cy + math.sin(a) * 45 * scale,
                    7 * scale,
                    (255, 255, 255)
                )


class Rain:

    def __init__(self):
        self.drops = []
        self.intensity = 0.0
        self.next_bolt = 0.0
        self.bolt = None
        self.bolt_time = -10.0
        self.was_active = False

    def jagged(self, x, y, steps, step_h, spread):
        pts = [(int(x), int(y))]

        for _ in range(steps):
            x += random.randint(-spread, spread)
            y += random.randint(int(step_h * 0.6), int(step_h * 1.2))
            pts.append((int(x), int(y)))

        return pts

    def make_bolt(self, w, h):
        main = self.jagged(
            random.randint(int(w * 0.1), int(w * 0.9)),
            0,
            8,
            h / 8,
            max(2, int(w * 0.05))
        )

        paths = [main]

        for _ in range(2):
            i = random.randint(2, len(main) - 2)
            bx, by = main[i]

            paths.append(
                self.jagged(
                    bx,
                    by,
                    3,
                    h / 12,
                    max(2, int(w * 0.04))
                )
            )

        return paths

    def update_draw(self, frame, active, power, now):
        h, w = frame.shape[:2]
        scale = w / 640.0

        self.intensity += (
            (1.0 if active else 0.0) - self.intensity
        ) * 0.12

        if active:
            if not self.was_active:
                self.next_bolt = now + 0.5

            for _ in range(12 * power):
                self.drops.append([
                    random.randint(0, w),
                    -20,
                    random.uniform(18, 32) * scale,
                    random.uniform(15, 35) * scale
                ])

            if now >= self.next_bolt:
                self.bolt = self.make_bolt(w, h)
                self.bolt_time = now
                self.next_bolt = now + random.uniform(0.7, 2.0) / power

        self.was_active = active

        if self.intensity > 0.02:
            tint = np.full_like(frame, (60, 35, 15))

            frame = cv2.addWeighted(
                frame,
                1 - 0.45 * self.intensity,
                tint,
                0.45 * self.intensity,
                0
            )

        alive = []

        for d in self.drops:
            x, y, speed, length = d

            cv2.line(
                frame,
                (int(x), int(y)),
                (int(x - 3 * scale), int(y + length)),
                (255, 210, 160),
                max(1, int(2 * scale))
            )

            d[0] -= 2 * scale
            d[1] += speed

            if d[1] < h + 40:
                alive.append(d)

        self.drops = alive

        age = now - self.bolt_time

        if self.bolt is not None and age < 0.35:
            if age < 0.2:
                layer = np.zeros_like(frame)

                for pts in self.bolt:
                    arr = np.array(pts, np.int32).reshape(-1, 1, 2)

                    cv2.polylines(
                        layer,
                        [arr],
                        False,
                        (255, 220, 150),
                        max(1, int(4 * scale)),
                        cv2.LINE_AA
                    )

                frame = cv2.add(frame, layer)

            flash = 0.4 * max(0.0, 1 - age / 0.35)

            if flash > 0.01:
                frame = cv2.addWeighted(
                    frame,
                    1 - flash,
                    np.full_like(frame, 255),
                    flash,
                    0
                )

        return frame


class Disco:

    def __init__(self):
        self.intensity = 0.0

    def hue_color(self, hue):
        bgr = cv2.cvtColor(
            np.uint8([[[int(hue) % 180, 255, 255]]]),
            cv2.COLOR_HSV2BGR
        )[0][0]

        return tuple(int(c) for c in bgr)

    def glow(self, img, sigma):
        h, w = img.shape[:2]

        small = cv2.resize(
            img,
            (max(1, w // 4), max(1, h // 4))
        )

        small = cv2.GaussianBlur(small, (0, 0), sigma)

        return cv2.resize(small, (w, h))

    def update_draw(self, frame, active, power, mask, now):
        h, w = frame.shape[:2]
        scale = w / 640.0

        self.intensity += (
            (1.0 if active else 0.0) - self.intensity
        ) * 0.15

        intensity = self.intensity

        if intensity < 0.02:
            return frame

        bg = cv2.convertScaleAbs(frame, alpha=0.38)

        layer = np.zeros_like(frame)

        for i in range(7):
            color = self.hue_color(now * 80 + i * 25)

            x0 = (i + 0.5) * w / 7
            angle = math.sin(now * 2.2 + i * 1.3) * 0.7
            x1 = x0 + math.tan(angle) * h

            pts = np.array([
                [x0 - 8 * scale, 0],
                [x0 + 8 * scale, 0],
                [x1 + 110 * scale, h],
                [x1 - 110 * scale, h]
            ], dtype=np.int32)

            cv2.fillPoly(layer, [pts], color)

        layer = cv2.add(layer, self.glow(layer, 5))
        bg = cv2.add(bg, cv2.convertScaleAbs(layer, alpha=0.6))

        lasers = np.zeros_like(frame)

        colors = [
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 0),
            (255, 0, 255),
            (0, 255, 255)
        ]

        emitters = [
            (0.0, 0.0),
            (1.0, 0.0),
            (0.5, 0.0)
        ]

        if power >= 2:
            emitters += [(0.25, 0.0), (0.75, 0.0)]

        for i, (ex, ey) in enumerate(emitters):
            ox, oy = ex * w, ey * h
            color = colors[i % len(colors)]

            for k in range(5):
                angle = (
                    math.atan2(h * 0.6 - oy, w / 2 - ox)
                    + math.radians(55) * math.sin(now * 1.7 + k)
                )

                length = 2 * math.hypot(w, h)

                p1 = (
                    int(ox + math.cos(angle) * length),
                    int(oy + math.sin(angle) * length)
                )

                cv2.line(
                    lasers,
                    (int(ox), int(oy)),
                    p1,
                    color,
                    max(1, int(2 * scale)),
                    cv2.LINE_AA
                )

        lasers = cv2.add(lasers, self.glow(lasers, 4))
        bg = cv2.add(bg, lasers)

        if (now * 3) % 1.0 < 0.1:
            bg = cv2.addWeighted(
                bg,
                0.8,
                np.full_like(bg, 255),
                0.2,
                0
            )

        for _ in range(15):
            cv2.circle(
                bg,
                (
                    random.randint(0, w - 1),
                    random.randint(0, h - 1)
                ),
                random.randint(1, 3),
                (255, 255, 255),
                -1
            )

        wash = np.full_like(
            frame,
            self.hue_color(now * 60)
        )

        person = cv2.addWeighted(
            frame,
            0.82,
            wash,
            0.18,
            0
        )

        if mask is not None:
            m = cv2.resize(mask, (w, h))
            m = cv2.GaussianBlur(m, (0, 0), 3)

            np.copyto(
                bg,
                person,
                where=(m > 0.5)[..., None]
            )

        return cv2.addWeighted(
            frame,
            1 - intensity,
            bg,
            intensity,
            0
        )


def main():
    cap = open_camera()

    if cap is None:
        print("Kamera tidak ditemukan!")
        return

    rain = Rain()
    hearts = Hearts()
    disco = Disco()

    last_seen = {
        "rain": 0.0,
        "heart": 0.0,
        "disco": 0.0
    }

    power = {
        "rain": 1,
        "heart": 1,
        "disco": 1
    }

    spawn_tick = 0

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    cv2.resizeWindow(
        WIN,
        480,
        360
    )

    with mp_hands.Hands(
        max_num_hands=2,
        model_complexity=MODEL_COMPLEXITY,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands, mp_selfie.SelfieSegmentation(
        model_selection=1
    ) as selfie:

        while True:
            ok, raw = cap.read()

            if not ok:
                break

            raw = cv2.flip(raw, 1)

            fh, fw = raw.shape[:2]

            if fw > PROCESS_WIDTH:
                small = cv2.resize(
                    raw,
                    (
                        PROCESS_WIDTH,
                        int(fh * PROCESS_WIDTH / fw)
                    )
                )
            else:
                small = raw

            frame = cv2.resize(
                raw,
                (
                    DISPLAY_WIDTH,
                    int(fh * DISPLAY_WIDTH / fw)
                )
            )

            h, w = frame.shape[:2]
            scale = w / 640.0
            now = time.time()

            rgb = cv2.cvtColor(
                small,
                cv2.COLOR_BGR2RGB
            )

            result = hands.process(rgb)

            counts = {
                "rain": 0,
                "heart": 0,
                "disco": 0
            }

            heart_points = []
            big_points = []

            if result.multi_hand_landmarks:
                hand_list = [
                    hand.landmark
                    for hand in result.multi_hand_landmarks
                ]

                center = two_hand_heart(hand_list)

                for i, hand in enumerate(result.multi_hand_landmarks):
                    lm = hand.landmark

                    mp_draw.draw_landmarks(
                        frame,
                        hand,
                        mp_hands.HAND_CONNECTIONS
                    )

                    side = result.multi_handedness[i].classification[0].label

                    side_id = (
                        "Kiri"
                        if side == "Left"
                        else "Kanan"
                    )

                    up = fingers_up(lm)
                    gesture = ""

                    if center:
                        counts["heart"] += 1
                        gesture = "Love 2 tangan"

                    elif is_finger_heart(lm, up):
                        counts["heart"] += 1

                        px = (lm[4].x + lm[8].x) / 2 * w
                        py = (lm[4].y + lm[8].y) / 2 * h

                        heart_points.append((px, py, 2))
                        big_points.append((px, py))

                        gesture = "Love"

                    elif is_thumb_down(lm, up):
                        counts["rain"] += 1
                        gesture = "Jempol bawah"

                    elif is_rock(lm, up):
                        counts["disco"] += 1
                        gesture = "Metal"

                    x = int(lm[0].x * w)
                    y = int(lm[0].y * h)

                    text = f"{side_id}: {sum(up)} jari"

                    if gesture:
                        text += f" | {gesture}"

                    cv2.putText(
                        frame,
                        text,
                        (max(5, x - 60), min(h - 50, y + 40)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0, 255, 0),
                        1
                    )

                if center:
                    cx = center[0] * w
                    cy = center[1] * h

                    heart_points.append((cx, cy, 4))
                    big_points.append((cx, cy))

            for key, count in counts.items():
                if count > 0:
                    last_seen[key] = now
                    power[key] = min(2, count)

            mask = None

            if (
                now - last_seen["disco"] < HOLD_TIME
                or disco.intensity > 0.05
            ):
                try:
                    mask = selfie.process(rgb).segmentation_mask
                except Exception:
                    mask = None

            frame = rain.update_draw(
                frame,
                now - last_seen["rain"] < HOLD_TIME,
                power["rain"],
                now
            )

            frame = disco.update_draw(
                frame,
                now - last_seen["disco"] < HOLD_TIME,
                power["disco"],
                mask,
                now
            )

            spawn_tick += 1

            if (
                spawn_tick % HEART_SPAWN_EVERY == 0
                and len(hearts.particles) < HEART_MAX_PARTICLES
            ):
                for hx, hy, count in heart_points:
                    hearts.spawn(hx, hy, count, scale)

            hearts.update_draw(
                frame,
                big_points,
                scale,
                now
            )

            cv2.putText(
                frame,
                "THUMB DOWN = RAIN | HEART = LOVE | ROCK = DISCO",
                (5, h - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                (255, 255, 255),
                1
            )

            cv2.putText(
                frame,
                "Q = EXIT | F = FULLSCREEN",
                (5, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                (200, 200, 200),
                1
            )

            cv2.imshow(WIN, frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("f"):
                cv2.setWindowProperty(
                    WIN,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN
                )

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()