import cv2
import numpy as np

# Диапазон синего цвета в HSV (H: 0..179 в OpenCV)
LOWER_BLUE = np.array([100, 120, 50])
UPPER_BLUE = np.array([130, 255, 255])

MIN_AREA = 300          # минимальная площадь контура (пиксели), отсекает шум
MIN_CIRCULARITY = 0.75  # 1.0 = идеальный круг


def find_blue_circles(frame):
    blurred = cv2.GaussianBlur(frame, (7, 7), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # маска синего цвета + чистка шума
    mask = cv2.inRange(hsv, LOWER_BLUE, UPPER_BLUE)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    circles = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA:
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue

        # круглость: 4*pi*S / P^2
        circularity = 4 * np.pi * area / (perimeter ** 2)
        if circularity < MIN_CIRCULARITY:
            continue

        (x, y), radius = cv2.minEnclosingCircle(cnt)
        circles.append((int(x), int(y), int(radius)))

    return circles, mask


def main():
    cap = cv2.VideoCapture(0)  # 0 — первая камера; попробуй 1, если не открывается
    if not cap.isOpened():
        print("Не удалось открыть камеру")
        return

    while True:
        ok, frame = cap.read()
        frame = cv2.flip(frame, 1)
        if not ok:
            break

        circles, mask = find_blue_circles(frame)

        for x, y, r in circles:
            cv2.circle(frame, (x, y), r, (0, 255, 0), 2)   # контур круга
            cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)  # центр
            cv2.putText(frame, f"({x},{y}) r={r}", (x - r, y - r - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        cv2.imshow("Blue circles", frame)
        cv2.imshow("Mask", mask)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()