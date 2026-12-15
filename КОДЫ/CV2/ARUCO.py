import cv2
import numpy as np

dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
params = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(dictionary, params)

cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, rejected = detector.detectMarkers(gray)

    if ids is not None:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        for c, marker_id in zip(corners, ids.flatten()):
            print(c)
            pts = c.reshape(4, 2)
            center = pts.mean(axis=0)

            top_mid = (pts[0] + pts[1]) / 2
            dx, dy = top_mid - center
            angle = np.degrees(np.arctan2(dx, -dy))

            # --- подпись зелёным над маркером ---
            label = f"ID {marker_id} | {angle:.0f} deg"
            x = int(pts[:, 0].min())        # левый край маркера
            y = int(pts[:, 1].min()) - 10   # чуть выше верхнего края
            cv2.putText(frame, label, (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 255, 0), 2, cv2.LINE_AA)
            
    cv2.imshow("grey", gray)
    cv2.imshow("aruco", frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()