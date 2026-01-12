import cv2
import dlib
import imutils
from scipy.spatial import distance as dist
from imutils import face_utils
import sys
import winsound

# --- CẤU HÌNH THAM SỐ ---
EYE_AR_THRESH = 0.30
EYE_AR_CONSEC_FRAMES = 15
COUNTER = 0


# --- HÀM TÍNH TỶ LỆ MỞ MẮT (EAR) ---
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear


# --- KHỞI TẠO DETECTOR ---
print("[INFO] Đang tải model nhận diện khuôn mặt...")
detector = dlib.get_frontal_face_detector()

# Đảm bảo file .dat này nằm cùng thư mục với file code .py
try:
    predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
except RuntimeError:
    print("[ERROR] Không tìm thấy file 'shape_predictor_68_face_landmarks.dat'.")
    print("Vui lòng tải file này về và để cùng thư mục với code.")
    sys.exit()

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

# --- MỞ VIDEO FILE (Vì máy bàn không có camera) ---
# Thêm chữ r ở trước đường dẫn để tránh lỗi gạch chéo ngược trên Windows
video_path = r"C:\Users\LeNgocDuong\Downloads\Download.mp4"
print(f"[INFO] Đang mở file video: {video_path}")
vs = cv2.VideoCapture(video_path)

if not vs.isOpened():
    print("[ERROR] Không thể mở file video. Hãy kiểm tra lại đường dẫn!")
    sys.exit()

while True:
    ret, frame = vs.read()

    # Nếu hết video hoặc không đọc được frame thì thoát
    if not ret:
        print("[INFO] Đã kết thúc video hoặc không thể đọc frame.")
        break

    frame = imutils.resize(frame, width=650)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    rects = detector(gray, 0)

    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)

        ear = (leftEAR + rightEAR) / 2.0

        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)

        # --- LOGIC CẢNH BÁO ---
        if ear < EYE_AR_THRESH:
            COUNTER += 1
            # Thêm dòng này để debug trong màn hình đen (Terminal)
            print(f"[DEBUG] Dang nham mat! Frame count: {COUNTER}/{EYE_AR_CONSEC_FRAMES}")

            if COUNTER >= EYE_AR_CONSEC_FRAMES:
                cv2.putText(frame, "NGU GAT! TINH DAY DI!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                winsound.Beep(1000, 500)
                print(">>> CANH BAO: PHAT HIEN NGU GAT! <<<")
        else:
            if COUNTER > 0:
                print("[DEBUG] Mat da mo - Reset COUNTER")
            COUNTER = 0

        cv2.putText(frame, "EAR: {:.2f}".format(ear), (300, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.imshow("Driver Drowsiness Detection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cv2.destroyAllWindows()
vs.release()



