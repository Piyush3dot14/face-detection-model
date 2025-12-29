import cv2
import tensorflow as tf
from inference.nms import non_max_suppression
from utils.config import MODEL_PATH, CONFIDENCE_THRESHOLD

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (224,224)) / 255.0
    pred = model.predict(img.reshape(1,224,224,3))[0]

    h, w, _ = frame.shape
    x1, y1, x2, y2 = (pred * [w,h,w,h]).astype(int)

    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
    cv2.imshow("Face Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
