import os
import cv2
import numpy as np
import mediapipe as mp


class ThreeEmotionDetectorMediaPipe:
    def __init__(self):
        self.window_width = 1000
        self.window_height = 500
        self.camera_width = 500
        self.camera_height = 500
        self.image_width = 500
        self.image_height = 500

        self.emotion_images = {
            'Neutral': 'images/neutral.png',
            'Tongue': 'images/tongue.png',
            'Hand': 'images/hand.png'
        }

        self.loaded_images = {}
        for emotion, path in self.emotion_images.items():
            if os.path.exists(path):
                self.loaded_images[emotion] = cv2.imread(path)
            else:
                img = np.zeros((self.image_height, self.image_width, 3), dtype=np.uint8)
                img[:] = (100, 100, 100)
                cv2.putText(img, emotion, (100, 250), cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 6)
                self.loaded_images[emotion] = img

        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_hands = mp.solutions.hands
        self.face_mesh = self.mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.hands = self.mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)

        self.emotion_history = []
        self.history_size = 3

    def smooth_emotion(self, new_emotion):
        self.emotion_history.append(new_emotion)
        if len(self.emotion_history) > self.history_size:
            self.emotion_history.pop(0)
        counts = {}
        for e in self.emotion_history:
            counts[e] = counts.get(e, 0) + 1
        return max(counts, key=counts.get)

    def is_mouth_open(self, frame, face_landmarks):
        h, w, _ = frame.shape
        lm = face_landmarks.landmark
        upper_idx = 13
        lower_idx = 14
        left_idx = 61
        right_idx = 291
        upper = np.array([lm[upper_idx].x * w, lm[upper_idx].y * h])
        lower = np.array([lm[lower_idx].x * w, lm[lower_idx].y * h])
        left = np.array([lm[left_idx].x * w, lm[left_idx].y * h])
        right = np.array([lm[right_idx].x * w, lm[right_idx].y * h])
        vertical = np.linalg.norm(upper - lower)
        horizontal = np.linalg.norm(left - right)
        ratio = vertical / (horizontal + 1e-6)
        return ratio > 0.22

    def is_hand_near_chin(self, frame, face_landmarks, hands_result):
        if hands_result is None or hands_result.multi_hand_landmarks is None:
            return False
        h, w, _ = frame.shape
        lm = face_landmarks.landmark
        chin_idx = 152
        chin = np.array([lm[chin_idx].x * w, lm[chin_idx].y * h])
        for hand_landmarks in hands_result.multi_hand_landmarks:
            tip_idxs = [4, 8, 12, 16, 20]
            for idx in tip_idxs:
                p = hand_landmarks.landmark[idx]
                finger = np.array([p.x * w, p.y * h])
                if np.linalg.norm(finger - chin) < 80:
                    return True
        return False

    def detect_three_emotions(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_result = self.face_mesh.process(rgb)
        hands_result = self.hands.process(rgb)
        if not face_result.multi_face_landmarks:
            return 'Neutral'
        face_lm = face_result.multi_face_landmarks[0]
        if self.is_hand_near_chin(frame, face_lm, hands_result):
            return 'Hand'
        if self.is_mouth_open(frame, face_lm):
            return 'Tongue'
        return 'Neutral'

    def create_combined_frame(self, camera_frame, emotion):
        combined = np.zeros((self.window_height, self.window_width, 3), dtype=np.uint8)
        camera_resized = cv2.resize(camera_frame, (self.camera_width, self.camera_height))
        combined[0:self.camera_height, self.window_width-self.camera_width:self.window_width] = camera_resized
        if emotion in self.loaded_images:
            emotion_img = self.loaded_images[emotion]
            emotion_resized = cv2.resize(emotion_img, (self.image_width, self.image_height))
            combined[0:self.image_height, 0:self.image_width] = emotion_resized
        return combined

    def run(self):
        cap = None
        try:
            cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                ret, test_frame = cap.read()
                if not (ret and test_frame is not None):
                    cap.release()
                    cap = None
        except:
            pass
        if cap is None:
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                ret, test_frame = cap.read()
                if not (ret and test_frame is not None):
                    cap.release()
                    cap = None
        if cap is None:
            print("no cam")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        print("opened, q for exit")

        current_emotion = 'Neutral'
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            emotion = self.detect_three_emotions(frame)
            current_emotion = self.smooth_emotion(emotion)

            combined_frame = self.create_combined_frame(frame, current_emotion)
            cv2.imshow('3 emo (MediaPipe)', combined_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
        print("finished")


def main():
    detector = ThreeEmotionDetectorMediaPipe()
    detector.run()


if __name__ == "__main__":
    main()


