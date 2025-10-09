import cv2
import numpy as np
import os

class ThreeEmotionDetector:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        self.emotion_images = {
            'Neutral': 'images/neutral.png',
            'Tongue': 'images/tongue.png',
            'Hand': 'images/hand.png'
        }

        self.load_emotion_images()

        self.window_width = 1000
        self.window_height = 500
        self.camera_width = 500
        self.camera_height = 500
        self.image_width = 500
        self.image_height = 500

        self.emotion_history = []
        self.history_size = 3
    
    def load_emotion_images(self):
        self.loaded_images = {}
        for emotion, path in self.emotion_images.items():
            if os.path.exists(path):
                self.loaded_images[emotion] = cv2.imread(path)
            else:
                self.loaded_images[emotion] = self.create_placeholder_image(emotion)
    
    def create_placeholder_image(self, emotion):
        img = np.zeros((self.image_height, self.image_width, 3), dtype=np.uint8)

        colors = {
            'Neutral': (128, 128, 128),
            'Tongue': (0, 255, 255),
            'Hand': (255, 0, 255)
        }

        color = colors.get(emotion, (128, 128, 128))
        img[:] = color

        cv2.putText(img, emotion, (100, 250), cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 6)

        if emotion == 'Neutral':
            cv2.circle(img, (250, 200), 60, (255, 255, 255), 3)
            cv2.circle(img, (220, 180), 8, (255, 255, 255), -1)
            cv2.circle(img, (280, 180), 8, (255, 255, 255), -1)
            cv2.line(img, (220, 220), (280, 220), (255, 255, 255), 3)
        elif emotion == 'Tongue':
            cv2.circle(img, (250, 200), 60, (255, 255, 255), 3)
            cv2.circle(img, (220, 180), 8, (255, 255, 255), -1)
            cv2.circle(img, (280, 180), 8, (255, 255, 255), -1)
            cv2.ellipse(img, (250, 220), (20, 15), 0, 0, 180, (255, 255, 255), 3)
            cv2.ellipse(img, (250, 235), (8, 15), 0, 0, 180, (255, 0, 0), -1)
        elif emotion == 'Hand':
            cv2.circle(img, (250, 200), 60, (255, 255, 255), 3)
            cv2.circle(img, (220, 180), 8, (255, 255, 255), -1)
            cv2.circle(img, (280, 180), 8, (255, 255, 255), -1)
            cv2.line(img, (220, 220), (280, 220), (255, 255, 255), 3)
            cv2.ellipse(img, (200, 280), (30, 40), 0, 0, 180, (255, 255, 255), 3)
        
        return img
    
    def detect_hand_near_face(self, frame, face_rect):
        fx, fy, fw, fh = face_rect

        hand_roi = frame[fy+fh:fy+fh+80, fx-30:fx+fw+30]
        if hand_roi.size == 0:
            return False

        gray_hand = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2GRAY)

        contrast = np.std(gray_hand)
        brightness = np.mean(gray_hand)

        edges = cv2.Canny(gray_hand, 50, 150)
        edge_density = np.sum(edges) / (edges.shape[0] * edges.shape[1])

        return (contrast > 40 and 
                80 < brightness < 180 and 
                edge_density > 0.15)
    
    def detect_open_mouth(self, face_roi):
        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)

        mouth_region = gray_face[int(gray_face.shape[0]*0.6):, :]

        mouth_contrast = np.std(mouth_region)

        mouth_brightness = np.mean(mouth_region)

        mouth_edges = cv2.Canny(mouth_region, 20, 80)
        edge_density = np.sum(mouth_edges) / (mouth_edges.shape[0] * mouth_edges.shape[1])

        sobelx = cv2.Sobel(mouth_region, cv2.CV_64F, 1, 0, ksize=3)
        horizontal_gradients = np.mean(np.abs(sobelx))

        sobely = cv2.Sobel(mouth_region, cv2.CV_64F, 0, 1, ksize=3)
        vertical_gradients = np.mean(np.abs(sobely))

        contours, _ = cv2.findContours(mouth_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mouth_shapes = 0
        for contour in contours:
            if cv2.contourArea(contour) > 50:
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * cv2.contourArea(contour) / (perimeter * perimeter)
                    if 0.3 < circularity < 0.8:
                        mouth_shapes += 1

        return (mouth_contrast > 15 and
                edge_density > 0.03 and
                horizontal_gradients > 8 and
                (horizontal_gradients > vertical_gradients * 1.1 or mouth_shapes > 0) and
                40 < mouth_brightness < 200)
    
    def detect_three_emotions(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        if len(faces) == 0:
            return 'Neutral'

        (x, y, w, h) = faces[0]
        face_roi = frame[y:y+h, x:x+w]

        if self.detect_hand_near_face(frame, (x, y, w, h)):
            return 'Hand'

        if self.detect_open_mouth(face_roi):
            return 'Tongue'

        return 'Neutral'
    
    def smooth_emotion(self, new_emotion):
        self.emotion_history.append(new_emotion)
        if len(self.emotion_history) > self.history_size:
            self.emotion_history.pop(0)

        emotion_counts = {}
        for emotion in self.emotion_history:
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1

        return max(emotion_counts, key=emotion_counts.get)
    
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
        print("start:")
        print("emo:")
        print("  - Neutral:")
        print("  - Tongue:")
        print("  - Hand")
        print("searchin camera mac...")

        cap = None

        try:
            cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    print("(AVFoundation)")
                else:
                    cap.release()
                    cap = None
        except:
            pass

        if cap is None:
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    print("(standard way)")
                else:
                    cap.release()
                    cap = None

        if cap is None:
            print("error: failed to open camera")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_height)
        cap.set(cv2.CAP_PROP_FPS, 30)

        print("camera opened")
        print("control: 'q' - exit")

        current_emotion = 'Neutral'

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)

            emotion = self.detect_three_emotions(frame)
            current_emotion = self.smooth_emotion(emotion)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            if len(faces) > 0:
                (x, y, w, h) = faces[0]
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, emotion, (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                face_roi = frame[y:y+h, x:x+w]
                mouth_open = self.detect_open_mouth(face_roi)
                hand_detected = self.detect_hand_near_face(frame, (x, y, w, h))

                gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                mouth_region = gray_face[int(gray_face.shape[0]*0.6):, :]
                mouth_contrast = np.std(mouth_region)
                mouth_brightness = np.mean(mouth_region)
                mouth_edges = cv2.Canny(mouth_region, 15, 60)
                edge_density = np.sum(mouth_edges) / (mouth_edges.shape[0] * mouth_edges.shape[1])
                sobelx = cv2.Sobel(mouth_region, cv2.CV_64F, 1, 0, ksize=3)
                horizontal_gradients = np.mean(np.abs(sobelx))

                contours, _ = cv2.findContours(mouth_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                mouth_shapes = 0
                for contour in contours:
                    if cv2.contourArea(contour) > 50:
                        perimeter = cv2.arcLength(contour, True)
                        if perimeter > 0:
                            circularity = 4 * np.pi * cv2.contourArea(contour) / (perimeter * perimeter)
                            if 0.3 < circularity < 0.8:
                                mouth_shapes += 1
                
                cv2.putText(frame, f"Mouth: {mouth_open}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(frame, f"Hand: {hand_detected}", (10, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(frame, f"Contrast: {mouth_contrast:.1f}", (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                cv2.putText(frame, f"Edges: {edge_density:.3f}", (10, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                cv2.putText(frame, f"H-Grad: {horizontal_gradients:.1f}", (10, 110), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                cv2.putText(frame, f"Shapes: {mouth_shapes}", (10, 130), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

            combined_frame = self.create_combined_frame(frame, current_emotion)

            cv2.imshow('3emo', combined_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        print("application finished")

def main():
    detector = ThreeEmotionDetector()
    detector.run()

if __name__ == "__main__":
    main()
