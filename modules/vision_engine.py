import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
import time
import os

class HandTracker:
    def __init__(self, model_path="assets/hand_landmarker.task", min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.model_path = model_path
        
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence)
        
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.results = None
        self.start_time = time.time()

    def detect_hands(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=imgRGB)
        
        # Calculate timestamp in milliseconds
        frame_timestamp_ms = int((time.time() - self.start_time) * 1000)
        
        self.results = self.landmarker.detect_for_video(mp_image, frame_timestamp_ms)
        
        if draw and self.results.hand_landmarks:
            for hand_landmarks in self.results.hand_landmarks:
                # Draw connections
                h, w, c = img.shape
                
                # Hand connections (indices)
                # Hardcoded connections since mp.solutions is not available
                connections = [
                    (0, 1), (1, 2), (2, 3), (3, 4), # Thumb
                    (0, 5), (5, 6), (6, 7), (7, 8), # Index
                    (5, 9), (9, 10), (10, 11), (11, 12), # Middle
                    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
                    (13, 17), (17, 18), (18, 19), (19, 20), # Pinky
                    (0, 5), (5, 9), (9, 13), (13, 17), (0, 17) # Palm
                ]

                # Draw lines
                for p1, p2 in connections:
                    x1, y1 = int(hand_landmarks[p1].x * w), int(hand_landmarks[p1].y * h)
                    x2, y2 = int(hand_landmarks[p2].x * w), int(hand_landmarks[p2].y * h)
                    cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 2)
                
                # Draw points
                for lm in hand_landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(img, (cx, cy), 5, (0, 255, 0), cv2.FILLED)
                    
        return img

    def find_position(self, img, handNo=0, draw=True):
        lmList = []
        if self.results and self.results.hand_landmarks and len(self.results.hand_landmarks) > handNo:
            myHand = self.results.hand_landmarks[handNo]
            for id, lm in enumerate(myHand):
                lmList.append([id, lm.x, lm.y, lm.z])
        return lmList

    def get_handedness(self, handNo=0):
        if self.results and self.results.handedness and len(self.results.handedness) > handNo:
            # MediaPipe tasks returns a list of categories for each hand
            # Each item in handedness is a list of categories, usually just one
            return self.results.handedness[handNo][0].category_name
        return None

    def detect_pinch(self, lmList):
        """
        Calculates distance between Thumb Tip (4) and other fingertips (8, 12, 16, 20).
        Returns the name of the finger if distance < 0.05.
        """
        if len(lmList) == 0:
            return None

        # Thumb tip
        x1, y1 = lmList[4][1], lmList[4][2]
        
        # Fingertip IDs and Names
        fingertips = {
            8: "Index",
            12: "Middle",
            16: "Ring",
            20: "Pinky"
        }

        min_dist = float('inf')
        pinched = None
        
        for tip_id, finger_name in fingertips.items():
            x2, y2 = lmList[tip_id][1], lmList[tip_id][2]
            
            # Calculate Euclidean distance (normalized)
            length = math.hypot(x2 - x1, y2 - y1)
            
            if length < 0.05:
                # Store the closest pinch if multiple (or just first)
                # User asked "when distance < 0.05", usually only one is pinched at a time.
                return finger_name
                
        return None
