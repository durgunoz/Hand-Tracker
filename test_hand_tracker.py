
import cv2
import time
from modules.vision_engine import HandTracker


import pygame

def main():
    pTime = 0
    cTime = 0
    cap = cv2.VideoCapture(0)
    tracker = HandTracker()

    # Initialize Pygame Mixer
    pygame.mixer.init()
    
    # Load Sounds
    try:
        sound_kick = pygame.mixer.Sound("assets/kick1.wav")
        sound_drum = pygame.mixer.Sound("assets/drum1.wav")
        sound_loop = pygame.mixer.Sound("assets/loop1.wav")
        print("Sounds loaded successfully.")
    except Exception as e:
        print(f"Error loading sounds: {e}")
        return

    print("Starting Hand Tracking with Sound... Press 'q' to quit.")

    # State variables for sounds
    kick_playing = False
    drum_playing = False
    loop_playing = False

    while True:
        success, img = cap.read()
        if not success:
            print("Failed to read camera")
            break

        # 1. Mirror the image
        img = cv2.flip(img, 1)

        img = tracker.detect_hands(img)
        
        # Check how many hands were found
        hand_count = 0
        if tracker.results and tracker.results.hand_landmarks:
            hand_count = len(tracker.results.hand_landmarks)

        # Reset active pinch states for this frame to track what's currently held
        current_kick = False
        current_drum = False
        current_loop = False

        for i in range(hand_count):
            lmList = tracker.find_position(img, handNo=i)
            handedness = tracker.get_handedness(handNo=i)
            
            pinch = tracker.detect_pinch(lmList) if lmList else None
            
            if pinch:
                cv2.putText(img, f'{handedness}: {pinch}', (10, 70 + i*40), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)

            # Logic:
            # Right Hand -> Drums (Kick/Drum)
            # Left Hand -> Loop
            
            if handedness == "Right":
                if pinch == "Index":
                    current_kick = True
                elif pinch == "Middle":
                    current_drum = True
            
            elif handedness == "Left":
                # For left hand, maybe any pinch triggers loop? Or specifically Index?
                # "make loop from one hand" -> Let's use Index pinch for loop
                if pinch == "Index":
                    current_loop = True

        # Process Sound States (Debounce & Hold)
        
        # --- KICK ---
        if current_kick:
            if not kick_playing:
                sound_kick.play(loops=-1)
                kick_playing = True
                print("Kick: START")
        else:
            if kick_playing:
                sound_kick.stop()
                kick_playing = False
                print("Kick: STOP")

        # --- DRUM ---
        if current_drum:
            if not drum_playing:
                sound_drum.play(loops=-1)
                drum_playing = True
                print("Drum: START")
        else:
            if drum_playing:
                sound_drum.stop()
                drum_playing = False
                print("Drum: STOP")
                
        # --- LOOP ---
        if current_loop:
            if not loop_playing:
                sound_loop.play(loops=-1)
                loop_playing = True
                print("Loop: START")
        else:
            if loop_playing:
                sound_loop.stop()
                loop_playing = False
                print("Loop: STOP")



        cTime = time.time()
        fps = 1 / (cTime - pTime) if (cTime - pTime) != 0 else 0
        pTime = cTime

        cv2.putText(img, str(int(fps)), (10, 70+50), cv2.FONT_HERSHEY_PLAIN, 3,
                    (255, 0, 255), 3)

        cv2.imshow("Image", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
