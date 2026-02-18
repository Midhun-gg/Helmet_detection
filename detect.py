import cv2
from ultralytics import YOLO
import time
from utils import draw_bounding_box, violation_logic

def main():
    # Load the trained model
    # Update to use the best model from training
    model_path = 'runs/detect/models/helmet_detection/weights/best.pt'
    if not os.path.exists(model_path):
        print(f"Warning: Model not found at {model_path}. Using 'yolov8n.pt'.")
        model = YOLO('yolov8n.pt')
    else:
        model = YOLO(model_path)

    # Initialize webcam
    # Try index 0 first, then 1 (common loop for external cams)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera 0 failed. Trying Camera 1...")
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("Error: Could not open webcam (Index 0 or 1).")
            return

    # Set resolution (optional, adjust as needed)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_frame_time = 0
    new_frame_time = 0

    print("Starting real-time inference... Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture image.")
            break

        # Run inference
        results = model(frame, stream=True)

        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Bounding box
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # Confidence
                conf = box.conf[0].cpu().item()
                
                # Class ID
                cls = int(box.cls[0].cpu().item())
                
                # Label
                label = model.names[cls]

                # We are only interested in Helmet (0) and No-Helmet (1)
                # But since we're using a generic model for now, let's just test detection.
                # In a real scenario with trained model, this check is implicit.
                # For now, let's pretend 'person' is No-Helmet and 'motorcycle' is Helmet for testing if using generic model.
                # UNCOMMENT BELOW LINES IF USING GENERIC MODEL FOR TESTING WITHOUT CUSTOM WEIGHTS
                # if label == 'person': cls = 1
                # elif label == 'motorcycle': cls = 0
                # else: continue
                
                draw_bounding_box(frame, [x1, y1, x2, y2], cls, conf, label)

        # Calculate FPS
        new_frame_time = time.time()
        fps = 1 / (new_frame_time - prev_frame_time) if prev_frame_time != 0 else 0
        prev_frame_time = new_frame_time
        
        # Display FPS
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Show frame
        cv2.imshow('Helmet Violation Detection', frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
