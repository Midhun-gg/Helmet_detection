import cv2

def violation_logic(class_id):
    """
    Determines if a detection is a violation.
    Args:
        class_id (int): The class ID of the detection.
    Returns:
        bool: True if violation (No-Helmet), False otherwise.
    """
    # Assuming class 0 is Helmet, class 1 is No-Helmet as per data.yaml
    if class_id == 1:
        return True
    return False

def draw_bounding_box(frame, box, class_id, conf, label):
    """
    Draws a bounding box and label on the frame.
    Args:
        frame (numpy.ndarray): The image frame.
        box (list): Bounding box coordinates [x1, y1, x2, y2].
        class_id (int): The class ID of the detection.
        conf (float): Confidence score.
        label (str): Label text.
    Returns:
        numpy.ndarray: The frame with the bounding box drawn.
    """
    x1, y1, x2, y2 = map(int, box)
    
    if violation_logic(class_id):
        color = (0, 0, 255) # Red for Violation
        status_text = "Violation"
    else:
        color = (0, 255, 0) # Green for Compliant
        status_text = "Compliant"

    # Draw bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Prepare text
    text = f"{label} {conf:.2f} - {status_text}"
    
    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)

    # Draw text background
    cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
    
    # Draw text
    cv2.putText(frame, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return frame
