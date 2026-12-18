import cv2

# Initialise webcam
camera = cv2.VideoCapture(0)

while True:

    # Capture a frame
    success, frame = camera.read()

    if not success:
        print("Failed to capture frame")
        break

    # Display the frame
    height, width, channels = frame.shape
    x1 = (width//2) - 30
    y1 = (height//2) - 20
    x2 = x1 + 60
    y2 = y1 + 40
    
    cv2.putText(img=frame,text=f"{width}x{height} ({channels}ch)",org=(50,50), fontFace=cv2.FONT_HERSHEY_SIMPLEX,fontScale=1,color=(0,255,0),thickness=1)
    
    cv2.rectangle(frame, (x1,y1), (x2,y2), (0, 255,0),1)
    
    cv2.imshow("My First Computer Vision Project", frame)

    # Exit when Q is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release webcam
camera.release()
cv2.destroyAllWindows()
