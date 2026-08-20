import cv2
import face_recognition

# image reading
image = cv2.imread("image_person.jpg")

# resizing
resize_image = cv2.resize(image, (600,400))

# coordinates of faces
face_locations = face_recognition.face_locations(resize_image)
print(face_locations)

# number of faces
print("Number of faces = ", len(face_locations))

# bounding boxes
for top, right, bottom, left in face_locations:
    cv2.rectangle(resize_image, (left,top), (right, bottom), (0,255,0), 2)

# image display
cv2.imshow("face", resize_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
