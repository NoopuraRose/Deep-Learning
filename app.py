import cv2

image = cv2.imread("image_person.jpg")
# print(image)
# print(image.shape)
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
# print(gray_image)
print(gray_image.shape)
cv2.imshow("converted image", gray_image)
cv2.waitKey(0)
cv2.destroyAllWindows()