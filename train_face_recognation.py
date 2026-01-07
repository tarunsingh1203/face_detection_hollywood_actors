import cv2
import os
import numpy as np


face_detector = cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")

actor_name = []
lable = []
actor_faces = []

for name in os.listdir(r"hollywood actors\images"):
   actor_name.append(name)

path = r"C:\Users\Tarun\Desktop\6mnth training\python projects\openCV projects\face detection project\hollywood actors\images"

for actors in actor_name:
   actor_folder = os.path.join(path, actors)
   actor_index = actor_name.index(actors)
   
   for images in os.listdir(actor_folder):
      actor_img_path = os.path.join(actor_folder, images)
      array_img = cv2.imread(actor_img_path)
      gray_img = cv2.cvtColor(array_img, cv2.COLOR_BGR2GRAY)
      
      face_roi = face_detector.detectMultiScale(array_img, 1.1, 3)
      
      for x, y, w, h in face_roi:
         crop_face = gray_img[y: y+h, x: x+w]
         
         lable.append(actor_index)
         actor_faces.append(crop_face)


lable_array = np.array(lable)
actor_faces_array  = np.array(actor_faces, dtype='object')


# model-----------> algo

model = cv2.face.LBPHFaceRecognizer_create()

model.train(actor_faces_array, lable_array)

model.save("face_recognization_system.yml")
