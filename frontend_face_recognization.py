import cv2

face_detector = cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")

actor_name = ['Angelina Jolie', 'Brad Pitt', 'Denzel Washington', 'Hugh Jackman', 'Jennifer Lawrence', 'Johnny Depp', 'Kate Winslet', 'Leonardo DiCaprio', 'Megan Fox', 'Natalie Portman', 'Nicole Kidman', 'Robert Downey Jr', 'Sandra Bullock', 'Scarlett Johansson', 'Tom Cruise', 'Tom Hanks', 'Will Smith']

loading_model = cv2.face.LBPHFaceRecognizer_create()
loading_model.read("face_recognization_system.yml")


cap = cv2.VideoCapture(0)

while True:
   isTrue, frame = cap.read()

   gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
   
   face_roi = face_detector.detectMultiScale(gray_frame, 1.3, 3)
   
   for x, y, w, h in face_roi:
      cv2.rectangle(frame, (x, y), (x+h, y+w), (10, 225, 30), 3)
      
      crop_real_face = gray_frame[y: y+h, x: x+w]
      
      lable, conffidence = loading_model.predict(crop_real_face)
      
      cv2.putText(frame, f"{actor_name[lable]} confidence : {int(conffidence)}", (x-15, y-15), cv2.FONT_HERSHEY_PLAIN, 1, (20, 240, 34), 2)
      cv2.imshow("face recognization system", frame)
      

   
   if cv2.waitKey(20) & 0xff == ord("x"):
      break