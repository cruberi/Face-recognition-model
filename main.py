import numpy as np
import cv2
import face_recognition as fr
import sys,os

class FaceRecognition:
    
    face_locations = []
    face_embeddings = []
    face_names = []
    known_face_embeddings = []
    known_face_names = []
    process_current_frame = True # we dont want to process every single frame as it is computationally very inefficient
    frame_count = 0
    
    def __init__(self):
        self.encode_faces()
    
    def face_confidence(self,distance, threshhold = 0.6): # converts the eulicdean distance into a percentage
        if distance < threshhold: 
           return ( 1-(distance/threshhold) * 0.5 ) # we are defining that if the distance is 0.6, the percentag should be 50%
        return 0                                    # if its 0, it will be 100%
    
    # formula easily calcutable with y = ax + c

    
    def encode_faces(self):
        for image in os.listdir("Faces_for_recognition"):
            face_image = fr.load_image_file(f"Faces_for_recognition/{image}") # function returns image as a numpy array compatibale with librareíes such as opencv
            face_embedding = fr.face_encodings(face_image)[0] # creates the face embedding. Embedding consists of 128 metrics such as distance between eyes, width of nose...
            self.known_face_embeddings.append(face_embedding) # add embedding to databank
            self.known_face_names.append(image) # add the name of the person to the databank
        
        print(self.known_face_names)
    
    def run_recognition(self):
        video_capture = cv2.VideoCapture(0)
        
        if not video_capture.isOpened:
            sys.exit("Video source not found...")
        
        while True:
            status, frame = video_capture.read() # frame is a numpy array of the image, status is a boolean that checks if the image was captured successfully
            self.frame_count += 1
            
            if self.frame_count % 5 == 0: # we only want to process every 5th frame
                small_frame = cv2.resize(frame, dsize = (0,0), fx = 0.25, fy = 0.25, ) # dsize specifies the exact width and height of the image. 
                                                                                       # If we dont want to specify the dimensions of the image, we can use fx, fy which are factors of the original image => 
                                                                                       #  0.25 = one fourth of original size to reduce computational cost
                rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB) # convert the bgr(opencv reads images in bgr) image to rgb so we can work with it
                
                # detect each face
                self.face_locations = fr.face_locations(rgb_small_frame) # grabs the location of each face on the screen to know where to draw the box
                self.face_embeddings = fr.face_encodings(rgb_small_frame,self.face_locations) # calculates the 128 dimension embedding for the face on the webcam
                
                self.face_names = [] # we are appending after each frame, meaning we need to remove the name of the person from the previous frame
                # recognition
                for embedding in self.face_embeddings: 
                    matches = fr.compare_faces(self.known_face_embeddings,embedding, tolerance = 0.6) # returns a list of boolean values if the the euclidean distance between both is higher than a certain threshheold (typically 0.6)
                    # we dont need to do it, we could, which would be more efficient, only check the minimum(best matching) one later on after calculating the distances
                    name = "Unknown"
                    confidence = "Unkown"
                    
                    
                    face_distances = fr.face_distance(self.known_face_embeddings,embedding) # calculate the distances between all known face embeddings and current face embedding
                    best_match_index = np.argmin(face_distances) # gets the best matching face index
                
                    if matches[best_match_index]: # if its bellow the threshhold, then draw the box and name the person
                        name = self.known_face_names[best_match_index] # get the name of the person
                        confidence = self.face_confidence(face_distances[best_match_index]) # confidence function calculation
                        
                    self.face_names.append(f"{name}  {confidence}%")
                    
            
            
            # Display
            for (top,right,bottom, left),name in zip(self.face_locations,self.face_names):  # top = y coordinate of top edge, right = x coordinate of right edge, bottom = y coordinate of the bottom edge
                top *= 4 # multiply by 4 because we reduced its size by 4 times earlier 
                right *= 4
                left *= 4
                bottom *= 4
                
                cv2.rectangle(frame,(left,top),(right,bottom),(0,0,255),2) # crossing point of top and left represents one point
                cv2.rectangle(frame,(left,bottom-35),(right,bottom),(0,0,255),-1) # -1 means filling the rectangle
                cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255,255,255),1) # we dont need to add confidence as it is alreay in the name variable, position in x,y coordinates
            
            cv2.imshow("Face recognition",mat = frame)  # imshow usually only displays pictures, but we are calling it 
            # on 30Hz so it basically is a video. mat is the inout of the matrix it should show on screen.
            
            if cv2.waitKey(1) == ord("q"):  # 1 stands for the delay in ms so basically we dont want any delay, ord is just a character, this is supposed to give us the ability to stop displaying
                break
        
        video_capture.release()
        cv2.destroyAllWindows()
            
                
                    
            

model = FaceRecognition()
model.run_recognition()
            



