## Description:
In this small project, I used openCV and the face_recognition library to create a live face recognition system.

**Note:** 
the Laptop im using is pretty slow as seen in the gif's. Ive tried different things to make it computationally more efficient, though unsuccesfully.

## Key Features
1. **Real-time Recognition:** 
- Identifies faces with high accuracy using 128-dimension face embeddings.
2. **Performance Optimization:**
- Processes only every 5th frame to reduce CPU load.
- Downscales video frames by 75% during processing to ensure a high FPS.
3. **Confidence Scoring:**
- A custom algorithm that converts Euclidean distance into a readable percentage score.
4. **Dynamic UI:** 
- Draws real-time bounding boxes and labels with name and confidence levels.

## Process:
1. striving to maimize my acquired knowledge from this project, I decided to plan and do everything on my own.
2. If i didnt know the syntax for a function or i didnt know if a certain feature was available, i would ask gemini for help.


## Technical implementation:

1. Create the embeddings for the known faces and store their embeddings and names in seperate lists

2. open up the camera

3. extract numpy array from the image shown and reduce its size.

4. calculate face embedding and find the best match from the already existing faces

5. calculate the percentage(with a function), extract the name and coordinates of the box

## Possible improvements for an industry-ready model:
- Face Alignment: Implement an algorithm that aligns the detected faces to make the embeddings of tilted heads more accurate