Phragmites-CNN
This project contains models for detecting and segmenting Phragmites in Drone footage.

Phragmites australis ssp. australis is rapidly invading North American wetlands, displacing native species and disrupting ecosystems.
The model supports researchers and land managers by providing accurate data to monitor and manage Phragmites spread.
Due to its abundance and ecological impact, Phragmites serves as a strong candidate for testing this identification method.
The model aimed for 99% accuracy and <0.05 average loss per epoch to ensure reliable performance on similar imagery.

Models:
A U-Net segmentation model With a batch size 16, 10 epochs, Adam optimizer, and 1024×1024 masked images, the model achieved 83–88% accuracy and an average loss of 0.01.
A VGG CNN model...

Example Results:
Can images be on an Md?

Data note: 
Only samples are included and the full dataset is from the Wood Ecology Lab.

Contact: 
James Gibson 
kommod57@gmail.com
