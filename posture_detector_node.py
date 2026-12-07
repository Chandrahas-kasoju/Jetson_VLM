#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
from PIL import Image as PILImage
import os
import textwrap

import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class PostureDetectorVLM(Node):
    def __init__(self):
        super().__init__('posture_detector_vlm')
        self.bridge = CvBridge()
        
        # Initialize the Moondream2 model locally
        self.get_logger().info("Loading Moondream2 model locally. This might take a moment...")
        model_id = "vikhyatk/moondream2"
        revision = "2024-08-26"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, trust_remote_code=True, revision=revision
            ).to(self.device)
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
            self.get_logger().info(f"Successfully loaded Moondream2 on {self.device}.")
        except Exception as e:
            self.get_logger().error(f"Failed to load Moondream2: {e}")
            return
        
        # Change this to your actual thermal image topic
        self.topic_name = '/hospibot/image_raw'
        
        self.subscription = self.create_subscription(
            Image,
            self.topic_name,
            self.image_callback,
            1  # Keep queue size at 1 so we always get the freshest frame and drop the rest
        )
        
        self.is_processing = False
        self.last_request_time = 0.0
        self.cooldown_seconds = 1.0 # 1-second frame limiter to save GPU
        
        self.get_logger().info(f"Posture Detector Node initialized. Subscribed to {self.topic_name}.")

    def image_callback(self, msg):
        # Prevent processing multiple images at once
        if self.is_processing:
            return
            
        # Throttle to 1 FPS to let the GPU rest
        if time.time() - self.last_request_time < self.cooldown_seconds:
            return
            
        self.is_processing = True
        self.get_logger().info("Received image, processing with Moondream...")
        
        try:
            # Convert ROS Image message to OpenCV image
            # Use 'bgr8' or 'mono8' depending on your thermal camera's encoding
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            
            # Ensure the image is in RGB format for PIL (if it's not single channel)
            if len(cv_image.shape) == 2: # Grayscale / Mono
                cv_image_rgb = cv2.cvtColor(cv_image, cv2.COLOR_GRAY2RGB)
            else:
                cv_image_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
                
            # Convert to PIL Image
            pil_image = PILImage.fromarray(cv_image_rgb)
            
            # Show a loading indicator on the image
            display_img = cv_image.copy()
            if len(display_img.shape) == 2:
                display_img = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)
            
            cv2.putText(display_img, "Processing with Moondream2...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("Posture Detector (Thermal)", display_img)
            cv2.waitKey(1)

            # Time the processing
            start_time = time.time()
            
            # Encode image once
            enc_image = self.model.encode_image(pil_image)
            
            # Directly ask if a person is lying down to save time
            posture_prompt = "Is a person lying down in this thermal image? Answer only with YES or NO."
            answer_raw = self.model.answer_question(enc_image, posture_prompt, self.tokenizer)
            
            if "YES" in answer_raw.upper():
                answer = "LYING DOWN"
            else:
                answer = "NOT LYING DOWN (or no person)"
            
            process_time = time.time() - start_time
            
            # Print the result to the console
            self.get_logger().info(f"Final Response: {answer}")
            self.get_logger().info(f"Processing took: {process_time:.2f} seconds")
            
            # Update the display image with the result
            display_img = cv_image.copy()
            if len(display_img.shape) == 2:
                display_img = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)
            
            # Show processing time in yellow
            cv2.putText(display_img, f"Time: {process_time:.2f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Show the detection result in green
            cv2.putText(display_img, answer, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
            cv2.imshow("Posture Detector (Thermal)", display_img)
            cv2.waitKey(1)
            
        except Exception as e:
            self.get_logger().error(f"Error processing image: {e}")
            
        finally:
            self.last_request_time = time.time()
            self.is_processing = False

def main(args=None):
    rclpy.init(args=args)
    node = PostureDetectorVLM()
    
    try:
        if hasattr(node, 'model'): # Only spin if initialization succeeded
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
