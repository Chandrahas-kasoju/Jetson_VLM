#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String, ColorRGBA
from cv_bridge import CvBridge
import cv2
from PIL import Image as PILImage
import os
import textwrap
import requests
import time
import torch
import traceback

from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers.modeling_attn_mask_utils

# Monkey-patch SDPA causal mask utility to accept and ignore 'is_training'
original_ignore = transformers.modeling_attn_mask_utils.AttentionMaskConverter._ignore_causal_mask_sdpa

def patched_ignore(self, *args, **kwargs):
    kwargs.pop("is_training", None)
    return original_ignore(self, *args, **kwargs)

transformers.modeling_attn_mask_utils.AttentionMaskConverter._ignore_causal_mask_sdpa = patched_ignore

class PostureDetectorVLMLocal(Node):
    def __init__(self):
        super().__init__('posture_detector_vlm_local')
        self.bridge = CvBridge()
        
        # Initialize the Moondream2 model locally
        self.get_logger().info("Loading Moondream2 model locally. This might take a moment...")
        model_id = "vikhyatk/moondream2"
        revision = "2024-08-26"
        
        # Enhanced device selection for local laptop (supports CUDA, MPS for Macs, and CPU fallback)
        if torch.cuda.is_available():
            self.device = "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
            
        self.get_logger().info(f"Using device: {self.device}")
        
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, 
                trust_remote_code=True, 
                revision=revision, 
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                device_map={"": self.device},
                attn_implementation="eager"
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
            self.get_logger().info(f"Successfully loaded Moondream2 on {self.device}.")
        except Exception as e:
            self.get_logger().error(f"Failed to load Moondream2: {e}")
            self.get_logger().error(traceback.format_exc())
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
        self.cooldown_seconds = 3.0 # 3-second frame limiter to save compute
        
        self.image_pub = self.create_publisher(Image, '~/annotated_image', 10)
        self.status_pub = self.create_publisher(String, '~/posture_status', 10)
        
        # Define directories for saving images
        self.save_dir_lying = os.path.join(os.getcwd(), 'saved_detections', 'lying_down1')
        os.makedirs(self.save_dir_lying, exist_ok=True)
        
        self.total_lying_down_count = 0
        
        self.get_logger().info(f"Posture Detector Node initialized. Subscribed to {self.topic_name}.")

    def image_callback(self, msg):
        # Prevent processing multiple images at once
        if self.is_processing:
            return
            
        # Throttle to 1 frame every 3 seconds to let the compute rest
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
            
            # Publish loading indicator
            display_img = cv_image.copy()
            if len(display_img.shape) == 2:
                display_img = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)
            
            cv2.putText(display_img, "Processing with Moondream2...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            try:
                loading_msg = self.bridge.cv2_to_imgmsg(display_img, encoding="bgr8")
                self.image_pub.publish(loading_msg)
            except Exception as e:
                self.get_logger().warn(f"Could not publish loading image: {e}")

            # Time the processing
            start_time = time.time()
            
            # Encode image once
            enc_image = self.model.encode_image(pil_image)
            
            # Question 1: Is there a person?
            person_prompt = "Does this thermal image show a human being? Look for the shape of a person (head, torso, limbs), ignoring non-human warm objects. Answer exactly with YES or NO."
            person_answer = self.model.answer_question(enc_image, person_prompt, self.tokenizer)
            self.get_logger().info(f"Person check output: '{person_answer}'")
            
            if "YES" in person_answer.upper():
                # Question 2: Is the person lying down?
                posture_prompt = "Is the person lying down? Answer exactly with YES or NO."
                posture_answer = self.model.answer_question(enc_image, posture_prompt, self.tokenizer)
                self.get_logger().info(f"Posture check output: '{posture_answer}'")
                
                if "YES" in posture_answer.upper():
                    answer = "LYING DOWN"
                else:
                    answer = "NOT LYING DOWN"
            else:
                answer = "NO PERSON DETECTED"
            
            # --- IMAGE SAVING LOGIC ---
            if answer == "LYING DOWN":
                self.total_lying_down_count += 1
                save_path = os.path.join(self.save_dir_lying, f'lying_down_{self.total_lying_down_count}.jpg')
                cv2.imwrite(save_path, cv_image)
                self.get_logger().info(f'Saved lying down image to {save_path}')
                    
            # Publish the text status
            status_msg = String()
            status_msg.data = answer
            self.status_pub.publish(status_msg)

            process_time = time.time() - start_time
            
            # Print the result to the console
            self.get_logger().info(f"Final Response: {answer}")
            self.get_logger().info(f"Processing took: {process_time:.2f} seconds")
            
            # Update the display image with the result
            display_img = cv_image.copy()
            if len(display_img.shape) == 2:
                display_img = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)
            
            # Show the detection result in green
            cv2.putText(display_img, answer, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
            try:
                annotated_msg = self.bridge.cv2_to_imgmsg(display_img, encoding="bgr8")
                self.image_pub.publish(annotated_msg)
            except Exception as e:
                self.get_logger().warn(f"Could not publish annotated image: {e}")
            
        except Exception as e:
            self.get_logger().error(f"Error processing image: {e}")
            
        finally:
            self.last_request_time = time.time()
            self.is_processing = False

def main(args=None):
    rclpy.init(args=args)
    node = PostureDetectorVLMLocal()
    
    try:
        if hasattr(node, 'model'): # Only spin if initialization succeeded
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
