"""
Image generation model using Stable Diffusion
"""
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from PIL import Image
from typing import Optional, List
import os
from datetime import datetime
from config import DIFFUSION_MODEL, DATA_PATHS
from utils.data_processor import DataProcessor


class DiffusionModel:
    """
    Text-to-image generation. Default pipeline: Stable Diffusion 1.4 (config-driven).
    """
    
    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        """
        Initialize diffusion model
        
        Args:
            model_name: HuggingFace model identifier
            device: Device to run model on ('cuda' or 'cpu')
        """
        self.model_name = model_name or DIFFUSION_MODEL['name']
        self.device = device or DIFFUSION_MODEL['device']
        
        # Check CUDA availability
        if self.device == 'cuda' and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            self.device = 'cpu'
        
        self.pipe = None
        self.data_processor = DataProcessor()
        
        # Create output directory
        os.makedirs(DATA_PATHS['generated_images'], exist_ok=True)
    
    def load_model(self):
        """Load Stable Diffusion model with RTX 4060 optimizations"""
        print(f"Loading diffusion model: {self.model_name}")
        print("Applying RTX 4060 8GB optimizations...")
        
        # Import optimization libraries
        try:
            import xformers
            use_xformers = True
            print("✓ xformers available - enabling memory efficient attention")
        except ImportError:
            use_xformers = False
            print("⚠ xformers not available - install for better performance")
        
        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            safety_checker=None,  # 메모리 절약
            requires_safety_checker=False,
        )
        
        # Use DPM-Solver++ scheduler for faster generation
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config
        )
        
        self.pipe = self.pipe.to(self.device)
        
        # RTX 4060 최적화
        if self.device == 'cuda':
            # Enable attention slicing (메모리 절약)
            self.pipe.enable_attention_slicing(slice_size="auto")
            print("✓ Attention slicing enabled")
            
            # Enable VAE slicing (메모리 절약)
            self.pipe.enable_vae_slicing()
            print("✓ VAE slicing enabled")
            
            # Enable xformers if available (속도 향상)
            if use_xformers and DIFFUSION_MODEL.get('enable_xformers', True):
                try:
                    self.pipe.enable_xformers_memory_efficient_attention()
                    print("✓ xformers memory efficient attention enabled")
                except Exception as e:
                    print(f"⚠ Could not enable xformers: {e}")
            
            # CUDA optimization
            torch.backends.cudnn.benchmark = True
            torch.cuda.empty_cache()
            print("✓ CUDA optimizations applied")
        
        print("Diffusion model loaded successfully")
        print(f"VRAM usage optimized for RTX 4060 8GB")
    
    def generate_image(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        seed: Optional[int] = None,
        skip_translation: bool = False,
    ) -> Image.Image:
        """
        Generate image from text prompt
        
        Args:
            prompt: Text description of image to generate
            negative_prompt: Things to avoid in generation
            num_inference_steps: Number of denoising steps
            guidance_scale: How closely to follow the prompt
            width: Image width
            height: Image height
            seed: Random seed for reproducibility
            
        Returns:
            Generated PIL Image
        """
        if self.pipe is None:
            self.load_model()
        
        # Set default values
        num_inference_steps = num_inference_steps or DIFFUSION_MODEL['num_inference_steps']
        guidance_scale = guidance_scale or DIFFUSION_MODEL['guidance_scale']
        width = width or DIFFUSION_MODEL['image_size'][0]
        height = height or DIFFUSION_MODEL['image_size'][1]
        
        # Default negative prompt
        if negative_prompt is None:
            negative_prompt = "low quality, blurry, distorted, ugly, bad anatomy"
        
        # Translate Korean prompt to English if needed.
        # The built-in translator is a small dict-replace stub; callers that
        # already pass English (frontend toggle) can skip it via skip_translation.
        if not skip_translation and any(ord(char) > 127 for char in prompt):
            print("Translating Korean prompt to English...")
            prompt = self.data_processor.translate_to_english(prompt)
            print(f"Translated prompt: {prompt}")
        
        # Set seed for reproducibility
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        
        print(f"Generating image with prompt: '{prompt}'")
        
        # Generate image
        with torch.no_grad():
            result = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                width=width,
                height=height,
                generator=generator,
            )
        
        image = result.images[0]
        
        print("Image generation completed")
        
        return image
    
    def save_image(
        self,
        image: Image.Image,
        filename: Optional[str] = None
    ) -> str:
        """
        Save generated image to file
        
        Args:
            image: PIL Image to save
            filename: Custom filename (optional)
            
        Returns:
            Path to saved image
        """
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"generated_{timestamp}.png"
        
        filepath = os.path.join(DATA_PATHS['generated_images'], filename)
        image.save(filepath)
        
        print(f"Image saved to: {filepath}")
        
        return filepath
    
    def generate_and_save(
        self,
        prompt: str,
        **kwargs
    ) -> tuple[Image.Image, str]:
        """
        Generate image and save to file
        
        Args:
            prompt: Text prompt
            **kwargs: Additional arguments for generate_image
            
        Returns:
            Tuple of (image, filepath)
        """
        image = self.generate_image(prompt, **kwargs)
        filepath = self.save_image(image)
        
        return image, filepath
    
    def generate_variations(
        self,
        prompt: str,
        num_variations: int = 4,
        **kwargs
    ) -> List[Image.Image]:
        """
        Generate multiple variations of the same prompt
        
        Args:
            prompt: Text prompt
            num_variations: Number of variations to generate
            **kwargs: Additional arguments for generate_image
            
        Returns:
            List of generated images
        """
        images = []
        
        for i in range(num_variations):
            print(f"Generating variation {i+1}/{num_variations}")
            image = self.generate_image(prompt, seed=i, **kwargs)
            images.append(image)
        
        return images


class SimpleImageGenerator:
    """
    Placeholder for systems without GPU
    Returns a simple colored image
    """
    
    def __init__(self):
        os.makedirs(DATA_PATHS['generated_images'], exist_ok=True)
    
    def generate_image(
        self,
        prompt: str,
        **kwargs
    ) -> Image.Image:
        """
        Generate a simple placeholder image
        
        Args:
            prompt: Text prompt (not used)
            
        Returns:
            Simple colored PIL Image
        """
        print(f"Generating placeholder image for: '{prompt}'")
        
        # Create a simple colored image
        width = kwargs.get('width', 512)
        height = kwargs.get('height', 512)
        
        image = Image.new('RGB', (width, height), color=(100, 150, 200))
        
        return image
    
    def save_image(self, image: Image.Image, filename: Optional[str] = None) -> str:
        """Save image to file"""
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"generated_{timestamp}.png"
        
        filepath = os.path.join(DATA_PATHS['generated_images'], filename)
        image.save(filepath)
        
        return filepath
    
    def generate_and_save(self, prompt: str, **kwargs) -> tuple[Image.Image, str]:
        """Generate and save placeholder image"""
        image = self.generate_image(prompt, **kwargs)
        filepath = self.save_image(image)
        
        return image, filepath
