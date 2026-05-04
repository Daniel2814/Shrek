"""
Image Scraper for Open Sources
Collects images from legitimate APIs with proper licensing (CC0, free to use)
Supports: Unsplash, Pexels, Pixabay
"""

import requests
import os
import zipfile
import time
from pathlib import Path
from typing import List, Optional


class ImageScraper:
    def __init__(self, output_dir: str = "downloaded_images", zip_name: str = "images.zip"):
        self.output_dir = output_dir
        self.zip_name = zip_name
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Mozilla/5.0 (image-scraper)"})
        
        # Create output directory
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

    def scrape_unsplash(self, query: str, count: int = 100, api_key: Optional[str] = None) -> List[str]:
        """
        Scrape images from Unsplash (CC0 license - free to use)
        Get free API key: https://unsplash.com/developers
        """
        if not api_key:
            print("⚠️  Unsplash API key not provided. Get one at: https://unsplash.com/developers")
            return []
        
        downloaded = []
        pages = (count // 30) + 1
        
        for page in range(1, pages + 1):
            url = "https://api.unsplash.com/search/photos"
            params = {
                "query": query,
                "page": page,
                "per_page": 30,
                "client_id": api_key
            }
            
            try:
                response = self.session.get(url, params=params, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                for idx, image in enumerate(data.get("results", [])):
                    if len(downloaded) >= count:
                        break
                    
                    img_url = image["urls"]["regular"]
                    img_response = self.session.get(img_url, timeout=10)
                    img_response.raise_for_status()
                    
                    filename = f"{self.output_dir}/unsplash_{page}_{idx}.jpg"
                    with open(filename, "wb") as f:
                        f.write(img_response.content)
                    
                    downloaded.append(filename)
                    print(f"✓ Downloaded: {filename}")
                    time.sleep(0.5)  # Rate limiting
                
                if len(downloaded) >= count:
                    break
                    
            except Exception as e:
                print(f"✗ Error downloading from Unsplash: {e}")
                continue
        
        return downloaded

    def scrape_pexels(self, query: str, count: int = 100, api_key: Optional[str] = None) -> List[str]:
        """
        Scrape images from Pexels (free to use)
        Get free API key: https://www.pexels.com/api/
        """
        if not api_key:
            print("  Pexels API key not provided. Get one at: https://www.pexels.com/api/")
            return []
        
        downloaded = []
        pages = (count // 80) + 1
        
        for page in range(1, pages + 1):
            url = "https://api.pexels.com/v1/search"
            params = {
                "query": query,
                "page": page,
                "per_page": 80
            }
            headers = {"Authorization": api_key}
            
            try:
                response = self.session.get(url, params=params, headers=headers, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                for idx, photo in enumerate(data.get("photos", [])):
                    if len(downloaded) >= count:
                        break
                    
                    img_url = photo["src"]["large"]
                    img_response = self.session.get(img_url, timeout=10)
                    img_response.raise_for_status()
                    
                    filename = f"{self.output_dir}/pexels_{page}_{idx}.jpg"
                    with open(filename, "wb") as f:
                        f.write(img_response.content)
                    
                    downloaded.append(filename)
                    print(f"✓ Downloaded: {filename}")
                    time.sleep(0.5)
                
                if len(downloaded) >= count:
                    break
                    
            except Exception as e:
                print(f"✗ Error downloading from Pexels: {e}")
                continue
        
        return downloaded

    def scrape_pixabay(self, query: str, count: int = 100, api_key: Optional[str] = None) -> List[str]:
        """
        Scrape images from Pixabay (CC0 license)
        Get free API key: https://pixabay.com/api/
        """
        if not api_key:
            print("⚠️  Pixabay API key not provided. Get one at: https://pixabay.com/api/")
            return []
        
        downloaded = []
        pages = (count // 200) + 1
        
        for page in range(1, pages + 1):
            url = "https://pixabay.com/api/"
            params = {
                "key": api_key,
                "q": query,
                "page": page,
                "per_page": 200,
                "image_type": "photo"
            }
            
            try:
                response = self.session.get(url, params=params, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                for idx, hit in enumerate(data.get("hits", [])):
                    if len(downloaded) >= count:
                        break
                    
                    img_url = hit["largeImageURL"]
                    img_response = self.session.get(img_url, timeout=10)
                    img_response.raise_for_status()
                    
                    filename = f"{self.output_dir}/pixabay_{page}_{idx}.jpg"
                    with open(filename, "wb") as f:
                        f.write(img_response.content)
                    
                    downloaded.append(filename)
                    print(f"✓ Downloaded: {filename}")
                    time.sleep(0.5)
                
                if len(downloaded) >= count:
                    break
                    
            except Exception as e:
                print(f"✗ Error downloading from Pixabay: {e}")
                continue
        
        return downloaded

    def create_zip(self) -> str:
        """Create a zip file from downloaded images"""
        image_files = list(Path(self.output_dir).glob("*.jpg")) + list(Path(self.output_dir).glob("*.png"))
        
        if not image_files:
            print("✗ No images found to zip")
            return None
        
        with zipfile.ZipFile(self.zip_name, "w", zipfile.ZIP_DEFLATED) as zipf:
            for img_file in image_files:
                zipf.write(img_file, arcname=img_file.name)
        
        print(f"\n✓ Created zip file: {self.zip_name} ({len(image_files)} images)")
        return self.zip_name


def main():
    """
    Example usage - you'll need API keys to use this
    """
    print("=" * 60)
    print("IMAGE SCRAPER - Open Sources Only")
    print("=" * 60)
    
    # Initialize scraper
    scraper = ImageScraper(output_dir="downloaded_images", zip_name="images.zip")
    
    # Option 1: Use Unsplash
    print("\n📸 UNSPLASH (CC0 License)")
    print("Steps:")
    print("1. Go to: https://unsplash.com/developers")
    print("2. Create an account and register app")
    print("3. Copy your Access Key")
    unsplash_key = input("Enter Unsplash API Key (or press Enter to skip): ").strip()
    if unsplash_key:
        scraper.scrape_unsplash("landscape", count=100, api_key=unsplash_key)
    
    # Option 2: Use Pexels
    print("\n📸 PEXELS (Free License)")
    print("Steps:")
    print("1. Go to: https://www.pexels.com/api/")
    print("2. Create an account")
    print("3. Copy your API Key")
    pexels_key = input("Enter Pexels API Key (or press Enter to skip): ").strip()
    if pexels_key:
        scraper.scrape_pexels("landscape", count=100, api_key=pexels_key)
    
    # Option 3: Use Pixabay
    print("\n PIXABAY (CC0 License)")
    print("Steps:")
    print("1. Go to: https://pixabay.com/api/")
    print("2. Create an account")
    print("3. Copy your API Key")
    pixabay_key = input("Enter Pixabay API Key (or press Enter to skip): ").strip()
    if pixabay_key:
        scraper.scrape_pixabay("landscape", count=100, api_key=pixabay_key)
    
    # Create zip file
    scraper.create_zip()


if __name__ == "__main__":
    main()
