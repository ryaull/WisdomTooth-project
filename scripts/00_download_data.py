"""Download the CONTACT dataset (Ulusoy et al. 2025, Sci Rep).

The dataset is CC BY-NC 4.0 and is NOT redistributed in this repository.
This script fetches it from Kaggle into data/raw/.

    python3 00_download_data.py            # downloads to ./data/raw

Source: https://www.kaggle.com/datasets/tugcetoprak92/contact-dataset
Paper:  https://doi.org/10.1038/s41598-024-82915-5
"""
import os, sys, zipfile, urllib.request

URL = "https://www.kaggle.com/api/v1/datasets/download/tugcetoprak92/contact-dataset"
OUT = sys.argv[1] if len(sys.argv) > 1 else "data"

def main():
    os.makedirs(OUT, exist_ok=True)
    z = os.path.join(OUT, "contact.zip")
    if not os.path.exists(z):
        print(f"downloading -> {z}")
        urllib.request.urlretrieve(URL, z)
    print(f"extracting -> {OUT}/raw")
    with zipfile.ZipFile(z) as f:
        f.extractall(os.path.join(OUT, "raw"))
    print("done. expected: Train/ Test/ trainImageFeatures.xlsx testImageFeatures.xlsx")

if __name__ == "__main__":
    main()
