"""Download LiveCell AI datasets.

DSB2018:
  https://data.broadinstitute.org/bbbc/BBBC038/stage1_train.zip, 82.9 MB, 670 images
LIVECell:
  https://github.com/sartorius-research/LIVECell
  5,239 images, 1,686,352 cells, 8 types, MCF7 735 images, 353,795 cells
  Download from the LIVECell GitHub repo, follow its README. The dataset is large, start with MCF7 only.
CTC BF-C2DL-HSC:
  https://celltrackingchallenge.net
  Register, download the training set, 2 sequences.

Run:
  python scripts/download_data.py --dataset dsb2018
  python scripts/download_data.py --dataset livecell
  python scripts/download_data.py --dataset ctc
"""
import argparse
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["dsb2018", "livecell", "ctc"], default="dsb2018")
    args = ap.parse_args()
    if args.dataset == "dsb2018":
        print("DSB2018 stage1_train.zip, 82.9 MB")
        print("https://data.broadinstitute.org/bbbc/BBBC038/stage1_train.zip")
        print("Unzip to data/stage1_train/")
        try:
            import urllib.request
            os.makedirs("data", exist_ok=True)
            url = "https://data.broadinstitute.org/bbbc/BBBC038/stage1_train.zip"
            print(f"Downloading {url} ...")
            urllib.request.urlretrieve(url, "data/stage1_train.zip")
            print("Downloaded data/stage1_train.zip. Unzip it to data/stage1_train/")
            import zipfile
            with zipfile.ZipFile("data/stage1_train.zip", "r") as z:
                z.extractall("data/")
            print("Unzipped. Check: data/stage1_train/ should have 670 folders.")
        except Exception as e:
            print(f"Download failed: {e}")
            print("Download manually from the URL above, or use Kaggle: https://www.kaggle.com/c/data-science-bowl-2018/data")
    elif args.dataset == "livecell":
        print("LIVECell, 5,239 images, 1,686,352 cells")
        print("https://github.com/sartorius-research/LIVECell")
        print("Follow the LIVECell README to download. Start with MCF7 only, 735 images.")
        print("Put MCF7 images in data/livecell/MCF7/, masks in data/livecell/MCF7_masks/")
        print("Then run: python scripts/prepare_livecell.py --data data/livecell/MCF7 --out data/livecell_npz")
    else:
        print("CTC BF-C2DL-HSC")
        print("https://celltrackingchallenge.net")
        print("Register, download the training set, unzip to data/ctc/BF-C2DL-HSC/")
        print("Then run: python main.py track --dataset ctc")


if __name__ == "__main__":
    main()
