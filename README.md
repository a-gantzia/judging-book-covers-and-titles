# Judging books by their covers

[![ci](https://github.com/a-gantzia/judging-book-covers-and-titles/actions/workflows/ci.yml/badge.svg)](https://github.com/a-gantzia/judging-book-covers-and-titles/actions/workflows/ci.yml)
<a href="https://colab.research.google.com/github/a-gantzia/judging-book-covers-and-titles/blob/main/Judging_book_covers.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

**Can a model tell an Amazon Kindle bestseller from its cover alone?** This project trains
image classifiers on book covers, then adds the title as a second input, to see how much of a
book's commercial success shows up in what a shopper sees first.

## Data

- **Bestsellers:** covers and metadata scraped from saved Amazon Kindle best-seller pages
  (BeautifulSoup), deduplicated on ASIN.
- **Non-bestsellers:** a sample from the
  [Amazon Kindle Books Dataset 2023](https://www.kaggle.com/datasets/asaniczka/amazon-kindle-books-dataset-2023-130k-books)
  (130k e-books), restricted to seven genres (mystery and thriller, children's, teen and young
  adult, LGBTQ+, literature and fiction, science fiction and fantasy, romance) and with any
  ASIN already in the bestseller set removed.
- **Final set:** 3,178 covers, **1,569 bestsellers and 1,609 others**, so a majority-class guess
  scores about 51%.

The images and CSVs are not in this repository (they lived in Google Drive). The notebook
contains the scraping and download code that rebuilds them.

## Approach

| Model | Inputs | Setup |
|---|---|---|
| Custom CNN | cover, 64 x 64 | 2 conv blocks, Adam; random search over batch size, epochs, learning rate and weight decay |
| ResNet152 | cover, 224 x 224 | ImageNet weights, final layer replaced; Optuna and random search |
| VGG16 | cover, 224 x 224 | ImageNet weights, frozen features, new head; random search |
| VGG16 + LSTM | cover + title | frozen VGG16 image branch and an embedding + LSTM title branch, concatenated (Keras) |

## Results

All numbers are read from the saved outputs of `Judging_book_covers.ipynb`.

| Model | Held-out accuracy | Held-out split |
|---|---|---|
| Majority class | ~51% | (class balance) |
| Custom CNN | 78.6% | test, 5% (159 covers) |
| ResNet152, default settings | 78.3% | test, 10% (318 covers) |
| ResNet152, random search | 79.9% | test, 10% |
| VGG16, default settings | 78.6% | test, 10% |
| **VGG16, random search** | **80.2%** | test, 10% |
| VGG16 + LSTM (cover + title) | 80.8% | held out, 10% (318 covers), not used for tuning |

**Takeaways**

- Covers carry a real signal: every model beats the 51% baseline by close to 30 points.
- Transfer learning helps only a little over a small CNN on 64 x 64 thumbnails (80.2% vs
  78.6%), which suggests coarse cues such as colour, layout and genre conventions do most of
  the work.
- Adding the title gives no clear gain over the best cover-only model, and the multimodal model
  reaches 100% training accuracy, so it overfits badly on 2,860 training examples.

## Limitations

- Small test sets (159 to 318 covers) mean each result has a 95% interval of roughly
  ±4 to ±6 points, so the differences between the transfer-learning models are within noise.
- Splits are seeded, but each section draws its own (5% for the CNN, 10% via `random_split` for
  ResNet and VGG, 10% via scikit-learn for the multimodal model), so the models are not scored
  on the same covers.
- Bestsellers and non-bestsellers come from different sources, so part of the signal may be
  differences in how the two sources pick and render covers rather than the covers themselves.
- In the ResNet and VGG sections, the same validation split picks both the hyperparameters and
  the best epoch, so validation accuracy is optimistic; the test numbers above are not.

## Run it

The notebook was written for Google Colab with a GPU and a Google Drive folder holding the
data. To rerun it:

1. Open it in Colab with the badge above and switch the runtime to GPU.
2. Point `folder_path` at a Drive folder, then run the scraping and download sections to
   rebuild `final_combined_books.csv` and `combined_images/`.
3. Run the model sections in order.

Locally: `pip install -r requirements.txt`, then remove the `google.colab` cells and set
`folder_path` to a local folder.

## Repository layout

```
Judging_book_covers.ipynb   scraping, data assembly, and all four models, with outputs
requirements.txt            packages the notebook imports
.github/workflows/ci.yml    validates the notebook and checks it for syntax errors and undefined names
```
