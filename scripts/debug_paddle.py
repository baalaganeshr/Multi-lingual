from paddleocr import PaddleOCR

ocr = PaddleOCR(lang="en", device="cpu", use_textline_orientation=True)
res = ocr.predict("data/train/train/doc_00000.png")
print(res[0].keys())
print(len(res[0]["rec_texts"]))
print(res[0]["rec_texts"][:5])
print(res[0]["rec_scores"][:5])
print(res[0]["dt_polys"][:1])
