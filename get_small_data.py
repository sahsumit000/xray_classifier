from pathlib import Path
from medmnist import PneumoniaMNIST

for split, limit in [("train", 200), ("test", 50)]:
    data = PneumoniaMNIST(split=split, download=True, size=64)
    count = {0: 0, 1: 0}
    for i, (image, label) in enumerate(zip(data.imgs, data.labels)):
        c = int(label[0])
        if count[c] < limit:
            folder = Path("data/small") / split / ["NORMAL", "PNEUMONIA"][c]
            folder.mkdir(parents=True, exist_ok=True)
            data[i][0].save(folder / f"{split}{i}.png")
            count[c] += 1
    print(split, count)
