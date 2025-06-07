from dataset import SignLangDataset
from torch.utils.data import DataLoader

dataset = SignLangDataset(csv_file="labels.csv", root_dir="sign_lang_train")
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)