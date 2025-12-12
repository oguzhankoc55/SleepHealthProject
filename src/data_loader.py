import pandas as pd

class DataLoader:
    def __init__(self, file_path: str):
        self.file_path = file_path

    def get_data(self) -> pd.DataFrame:
        """CSV dosyasını okur ve ham veriyi döner."""
        try:
            df = pd.read_csv(self.file_path)
            return df
        except FileNotFoundError:
            raise Exception("Veri dosyası bulunamadı!")