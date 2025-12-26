from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from huggingface_hub import login
from datasets import load_dataset
from pathlib import Path
import pandas as pd
import random


def get_theses_data(target_years=range(2001, 2025), theses_per_year=500, work_directory=None):
    try:
        #Veri seti büyük olduğu için her çalıştırmad tüm veri setini indirmeye çalışmasın kayıtlı veri varsa oradan devam etsin diye eklendi
        try:
            dataset_df = pd.read_csv(work_directory + "/dataset/turkish-academic-theses-dataset-for-cl.csv")
            print("Data read from file")
        except Exception as e:
            login(token="xxxxxxxxxxxxxx") # buraya huggin face token ı eklenmeli
            print("Hugging Face login successful")

            # Veri kümesini yükleme
            dataset_name = "umutertugrul/turkish-academic-theses-dataset"
            dataset = load_dataset(dataset_name, split='train')
            dataset_df = dataset.to_pandas()
            print("Data read from huggingface")

        dataset_df = dataset_df[["title_tr", "abstract_tr", "year"]]
        # özette ve başlıklarda nan değerler için eleme ve çoklamaları silme
        dataset_df = dataset_df.dropna(axis=0, how='any')
        dataset_df = dataset_df.drop_duplicates(keep='first', inplace=False)
        dataset_df = dataset_df[dataset_df['abstract_tr'] != ""]
        dataset_df = dataset_df[dataset_df['abstract_tr'] != "None"]
        dataset_df = dataset_df[dataset_df['title_tr'] != ""]
        dataset_df = dataset_df[dataset_df['title_tr'] != "None"]
        print("Data read successfully")

        final_data = []
        for year in target_years:
            # Yıla göre filtrelenmiş alt küme
            tmp_data = dataset_df[dataset_df['year'] == year]

            # Tez yılı içinde 500'den fazla tez var mı kontrolü
            if len(tmp_data) > theses_per_year:
                # Rasgele 500 adet tez seçimi
                random_indices = random.sample(range(len(tmp_data)), theses_per_year)
                tmp_theses = tmp_data.iloc[random_indices]
            else:
                tmp_theses = tmp_data
            final_data.append(tmp_theses)

        print("Data filtered successfully between 2001-2025")

        # Tüm seçilen tezleri tek bir veri kümesinde birleştirme ve kaydetme
        final_dataset = pd.concat(final_data)
        final_dataset.to_csv(work_directory + "/dataset/turkish-academic-theses-dataset-for-cl.csv", index=False)
        print("Data saved successfully")
    except Exception as e:
        raise e

    return final_dataset

def split_dataset(dataset, target_years=range(2001, 2025), theses_per_year=500, work_directory=None):
    train_dataset_list = []
    test_dataset_list = []

    # Veri seti büyük olduğu için her çalıştırmad tüm veri setini indirmeye çalışmasın kayıtlı veri varsa oradan devam etsin diye eklendi
    try:
        dataset_df = pd.read_csv(work_directory + "/dataset/turkish-academic-theses-dataset-for-cl.csv")
        print("Data read successfully for splitting")

        for year in target_years:
            tmp_data = dataset_df[dataset_df['year'] == year]

            # Eğer ilgili yılda 500'den az kayıt varsa mevcut olanları 50/50 ayırma
            if len(tmp_data) < theses_per_year:
                split_size = int(len(tmp_data) * 0.5)
            else:
                split_size = 250

            # veriseti ayırma
            df_train, df_test = train_test_split(
                tmp_data,
                train_size=split_size,
                test_size=len(tmp_data) - split_size,
                random_state=42,
                shuffle=True
            )
            train_dataset_list.append(df_train)
            test_dataset_list.append(df_test)

        print("Data split successfully")
        # Tüm seçilen tezleri tek bir veri kümesinde birleştirme ve kaydetme
        final_train_dataset = pd.concat(train_dataset_list).reset_index(drop=True)
        final_test_dataset = pd.concat(test_dataset_list).reset_index(drop=True)
        final_train_dataset.to_csv(work_directory + "/dataset/train_dataset.csv", index=False)
        final_test_dataset.to_csv(work_directory + "/dataset/test_dataset.csv", index=False)
        print("Data save successfully")
    except Exception as e:
        raise e

    return final_train_dataset, final_test_dataset

def split_X_y(train_dataset, test_dataset):
    # X,y ayrımı
    train_X = train_dataset[["title_tr", "abstract_tr"]]
    train_y = train_dataset[["year"]]
    test_X = test_dataset[["title_tr", "abstract_tr"]]
    test_y = test_dataset[["year"]]
    print("Data split X,y successfully")

    return train_X, train_y, test_X, test_y

def apply_pca(X_data, work_directory=None):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_data)  #
    pca = PCA(n_components=512)
    X_pca = pca.fit_transform(X_scaled)
    return X_pca
