import pandas as pd
import get_dataset as gd
import get_embeddings as ge
import models as m
import visualisation as vs
from pathlib import Path

if __name__ == "__main__":
    path = Path("./")
    work_directory = str(path.parent.absolute())

    #veri setinin getirilmesi, eğitim test, hedef ve özellikler olarak ayrıştırılması
    dataset = gd.get_theses_data(work_directory=work_directory)
    train_data, test_data = gd.split_dataset(dataset=dataset, work_directory=work_directory)
    train_X, train_y, test_X, test_y = gd.split_X_y(train_data, test_data)

    #Özelliklerin embedding vektörlerinin oluşturulması
    train_title_embeddings = ge.generate_embeddings(model_name="ytu-ce-cosmos/turkish-e5-large",
                                                    texts=train_X["title_tr"].to_list(),
                                                    device='mps:0',
                                                    work_directory=work_directory,
                                                    file_name="train_title_embeddings")
    train_abstract_embeddings = ge.generate_embeddings(model_name="ytu-ce-cosmos/turkish-e5-large",
                                                       texts=train_X["abstract_tr"].to_list(),
                                                       device='mps:0',
                                                       work_directory=work_directory,
                                                       file_name="train_abstract_embeddings")
    train_title_abstract_embeddings = pd.concat([train_title_embeddings, train_abstract_embeddings], axis=1)

    test_title_embeddings = ge.generate_embeddings(model_name="ytu-ce-cosmos/turkish-e5-large",
                                                   texts=test_X["title_tr"].to_list(),
                                                   device='mps:0',
                                                   work_directory=work_directory,
                                                   file_name="test_title_embeddings")
    test_abstract_embeddings = ge.generate_embeddings(model_name="ytu-ce-cosmos/turkish-e5-large",
                                                      texts=test_X["abstract_tr"].to_list(),
                                                      device='mps:0',
                                                      work_directory=work_directory,
                                                      file_name="test_abstract_embeddings")
    test_title_abstract_embeddings = pd.concat([test_title_embeddings, test_abstract_embeddings], axis=1)

    #PCA denemeleri
    """train_title_embeddings = gd.apply_pca(train_title_embeddings, work_directory=work_directory)
    train_abstract_embeddings = gd.apply_pca(train_abstract_embeddings, work_directory=work_directory)
    train_title_abstract_embeddings = gd.apply_pca(train_title_abstract_embeddings, work_directory=work_directory)

    test_title_embeddings = gd.apply_pca(test_title_embeddings, work_directory=work_directory)
    test_abstract_embeddings = gd.apply_pca(test_abstract_embeddings, work_directory=work_directory)
    test_title_abstract_embeddings = gd.apply_pca(test_title_abstract_embeddings, work_directory=work_directory)"""


    #Model sayısı ve veri seti sayısı kadar dinamik bir şekilde eğitim işlemlerinin ve sonuçların yazdırılmasının tetiklenmesi
    model_names = ["Bagging", "Random Subspace", "Random Forest"]
    datasets_templates = ["title", "abstract", "title_abstract"]
    model_results = []
    global_namespace = globals()
    for model_name in model_names:
        for dataset_template in datasets_templates:
            default_params, test_rmse, test_r2 = m.train_and_evaluate(X_train=global_namespace["train_" + dataset_template + "_embeddings"],
                                                                            Y_train=train_y.to_numpy().reshape(-1,),
                                                                            X_test=global_namespace["test_" + dataset_template + "_embeddings"],
                                                                            Y_test=test_y.to_numpy().reshape(-1,),
                                                                            model_type=model_name)
            model_results.append({'Veri Seti Adı': dataset_template,
                                  'Algoritma': model_name,
                                  'Çalışma Adı': dataset_template + " " + model_name,
                                  'Parametreler': default_params,
                                  'Test RMSE': test_rmse,
                                  'Test R2': test_r2})
    df_results = pd.DataFrame(model_results)
    df_results.to_csv(work_directory + "/results/results.csv", index=False)

    #Sonuçların dashboardda görselleştirilmesi
    vs.plot_regression_results(df_results, work_directory=work_directory)

    # Sonuçların konsola yazdırılması
    print("\n" + "=" * 70)
    print("###Varsayılan Parametrelerle Model Performans Karşılaştırması")
    print("=" * 70)
    df_results_sorted = df_results.sort_values(by='Test R2', ascending=False)
    print(df_results_sorted)